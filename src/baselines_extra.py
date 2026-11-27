"""Extra baselines from the proposal: EOQ and an OR-Tools (CP-SAT) rolling-horizon optimizer."""
import numpy as np
from baselines import InventoryPolicy


class EOQPolicy(InventoryPolicy):
    """Classical EOQ / reorder-point policy.
    Q = sqrt(2 * D * K / h) from the mean demand D, fixed order cost K and holding cost h (per unit-year).
    Reorder point s = mean demand over (lead time + 1) + safety stock z * sigma * sqrt(lead time + 1).
    Suppliers are ranked by unit cost (+ lead_weight * mean lead) and down suppliers are skipped."""

    def __init__(self, env, z=1.0, lead_weight=0.0):
        D = env.base_demand * 365
        h = env.hold_cost * 365
        self.Q_eoq = float(np.sqrt(2 * D * env.fixed_order_cost / h))
        primary = min(env.sup, key=lambda sp: sp["unit_cost"] + lead_weight * np.mean(sp["lead"]))
        L = np.mean(primary["lead"]) + 1
        s = env.base_demand * L + z * np.sqrt(env.base_demand * L)
        super().__init__("fixed", s=float(s), Q=self.Q_eoq, lead_weight=lead_weight)

    def __repr__(self):
        return f"EOQ(Q={self.Q_eoq:.0f}, s={self.s:.0f}, w={self.lead_weight})"


class CPSATPolicy:
    """Rolling-horizon optimization with OR-Tools CP-SAT.
    Every day it solves a deterministic lookahead problem over `horizon` days using the expected
    demand (a forecast the optimizer is given), the pipeline already ordered, and the suppliers that are up now.
    It minimizes ordering + holding + stockout cost and executes only the first day's orders."""

    def __init__(self, horizon=8, time_limit=0.5, safety=1.0):
        self.H, self.tl, self.safety = horizon, time_limit, safety

    def __call__(self, env, obs=None):
        from ortools.sat.python import cp_model
        n, H, L = env.n, self.H, [int(x) for x in env.levels]
        m = cp_model.CpModel()
        # arrivals already in the pipeline, by day offset (>=1 means arrives at start of that day)
        arr = np.zeros(H + 1)
        for i in range(n):
            for q, d in env.pipeline[i]:
                if env.down[i]:
                    continue  # held until recovery: not counted on within the horizon
                arr[min(max(int(d), 1), H)] += q
        x = [[m.NewIntVar(0, len(L) - 1, f"x{t}_{i}") for i in range(n)] for t in range(H)]
        qty = [[m.NewIntVar(0, max(L), f"q{t}_{i}") for i in range(n)] for t in range(H)]
        for t in range(H):
            for i in range(n):
                m.AddElement(x[t][i], L, qty[t][i])
                if t == 0 and env.down[i]:
                    m.Add(x[t][i] == 0)
        S = int(env.max_inventory)
        inv_prev = m.NewConstant(int(round(env.inventory)))
        obj = []
        for t in range(H):
            lead_arr = []
            for i in range(n):
                lo, hi = env.sup[i]["lead"]
                lt = int(round(np.mean([lo, hi])))
                src = t - lt
                if src >= 0:
                    lead_arr.append(qty[src][i])
            exp_d = int(round(env._expected_demand(env.t + t) * self.safety))
            avail = m.NewIntVar(0, 4 * S, f"a{t}")
            m.Add(avail == inv_prev + int(arr[t + 1] if t + 1 <= H else 0) + sum(lead_arr))
            sold = m.NewIntVar(0, 4 * S, f"s{t}")
            lost = m.NewIntVar(0, 4 * S, f"l{t}")
            m.Add(sold <= avail); m.Add(sold <= exp_d); m.Add(sold + lost == exp_d)
            end = m.NewIntVar(0, 4 * S, f"e{t}")
            m.Add(end == avail - sold)
            for i in range(n):
                b = m.NewBoolVar(f"b{t}_{i}")
                m.Add(qty[t][i] == 0).OnlyEnforceIf(b.Not()); m.Add(qty[t][i] > 0).OnlyEnforceIf(b)
                obj.append(int(env.fixed_order_cost * 10) * b)
                obj.append(int(env.sup[i]["unit_cost"] * 10) * qty[t][i])
            obj.append(int(env.hold_cost * 10) * end)
            obj.append(int(env.stockout_cost * 10) * lost)
            inv_prev = end
        m.Minimize(sum(obj))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.tl
        solver.parameters.num_workers = 1
        st = solver.Solve(m)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return np.zeros(n, dtype=np.int64)
        return np.array([solver.Value(x[0][i]) for i in range(n)], dtype=np.int64)
