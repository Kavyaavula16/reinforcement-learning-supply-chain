"""Streamlit dashboard for the supply chain RL project.
Run from the repo root:  streamlit run app/dashboard.py
Reads the result files in final/ (no training needed). Optional live simulation of the classical baselines."""
import sys, os, glob
import numpy as np, pandas as pd
import streamlit as st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
st.set_page_config(page_title="RL Supply Chain", layout="wide")
st.title("Reinforcement learning for supply chain optimization")
tab1, tab2, tab3, tab4 = st.tabs(["Test results", "Robustness", "Learning curves", "Live baseline simulation"])

with tab1:
    F = os.path.join(ROOT, "final")
    cols = ["cost", "service", "stockout_freq", "turnover", "avg_inventory"]
    rows = {}
    ppo = pd.read_csv(os.path.join(F, "ppo_test.csv")).rename(columns={"Unnamed: 0": "tag"})
    fin = ppo[ppo.tag.str.startswith("final")]
    rows["PPO (final, 5 training seeds)"] = fin[cols].mean()
    for name, files in [("OR-Tools CP-SAT (rolling horizon)", ["cpsat_0.csv", "cpsat_1.csv"]), ("EOQ", ["eoq.csv"])]:
        fs = [os.path.join(F, f) for f in files if os.path.exists(os.path.join(F, f))]
        if fs:
            d = pd.concat([pd.read_csv(f) for f in fs])
            rows[name] = d[cols + (["profit"] if "profit" in d else [])].mean()
    g = pd.DataFrame(rows).T
    st.caption("Mean over 100 held-out test seeds (10000-10099). CP-SAT is given the true demand and lead-time means.")
    st.dataframe(g.round(3))
    st.bar_chart(g["cost"])
    st.image(os.path.join(ROOT, "final", "figures", "2_test_cost.png"))
    c1, c2 = st.columns(2)
    c1.image(os.path.join(ROOT, "final", "figures", "3_cost_vs_service.png"))
    c2.image(os.path.join(ROOT, "final", "figures", "4_supplier_shares.png"))
with tab2:
    r = pd.read_csv(os.path.join(ROOT, "final", "robustness.csv"))
    sc = st.selectbox("Scenario", sorted(r.scenario.unique()))
    st.dataframe(r[r.scenario == sc].round(2))
    st.image(os.path.join(ROOT, "final", "figures", "6_robustness.png"))
with tab3:
    logs = sorted(glob.glob(os.path.join(ROOT, "final", "val_log_seed*.csv")))
    curves = pd.DataFrame({os.path.basename(f)[8:-4]: pd.read_csv(f).set_index("steps").val_cost for f in logs})
    st.line_chart(curves)
with tab4:
    from supply_env import SupplyChainEnv
    from baselines import InventoryPolicy
    from evaluation import run_episode
    s_ = st.slider("Reorder point s", 20, 160, 100, 10); S_ = st.slider("Order-up-to S", 40, 220, 120, 10)
    seed = st.number_input("Seed", 0, 99999, 10000)
    if st.button("Simulate one year"):
        env = SupplyChainEnv(); pol = InventoryPolicy("sS", s=s_, S=max(S_, s_ + 10), lead_weight=0.0)
        obs, _ = env.reset(seed=int(seed)); inv, dem, down = [], [], []; done = False
        while not done:
            obs, rew, te, tr, info = env.step(pol(env, obs)); inv.append(info["inventory"]); dem.append(info["demand"])
            down.append(env.down.copy()); done = te or tr
        st.line_chart(pd.DataFrame({"on-hand inventory": inv, "demand": dem}))
        row = run_episode(SupplyChainEnv(), pol, int(seed))
        st.write({k: round(float(v), 3) for k, v in row.items() if k in ("cost", "service", "stockout_freq", "profit")})
