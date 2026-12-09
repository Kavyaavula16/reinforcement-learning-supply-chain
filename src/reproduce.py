"""Command-line entry point to reproduce the main experiments (run from the repository root).

    python src/reproduce.py baselines --n-seeds 100            # tuned rules + EOQ on test seeds 10000+
    python src/reproduce.py cpsat --n-seeds 10                 # OR-Tools CP-SAT rolling horizon (slow)
    python src/reproduce.py train --seed 0 --steps 1000000     # train one PPO agent (about 15-20 min on CPU)
    python src/reproduce.py eval --model runs/ppo_seed0/final.zip --n-seeds 100

Results are written to runs/ (not final/, so the committed results are never overwritten).
The committed CSVs in final/ were produced with the same functions in Colab.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from supply_env import SupplyChainEnv
from evaluation import evaluate, summarize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST0 = 10000


def seeds(n):
    return range(TEST0, TEST0 + n)


def report(name, df, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{name}: cost {df.cost.mean():.0f}  service {df.service.mean():.3f}  profit {df.profit.mean():.0f}  -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["baselines", "cpsat", "train", "eval"])
    ap.add_argument("--n-seeds", type=int, default=100, help="number of test episodes (seeds 10000, 10001, ...)")
    ap.add_argument("--seed", type=int, default=0, help="PPO training seed")
    ap.add_argument("--steps", type=int, default=1_000_000, help="PPO training steps")
    ap.add_argument("--model", help="path to a saved PPO model (.zip) for 'eval'")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs"))
    a = ap.parse_args()

    if a.cmd == "baselines":
        from baselines import InventoryPolicy
        from baselines_extra import EOQPolicy
        P = json.load(open(os.path.join(ROOT, "src", "baseline_params.json")))["params"]
        pols = {"sS_best_cost": InventoryPolicy("sS", **P["sS_best_cost"]),
                "sS_service95": InventoryPolicy("sS", **P["sS_service95"]),
                "fixed_best_cost": InventoryPolicy("fixed", **P["fixed_best_cost"]),
                "fixed_service95": InventoryPolicy("fixed", **P["fixed_service95"]),
                "EOQ": EOQPolicy(SupplyChainEnv())}
        for name, pol in pols.items():
            report(name, evaluate(SupplyChainEnv(), pol, seeds(a.n_seeds)), f"{a.out}/baseline_{name}.csv")
    elif a.cmd == "cpsat":
        from baselines_extra import CPSATPolicy
        report("CP-SAT", evaluate(SupplyChainEnv(), CPSATPolicy(), seeds(a.n_seeds)), f"{a.out}/cpsat.csv")
    elif a.cmd == "train":
        from train_ppo import train
        log = train(seed=a.seed, total_steps=a.steps, chunk=min(50_000, a.steps), out_dir=f"{a.out}/ppo_seed{a.seed}")
        print(log.tail(3))
    elif a.cmd == "eval":
        from stable_baselines3 import PPO
        m = PPO.load(a.model, device="cpu")
        pol = lambda env, obs: m.predict(obs, deterministic=True)[0]
        report("PPO", evaluate(SupplyChainEnv(), pol, seeds(a.n_seeds)), f"{a.out}/ppo_eval.csv")


if __name__ == "__main__":
    main()
