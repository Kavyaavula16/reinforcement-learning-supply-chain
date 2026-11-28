"""Demand-collapse scenario (proposal robustness item). No retraining: the nominal-trained PPO models
and the nominal-tuned baselines are evaluated when demand drops to 40% of normal for 60 days (days 100-159).
Usage (Colab):  from run_collapse import run; run('/content/drive/MyDrive/supply_chain_rl')"""
import glob, json, os
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from supply_env import SupplyChainEnv
from evaluation import evaluate
from baselines import InventoryPolicy
from baselines_extra import EOQPolicy

SEEDS = range(10000, 10050)


def collapse(t):
    return 0.4 if 100 <= t < 160 else 1.0


def run(project, out="final/collapse.csv"):
    P = json.load(open(f"{project}/src/baseline_params.json"))["params"]
    pols = {
        "sS_best": InventoryPolicy("sS", **P["sS_best_cost"]),
        "sS_95": InventoryPolicy("sS", **P["sS_service95"]),
        "fixed_95": InventoryPolicy("fixed", **P["fixed_service95"]),
    }
    env = SupplyChainEnv()
    pols["EOQ"] = EOQPolicy(env)
    rows = []
    for scen, mult in [("nominal", lambda t: 1.0), ("demand_collapse_40pct_60d", collapse)]:
        env = SupplyChainEnv(); env.demand_multiplier = mult
        for name, pol in pols.items():
            d = evaluate(env, pol, SEEDS); d["scenario"], d["policy"], d["train_seed"] = scen, name, -1
            rows.append(d)
        paths = sorted(p for p in glob.glob(f"{project}/**/final.zip", recursive=True)
                       if "ppo_seed" in p)
        print("PPO models found:", paths)
        for k, p in enumerate(paths):
            m = PPO.load(p, device="cpu")
            d = evaluate(env, lambda e, o: m.predict(o, deterministic=True)[0], SEEDS)
            d["scenario"], d["policy"], d["train_seed"] = scen, "PPO", k
            rows.append(d)
    df = pd.concat(rows)
    df.to_csv(f"{project}/{out}", index=False)
    cols = [c for c in ("cost", "service", "profit") if c in df.columns]
    g = df.groupby(["scenario", "policy"])[cols].mean().round(3)
    print(g)
    return df
