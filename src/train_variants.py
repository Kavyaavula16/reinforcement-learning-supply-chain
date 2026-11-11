"""Training for the proposal's extra agents:
   - PPO with a LightGBM demand forecast in the state  (variant='ppo_forecast')
   - SAC on the continuous-action view                  (variant='sac')
Same seeds, validation protocol and evaluation harness as train_ppo.py."""
import os
import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from supply_env import SupplyChainEnv
from evaluation import evaluate
from forecast import DemandForecaster, make_history, ForecastWrapper
from continuous import ContinuousActionWrapper


def make_env(variant, forecaster=None):
    e = SupplyChainEnv()
    if variant == "ppo_forecast":
        e = ForecastWrapper(e, forecaster)
    elif variant == "sac":
        e = ContinuousActionWrapper(e)
    return e


def policy_fn(model, variant):
    def act(env, obs):
        if variant == "ppo_forecast":
            obs = ForecastWrapper(env, model.forecaster).observation(obs)  # same obs the agent trained on
        return_action = model.predict(obs, deterministic=True)[0]
        if variant == "sac":
            q = (np.clip(return_action, -1, 1) + 1) / 2 * env.levels.max()
            return np.abs(q[:, None] - env.levels[None, :]).argmin(axis=1).astype(np.int64)
        return return_action
    return act


def train(variant, seed, total_steps=1_000_000, chunk=50_000, out_dir=".", val_seeds=range(20000, 20020)):
    forecaster = DemandForecaster(seed=seed).fit(make_history()) if variant == "ppo_forecast" else None
    os.makedirs(out_dir, exist_ok=True)
    if variant == "sac":
        venv = DummyVecEnv([lambda: make_env(variant)])
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)
        model = SAC("MlpPolicy", venv, learning_rate=3e-4, batch_size=256, buffer_size=300_000,
                    learning_starts=5_000, device="cpu", seed=seed, verbose=0)
    else:
        venv = DummyVecEnv([lambda: make_env(variant, forecaster) for _ in range(4)])
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)
        model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=256, ent_coef=0.01, learning_rate=3e-4,
                    gamma=0.99, device="cpu", seed=seed, verbose=0)
    model.forecaster = forecaster
    eval_env = SupplyChainEnv()
    log, steps = [], 0
    while steps < total_steps:
        model.learn(chunk, reset_num_timesteps=False)
        steps += chunk
        df = evaluate(eval_env, policy_fn(model, variant), val_seeds)
        row = dict(steps=steps, val_cost=df.cost.mean(), val_service=df.service.mean())
        log.append(row); print(variant, seed, {k: round(v, 3) for k, v in row.items()}, flush=True)
    model.save(f"{out_dir}/final")
    if forecaster is not None:
        import joblib; joblib.dump(forecaster, f"{out_dir}/forecaster.joblib")
    pd.DataFrame(log).to_csv(f"{out_dir}/val_log.csv", index=False)
    return model
