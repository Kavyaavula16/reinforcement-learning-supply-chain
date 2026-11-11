"""LightGBM demand forecaster and an observation wrapper that adds the forecast to the RL state."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import lightgbm as lgb


def _features(day, lags):
    ang = 2 * np.pi * day / 365
    return np.concatenate([[np.sin(ang), np.cos(ang)], lags])


def make_history(n_years=5, base=20.0, amp=0.3, seed=123):
    """Synthetic demand history drawn from the same process as the environment."""
    rng = np.random.default_rng(seed)
    t = np.arange(365 * n_years)
    return rng.poisson(base * (1 + amp * np.sin(2 * np.pi * t / 365)))


class DemandForecaster:
    """Direct forecast of the MEAN demand over the next `horizon` days, from season
    (sin/cos of day) and the last k observed demands. One model, one predict call per step."""

    def __init__(self, k=7, horizon=7, seed=0):
        self.k, self.horizon = k, horizon
        self.model = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=15,
                                       random_state=seed, verbose=-1, n_jobs=1)

    def _xy(self, history):
        T = range(self.k, len(history) - self.horizon)
        X = np.array([_features(t % 365, history[t - self.k:t]) for t in T])
        y = np.array([history[t:t + self.horizon].mean() for t in T])
        return X, y

    def fit(self, history):
        X, y = self._xy(history)
        split = int(0.8 * len(y))
        self.model.fit(X[:split], y[:split])
        pred = self.model.predict(X[split:])
        self.val_mae = float(np.mean(np.abs(pred - y[split:])))
        # naive reference: mean of the last k demands
        naive = X[split:, 2:].mean(axis=1)
        self.val_mae_naive = float(np.mean(np.abs(naive - y[split:])))
        self.model.fit(X, y)
        return self

    def predict(self, day, last_demands):
        x = _features(day % 365, np.array(list(last_demands)[-self.k:]))[None, :]
        return float(self.model.predict(x)[0])


class ForecastWrapper(gym.ObservationWrapper):
    """Appends the forecast mean demand over the next `horizon` days (scaled) to the observation."""

    def __init__(self, env, forecaster):
        super().__init__(env)
        self.f = forecaster
        n = env.observation_space.shape[0]
        self.observation_space = spaces.Box(-1.0, 5.0, shape=(n + 1,), dtype=np.float32)

    def observation(self, obs):
        u = self.env.unwrapped
        fc = self.f.predict(u.t, u.hist)
        return np.append(obs, fc / 40.0).astype(np.float32)
