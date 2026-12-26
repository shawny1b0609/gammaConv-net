"""Causal rainfall-error filtering and ensemble updates of routing factors.

The observations are precipitation depths. The routing update uses their
response under a reference kernel as a proxy, not a direct measurement of
catchment properties. The network weights stay frozen during replay.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class RainErrors:
    limit: float
    persistence: float
    covariance: np.ndarray

    @classmethod
    def calibrate(cls, training_rain, obs, forecast):
        """Training sets the blend. Completed validation blocks set the covariance."""
        p = np.asarray(training_rain, float).ravel()
        if len(p) < 3 or not np.isfinite(p).all() or p.min() < 0:
            raise ValueError("Supply nonnegative hourly training rain.")
        obs, forecast = np.asarray(obs, float), np.asarray(forecast, float)
        if obs.ndim != 2 or obs.shape != forecast.shape or len(obs) < 2:
            raise ValueError("Supply paired [issue, lead] calibration arrays.")
        rho = 0.0
        if np.ptp(p[:-1]) and np.ptp(p[1:]):
            rho = float(np.clip(np.corrcoef(p[:-1], p[1:])[0, 1], 0, 1))
        cov = np.atleast_2d(np.cov((obs - forecast).T))
        return cls(max(1.0, float(p.max())), rho, cov)

    def correct(self, rain, latest_observation):
        """Blend the last gauge depth with the forecast at each lead."""
        weight = self.persistence ** np.arange(1, len(rain) + 1)
        return weight * latest_observation + (1 - weight) * np.minimum(rain, self.limit)


def weights(alpha, beta):
    lag = np.arange(30) + 0.5
    log_weight = (np.asarray(alpha)[:, None] - 1) * np.log(lag)
    log_weight -= np.asarray(beta)[:, None] * lag
    w = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


def route(past, rain, kernel):
    series = np.concatenate((past, rain))
    windows = np.lib.stride_tricks.sliding_window_view(series, 30)[1:, ::-1]
    return kernel @ windows.T


def _bound(z):
    z = np.clip(z, np.log(0.6), np.log(1.4))
    center = z.mean(1)
    diff = np.clip(z[:, 0] - z[:, 1], np.log(0.7), np.log(1.3))
    return np.column_stack([center + diff / 2, center - diff / 2])


class GammaFilter:
    """Serial ensemble square-root updates in log(alpha, beta) coordinates."""

    def __init__(self, alpha, beta, covariance, seed=42, members=64):
        self.base = np.array([alpha, beta])
        self.w = weights([alpha], [beta])
        self.h = len(covariance)
        # Propagate the empirical, cross-lead rainfall error covariance.
        i, j = np.indices((self.h, self.h))
        g = np.tril(self.w[0, i - j])
        self.chol = np.linalg.cholesky(g @ covariance @ g.T + np.eye(self.h) * 0.05**2)
        self.rng = np.random.default_rng(seed)
        self.z = _bound(0.04 * self._noise(members))

    def _noise(self, n):
        e = self.rng.normal(size=(n, 2))
        q, _ = np.linalg.qr(e - e.mean(0))
        return q * np.sqrt(n - 1)

    def update(self, past, issued, measured):
        """Assimilate the last *finished* block before issuing the next one."""
        n = len(self.z)
        noise = 0.02 * np.sqrt(self.h) * self._noise(n)
        self.z = _bound(0.98**self.h * self.z + noise)
        if measured.sum() + issued.sum() <= 0.2:
            return False
        proxy = route(past, measured, self.w)[0]
        obs = np.linalg.solve(self.chol, proxy)
        for j in range(self.h):
            a, b = (self.base * np.exp(self.z)).T
            response = route(past, issued, weights(a, b))
            y = np.linalg.solve(self.chol, response.T).T[:, j]
            mean, dy = self.z.mean(0), y - y.mean()
            dz = self.z - mean
            variance = dy @ dy / (n - 1)
            gain = dz.T @ dy / ((n - 1) * (1 + variance))
            mean += gain * (obs[j] - y.mean())
            dz -= np.outer(dy, gain) / (1 + np.sqrt(1 / (1 + variance)))
            self.z = _bound(mean + dz)
        return True
