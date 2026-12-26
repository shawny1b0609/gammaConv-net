"""Hourly, single-kernel GammaConv-Net with a residual discharge readout."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HISTORY = 30


def _inv_softplus(x):
    return math.log(math.expm1(x)) if x < 20 else x


class GammaRouting(nn.Module):
    """Route rain using a normalized Gamma density at hourly bin midpoints."""

    def __init__(self, shape, lag):
        super().__init__()
        self.shape_raw = nn.Parameter(torch.tensor([_inv_softplus(shape - 0.5)]))
        self.lag_raw = nn.Parameter(torch.tensor([_inv_softplus(lag - 0.25)]))
        self.register_buffer("lags", torch.arange(HISTORY) + 0.5)

    def parameters_physical(self):
        """Return shape, rate per hour and the continuous mean lag in hours."""
        alpha = 0.5 + F.softplus(self.shape_raw)
        tau = 0.25 + F.softplus(self.lag_raw)
        return alpha, alpha / tau, tau

    def weights(self, factors=None):
        alpha, beta, _ = self.parameters_physical()
        if factors is not None:
            alpha = alpha * factors[:, 0].exp()
            beta = beta * factors[:, 1].exp()
        log_pdf = (alpha[:, None] - 1) * self.lags.log() - beta[:, None] * self.lags
        return log_pdf.softmax(-1)

    def forward(self, rain, factors=None):
        # Window zero ends at issue time. Each next window adds one forecast hour.
        windows = rain.unfold(1, HISTORY, 1).flip(-1)
        response = (windows * self.weights(factors)[:, None, :]).sum(-1)
        return response[:, 1:], response[:, 1:] - response[:, :1]


class GammaConvNet(nn.Module):
    """Predict a complete block from observed history and issued rainfall.

    The flow encoder sees only observations. Gamma routing is causal at each
    lead. The joint readout can use the full forecast available at issue time.
    """

    def __init__(self, horizon, options=None):
        super().__init__()
        if horizon not in (1, 3):
            raise ValueError("The hourly model supports 1 or 3 forecast hours.")
        options = options or {}
        self.horizon = horizon
        self.recent = options.get("recent", 18 if horizon == 1 else 12)
        self.rain_regularization = options.get(
            "rain_regularization", 300.0 if horizon == 1 else 3.0
        )
        hidden = options.get("hidden", 24)
        shape = options.get("alpha_init", 4.0)
        lag = options.get("tau_init", 3.0)
        if not 1 <= self.recent < HISTORY or hidden < 2:
            raise ValueError("Invalid recent history or hidden size.")
        if shape <= 0.5 or lag <= 0.25 or self.rain_regularization < 0:
            raise ValueError("Invalid Gamma initialization or rainfall penalty.")
        self.gamma = GammaRouting(shape, lag)
        self.encoder = nn.LSTM(1, hidden, batch_first=True)
        self.rain = nn.Sequential(nn.Linear(1, hidden), nn.ReLU())
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 2 + horizon * 2, hidden),
            nn.ReLU(),
            nn.Dropout(options.get("dropout", 0.1)),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, horizon),
        )
        self.short_flow = nn.Linear(self.recent, horizon)
        self.free_rain = nn.Linear(HISTORY + horizon, horizon, bias=False)
        self.gain_raw = nn.Parameter(torch.full((horizon,), _inv_softplus(0.1)))
        for layer in (self.short_flow, self.free_rain, self.fusion[-1]):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def short_features(self, x):
        return x[:, -self.recent - 1 : -1, 0] - x[:, -1, :1]

    def encode(self, x):
        hidden, _ = self.encoder(x[:, :, :1])
        return hidden[:, -1], self.short_flow(self.short_features(x))

    def readout(self, x, future, hidden, short, factors=None):
        rain = torch.cat((x[:, :, 1], future), dim=1)
        embedded = self.rain(rain.unsqueeze(-1)).mean(1)
        routed, changes = self.gamma(rain, factors)
        features = torch.cat((hidden, embedded, future, routed), dim=1)
        base = (self.fusion(features) + x[:, -1, :1]).clamp_min(0)
        correction = short + changes * F.softplus(self.gain_raw)
        return ((base + correction).clamp_min(0) + self.free_rain(rain)).clamp_min(0)

    def forward(self, x, future):
        """Use scaled [batch, 30, 2] flow/rain pairs and [batch, horizon] rain."""
        return self.readout(x, future, *self.encode(x))

    @torch.no_grad()
    def warm_start(self, x, future, targets, alpha=3.0):
        """Fit ridge readouts on observed training windows, with nonnegative gain."""
        rain = torch.cat((x[:, :, 1], future), dim=1)
        _, changes = self.gamma(rain)
        q = self.short_features(x).cpu().numpy()
        delta = (targets - x[:, -1, :1]).cpu().numpy()
        features = np.column_stack((np.ones(len(x)), q, rain.cpu().numpy()))
        penalties = np.full(features.shape[1] + 1, alpha, dtype=float)
        penalties[0] = 0.0
        penalties[self.recent + 1 : -1] = self.rain_regularization
        ridge = np.diag(np.sqrt(penalties))
        for lead in range(self.horizon):
            design = np.column_stack((features, changes[:, lead].cpu().numpy()))
            design = np.vstack((design, ridge))
            target = np.r_[delta[:, lead], np.zeros(len(ridge))]
            coef = np.linalg.lstsq(design, target, rcond=None)[0]
            # Only the last coefficient is constrained. A negative unconstrained
            # gain puts the optimum on the zero-gain face of the ridge problem.
            if coef[-1] < 0:
                coef[:-1] = np.linalg.lstsq(design[:, :-1], target, rcond=None)[0]
                coef[-1] = 0.0
            self.short_flow.bias[lead] = float(coef[0])
            self.short_flow.weight[lead].copy_(x.new_tensor(coef[1 : self.recent + 1]))
            self.free_rain.weight[lead].copy_(x.new_tensor(coef[self.recent + 1 : -1]))
            self.gain_raw[lead] = _inv_softplus(max(float(coef[-1]), 1e-4))


class GammaCache:
    """Cache flow features for replay with different log(alpha, beta) offsets."""

    @torch.no_grad()
    def __init__(self, net, x, scales):
        self.model = net.eval()
        self.scale = scales
        self.x = torch.tensor(x, dtype=torch.float32) / torch.tensor(
            [scales["q"], scales["p"]]
        )
        if self.x.ndim != 3 or self.x.shape[1:] != (HISTORY, 2) or not len(x):
            raise ValueError("Expected at least one [30, 2] flow/rain window.")
        chunks = [net.encode(batch) for batch in self.x.split(256)]
        self.hidden, self.short = (torch.cat(values) for values in zip(*chunks))
        alpha, beta, _ = net.gamma.parameters_physical()
        self.alpha0 = alpha.item()
        self.beta0 = beta.item()

    @torch.no_grad()
    def predict(self, i, p, logfactors):
        """Return one unscaled discharge trajectory per ensemble member."""
        factors = torch.as_tensor(logfactors, dtype=torch.float32)
        if factors.ndim != 2 or factors.shape[1] != 2 or len(factors) == 0:
            raise ValueError("Expected a nonempty [members, 2] offset array.")
        rain = torch.as_tensor(p, dtype=torch.float32) / self.scale["p"]
        if rain.shape != (self.model.horizon,):
            raise ValueError("Rainfall must cover the complete forecast block.")
        n = len(factors)
        values = self.model.readout(
            self.x[i].expand(n, -1, -1),
            rain.expand(n, -1),
            self.hidden[i].expand(n, -1),
            self.short[i].expand(n, -1),
            factors,
        )
        return values.numpy() * self.scale["q"]
