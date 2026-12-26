"""Train on observed rainfall and select an epoch using issued rainfall."""

from copy import deepcopy

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .metrics import events, metrics
from .model import HISTORY, GammaConvNet, _inv_softplus


def _windows(data, first, stop, h, step):
    starts = np.arange(first, stop - h + 1, step)
    history = data[starts[:, None] + np.arange(-HISTORY, 0)]
    targets = data[starts[:, None] + np.arange(h)]
    return history, targets[:, :, 1], targets[:, :, 0]


def _loss(prediction, truth, spans, h):
    point_loss = (prediction - truth).square().mean()
    if not spans:
        return point_loss
    # Training issues overlap. Keep one forecast per hour for the event losses.
    predicted = prediction[::h].reshape(-1)
    observed = truth[::h].reshape(-1)
    losses = []
    for span in spans:
        p, y = predicted[span], observed[span]
        peak = y.max().clamp_min(1e-6)
        temperature = 0.04 * peak
        t = torch.arange(len(y), dtype=y.dtype)
        obs_time = torch.softmax(y / temperature, 0) @ t
        pred_time = torch.softmax(p / temperature, 0) @ t
        amplitude = (p.max() / peak - 1).square()
        timing = ((pred_time - obs_time) / 3).square()
        shape = ((p - y) / peak).square().mean()
        losses.append(0.45 * amplitude + 0.45 * timing + 0.10 * shape)
    return 0.1 * point_loss + 0.5 * torch.stack(losses).mean()


def _score(result, reference):
    """Compare each metric with the same warm-start forecast."""
    rmse = result["rmse_m3s"] / max(reference["rmse_m3s"], 1e-6)
    if result["peak_mape_pct"] is None:
        return rmse
    peak = result["peak_mape_pct"] / max(reference["peak_mape_pct"], 0.01)
    time = (result["peak_time_mae_h"] + 0.25) / (reference["peak_time_mae_h"] + 0.25)
    return 0.45 * peak + 0.45 * time + 0.10 * rmse


@torch.no_grad()
def _evaluate(net, x, rain, target, spans, scale):
    net.eval()
    pred = torch.cat([net(a, b) for a, b in zip(x.split(256), rain.split(256))])
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Non-finite discharge during epoch selection.")
    return metrics(target, pred.numpy() * scale, spans)


def fit(
    data: np.ndarray,
    split: int,
    h: int,
    valid_rain: np.ndarray,
    epochs: int = 60,
    seed: int = 42,
) -> tuple[GammaConvNet, dict, dict]:
    """Fit a CPU model on continuous hourly (flow, rain) observations.

    The first validation target is data[split]. Each row of valid_rain is the
    forecast issued before the corresponding non-overlapping block of h hours.
    Incomplete trailing blocks are excluded. All history is observed.
    """
    data = np.asarray(data, dtype=np.float32)
    valid_rain = np.asarray(valid_rain, dtype=np.float32)
    if h not in (1, 3) or epochs < 1:
        raise ValueError("Use 1 or 3 hours and at least one training epoch.")
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError("Expected hourly observations with columns (flow, rain).")
    if not HISTORY + h <= split <= len(data) - h:
        raise ValueError("Both periods need at least one complete forecast block.")
    if valid_rain.shape != ((len(data) - split) // h, h):
        raise ValueError("Supply one row of rainfall per complete validation block.")
    for values in (data, valid_rain):
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Flow and rainfall must be finite and nonnegative.")

    threshold = float(np.quantile(data[:split, 0], 0.95))
    scales = {"q": max(1.0, threshold), "p": max(1.0, float(data[:split, 1].max()))}
    scale = torch.tensor([scales["q"], scales["p"]])
    past, rain, flow = _windows(data, HISTORY, split, h, 1)
    valid_past, observed_rain, valid_flow = _windows(data, split, len(data), h, h)
    train_spans = events(flow[::h].ravel(), rain[::h].ravel(), threshold)
    valid_spans = events(valid_flow.ravel(), observed_rain.ravel(), threshold)
    x = torch.from_numpy(past) / scale
    p = torch.from_numpy(rain) / scales["p"]
    y = torch.from_numpy(flow) / scales["q"]
    vx = torch.from_numpy(valid_past) / scale
    vp = torch.from_numpy(valid_rain) / scales["p"]

    torch.manual_seed(seed)
    net = GammaConvNet(h)
    net.warm_start(x, p, y)
    if h == 3:
        with torch.no_grad():
            net.gain_raw.fill_(_inv_softplus(2.0))
    readout = [v for name, v in net.named_parameters() if not name.startswith("gamma.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": readout, "lr": 8e-4},
            {"params": net.gamma.parameters(), "lr": 0.02},
        ],
        weight_decay=1e-4,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=8e-5
    )
    reference = _evaluate(net, vx, vp, valid_flow, valid_spans, scales["q"])
    best_score = float("inf")
    for epoch in range(1, epochs + 1):
        net.train()
        optimizer.zero_grad()
        # Preserve complete hydrographs while limiting recurrent activation memory.
        blocks = []
        for a, b in zip(x.split(128), p.split(128)):
            if len(x) > 1024:
                blocks.append(checkpoint(net, a, b, use_reentrant=False))
            else:
                blocks.append(net(a, b))
        _loss(torch.cat(blocks), y, train_spans, h).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        result = _evaluate(net, vx, vp, valid_flow, valid_spans, scales["q"])
        score = _score(result, reference)
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite validation score.")
        if score < best_score:
            best_score, selected, validation = score, epoch, result
            state = deepcopy(net.state_dict())
        if epoch - selected >= 30:
            break

    net.load_state_dict(state)
    training = _evaluate(net, x[::h], p[::h], flow[::h], train_spans, scales["q"])
    alpha, beta, tau = net.gamma.parameters_physical()
    summary = {
        "seed": seed,
        "horizon": h,
        "history": HISTORY,
        "epochs_run": epoch,
        "selected_epoch": selected,
        "training_windows": len(x),
        "validation_blocks": len(vx),
        "validation_unused_hours": (len(data) - split) % h,
        "peak_threshold_m3s": threshold,
        "alpha": alpha.item(),
        "beta_per_hour": beta.item(),
        "tau_hours": tau.item(),
        "training": training,
        "validation": validation,
    }
    return net, scales, summary
