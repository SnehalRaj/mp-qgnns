"""Training and evaluation for the QM9 regression model.

This follows the QM9 training loop of the authors' research code:
the target is standardised with the mean and standard deviation of the training
split, the loss is L1 on the standardised target, Adam with weight decay runs on
all parameters with cosine annealing per epoch, minibatches are drawn by
torch.randperm from the global RNG, the validation MAE is computed after every
epoch, and the best validation state is restored before testing. ``train``
returns the epochs run and the end reason (``training.runs``).
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from .runs import EPOCH_BUDGET, MANUAL_STOP, TIME_LIMIT


def mae(model, tensors, mean: float, std: float, batch_size: int) -> float:
    """Mean absolute error in the target units (eV for the gap)."""
    adj, at, bt, nm, y = tensors
    model.eval()
    errs = []
    with torch.no_grad():
        for b in range(0, len(y), batch_size):
            s = slice(b, b + batch_size)
            pred = model(adj[s], at[s], bt[s], nm[s])
            errs.append((pred * std + mean - y[s]).abs())
    return float(torch.cat(errs).mean())


def train(model, train_set, val_set, cfg: dict, *, checkpoint=None, info=None,
          log=print, time_limit_s: float | None = None) -> dict:
    """Fit ``model`` and restore its best validation state.

    ``train_set`` and ``val_set`` are collated tensors on the model's device.
    ``cfg`` holds lr, weight_decay, eta_min, batch_size and epochs. If
    ``checkpoint`` is a path, the best state is written there on every
    improvement, together with the entries of ``info``. There is no early
    stopping: a run ends at the epoch budget, at ``time_limit_s`` (checked after
    each epoch) or when the user stops it (Ctrl-C after at least one epoch).
    """
    adj, at, bt, nm, y = train_set
    mean, std = float(y.mean()), max(float(y.std()), 1e-6)
    bs, epochs = cfg["batch_size"], cfg["epochs"]
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg["eta_min"])

    best_val, best_state, best_epoch, history = float("inf"), None, -1, []
    t0, end_reason = time.time(), EPOCH_BUDGET
    try:
        for ep in range(epochs):
            model.train()
            order = torch.randperm(len(y))
            total = 0.0
            for b in range(0, len(y), bs):
                i = order[b:b + bs]
                loss = F.l1_loss(model(adj[i], at[i], bt[i], nm[i]), (y[i] - mean) / std)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(i)
            sched.step()
            val = mae(model, val_set, mean, std, bs)
            history.append({"epoch": ep, "train_loss": total / len(y), "val_mae": val})
            if val < best_val:
                best_val, best_epoch = val, ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if checkpoint is not None:
                    torch.save({"state_dict": best_state, "j": model.j, "val_mae_eV": best_val,
                                "epoch": ep, **(info or {})}, checkpoint)
            if (ep + 1) % 10 == 0 or ep == 0:
                log(f"    j={model.j} ep {ep + 1}/{epochs}  train L1 {total / len(y):.4f}  "
                    f"val {val:.4f}  best {best_val:.4f}@{best_epoch}  {time.time() - t0:.0f} s")
            if time_limit_s is not None and ep < epochs - 1 and time.time() - t0 >= time_limit_s:
                end_reason = TIME_LIMIT
                break
    except KeyboardInterrupt:
        if best_state is None:
            raise
        end_reason = MANUAL_STOP
        log(f"    stopped by the user after {len(history)} epochs; best state restored")
    model.load_state_dict(best_state)
    return {"val_mae": best_val, "best_epoch": best_epoch, "epochs_run": len(history),
            "end_reason": end_reason, "target_mean": mean, "target_std": std,
            "seconds": round(time.time() - t0, 1), "history": history}
