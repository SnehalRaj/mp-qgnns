"""Training, beam-search decoding and tour-ratio evaluation for the TSP model.

This follows the TSP training script of the authors' research code: Adam on all
parameters, cosine annealing per epoch, gradient norm clipped to 1, a balanced BCE,
validation after every epoch, early stopping, and the best validation state
restored at the end. Batches come from torch DataLoaders seeded by the global RNG,
so a seed fixes the shuffling as in the producer. ``fit`` is the variant behind
Fig. 3 and Fig. 4b: it does not reseed and records a learning curve.

``train`` and ``fit`` return the number of epochs run and the reason the run
ended (``training.runs``): early stop, epoch budget, time limit (``time_limit_s``,
checked at the end of each epoch) or manual stop (Ctrl-C after at least one
epoch; the best state is restored and returned).
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .runs import EARLY_STOP, EPOCH_BUDGET, MANUAL_STOP, TIME_LIMIT


def balanced_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Edge BCE over the whole batch (diagonal included), positives weighted by #neg / #pos."""
    pos = target.sum()
    neg = target.numel() - pos
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=neg / (pos + 1e-8))


def make_loader(coords, heatmaps, batch_size: int, shuffle: bool, cuda: bool = False) -> DataLoader:
    """On a GPU, two persistent workers as in the paper's runs.

    Persistent workers draw one seed from the global RNG per loader instead of one
    per epoch, so they change the shuffling of the second and later epochs.
    """
    workers = 2 if cuda else 0
    return DataLoader(TensorDataset(coords, heatmaps), batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=cuda, persistent_workers=workers > 0)


def beam_search(log_probs: torch.Tensor, beam_width: int) -> torch.Tensor:
    """Tours [B, n] from edge log-probabilities [B, n, n], each starting at city 0.

    A beam's score is the sum of log p over the n - 1 edges of its path; the
    closing edge is not scored. The highest-scoring complete path is returned.
    """
    B, n, _ = log_probs.shape
    K, neg = beam_width, -1e30
    tours = torch.zeros(B, K, 1, dtype=torch.long, device=log_probs.device)
    visited = torch.zeros(B, K, n, dtype=torch.bool, device=log_probs.device)
    visited[..., 0] = True
    scores = torch.full((B, K), neg, device=log_probs.device)
    scores[:, 0] = 0.0
    for _ in range(n - 1):
        step = log_probs.gather(1, tours[..., -1:].expand(B, K, n)).masked_fill(visited, neg)
        scores, top = (scores.unsqueeze(-1) + step).view(B, K * n).topk(K, dim=-1)
        parent, city = top // n, top % n
        tours = torch.cat([tours.gather(1, parent.unsqueeze(-1).expand_as(tours)),
                           city.unsqueeze(-1)], dim=-1)
        visited = visited.gather(1, parent.unsqueeze(-1).expand(B, K, n))
        visited.scatter_(2, city.unsqueeze(-1), True)
    return tours[torch.arange(B, device=log_probs.device), scores.argmax(dim=-1)]


def train_epoch(model, loader, opt, grad_clip: float, device="cpu") -> float:
    """One pass over ``loader``; returns the mean training BCE."""
    model.train()
    total, steps = 0.0, 0
    for c, t in loader:
        c, t = c.to(device), t.to(device)
        opt.zero_grad(set_to_none=True)
        loss = balanced_bce(model(c), t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        opt.step()
        total += loss.item()
        steps += 1
    return total / max(steps, 1)


def mean_bce(model, loader, device="cpu") -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for c, t in loader:
            total += balanced_bce(model(c.to(device)), t.to(device)).item()
    return total / max(len(loader), 1)


def train(model, train_set, val_set, cfg: dict, protocol: dict, seed: int, *,
          device="cpu", checkpoint=None, log=print, time_limit_s: float | None = None) -> dict:
    """Train with early stopping on the validation BCE; restores the best state.

    ``train_set`` and ``val_set`` are (coords, heatmaps). If ``checkpoint`` is a
    path, the best state is written there on every improvement. ``best_epoch`` in
    the result counts from 1, as in the research code's benchmark records; the
    log and the checkpoint count from 0.
    """
    epochs, patience = cfg["epochs"], protocol["patience"]
    cuda = torch.device(device).type == "cuda"
    train_loader = make_loader(*train_set, cfg["batch_size"], shuffle=True, cuda=cuda)
    val_loader = make_loader(*val_set, protocol["val_batch_size"], shuffle=False, cuda=cuda)
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=protocol["eta_min"])

    best_val, best_state, best_epoch, no_improve, history = float("inf"), None, 0, 0, []
    start, end_reason = time.time(), EPOCH_BUDGET
    try:
        for epoch in range(epochs):
            train_bce = train_epoch(model, train_loader, opt, protocol["grad_clip"], device)
            sched.step()
            val = mean_bce(model, val_loader, device)
            history.append({"epoch": epoch, "train_bce": train_bce, "val_bce": val})
            if val < best_val:
                best_val, best_epoch, no_improve = val, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if checkpoint is not None:
                    torch.save({"state_dict": best_state, "epoch": best_epoch, "val_bce": best_val,
                                "seed": seed}, checkpoint)
            else:
                no_improve += 1
            log(f"  epoch {epoch:4d}  train {history[-1]['train_bce']:.4f}  val {val:.4f}  "
                f"best {best_val:.4f}@{best_epoch}  {(time.time() - start) / (epoch + 1):.1f} s/epoch")
            if no_improve >= patience:
                end_reason = EARLY_STOP
                break
            if time_limit_s is not None and epoch < epochs - 1 and time.time() - start >= time_limit_s:
                end_reason = TIME_LIMIT
                break
    except KeyboardInterrupt:
        if best_state is None:
            raise
        end_reason = MANUAL_STOP
        log(f"  stopped by the user after {len(history)} epochs; best state restored")
    model.load_state_dict(best_state)
    return {"val_bce": best_val, "best_epoch": best_epoch + 1, "epochs_run": len(history),
            "end_reason": end_reason, "history": history}


def fit(model, train_set, val_set, cfg: dict, *, patience: int | None = None,
        record_every: int = 1, log=None, time_limit_s: float | None = None) -> dict:
    """Adam with cosine annealing over ``cfg["epochs"]``, the best validation state restored.

    The caller seeds: model initialisation and shuffling follow the global RNG
    from there on. ``patience=None`` trains every epoch. The curve keeps every
    ``record_every``-th epoch, the last one and the one that stops the run.
    ``best_epoch`` counts from 0.
    """
    epochs = cfg["epochs"]
    train_loader = make_loader(*train_set, cfg["batch_size"], shuffle=True)
    val_loader = make_loader(*val_set, cfg["val_batch_size"], shuffle=False)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg["eta_min"])
    best_val, best_state, best_epoch, no_improve, curve = float("inf"), None, 0, 0, []
    start, end_reason, done = time.time(), EPOCH_BUDGET, 0
    try:
        for epoch in range(epochs):
            train_bce = train_epoch(model, train_loader, opt, cfg["grad_clip"])
            sched.step()
            val = mean_bce(model, val_loader)
            if val < best_val:
                best_val, best_epoch, no_improve = val, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                no_improve += 1
            done = epoch + 1
            stop = patience is not None and no_improve >= patience
            timed_out = (time_limit_s is not None and epoch < epochs - 1
                         and time.time() - start >= time_limit_s)
            if epoch % record_every == 0 or epoch == epochs - 1 or stop or timed_out:
                curve.append({"epoch": epoch, "train_bce": train_bce, "val_bce": val,
                              "best_val_bce": best_val})
            if log is not None:
                log(f"  epoch {epoch:4d}  train {train_bce:.4f}  val {val:.4f}  best {best_val:.4f}")
            if stop:
                end_reason = EARLY_STOP
                break
            if timed_out:
                end_reason = TIME_LIMIT
                break
    except KeyboardInterrupt:
        if best_state is None:
            raise
        end_reason = MANUAL_STOP
    model.load_state_dict(best_state)
    return {"best_val_bce": best_val, "best_epoch": best_epoch, "epochs_run": done,
            "end_reason": end_reason, "curve": curve, "best_state": best_state}


def tour_ratios(model, coords, lengths, beam_width: int, batch_size: int = 128,
                device="cpu") -> np.ndarray:
    """Decoded tour length / optimal length for each instance.

    The model sees the instances in batches of ``batch_size``, in order (its batch
    norms use batch statistics). The coordinates are used only to measure the
    chosen tour, never to choose it.
    """
    model.eval()
    ratios = []
    with torch.no_grad():
        for start in range(0, len(coords), batch_size):
            c = coords[start:start + batch_size].to(device)
            B, n, _ = c.shape
            log_probs = torch.log(torch.sigmoid(model(c)).clamp(min=1e-10))
            tours = beam_search(log_probs, beam_width)
            pts = c.gather(1, tours.unsqueeze(-1).expand(B, n, 2))
            dist = (pts - pts.roll(-1, dims=1)).norm(dim=-1).sum(dim=-1).cpu().numpy()
            ratios.extend(float(dist[i]) / float(lengths[start + i]) for i in range(B))
    return np.array(ratios)


def freeze(model, part: str, zero: bool = False) -> None:
    """Keep the "quantum" or the "classical" parameters of a TSP model where they are.

    The quantum ones are the trainable layers and the final pyramid. ``zero``
    also sets the frozen parameters to zero.
    """
    for name, p in model.named_parameters():
        if name.startswith(("trainable_layers", "final_pyramid")) == (part == "quantum"):
            p.requires_grad = False
            if zero:
                p.data.zero_()


def fit_and_test(build, train_set, val_set, test_set, cfg: dict, seed: int, *,
                 patience: int | None = None, log=None) -> dict:
    """Seed, build, ``fit`` and score on the test split, as the producer's ablation drivers did.

    ``build()`` runs after torch and numpy are seeded, so the seed fixes the
    initialisation and then the shuffling. ``test_set`` is (coords, heatmaps,
    optimal lengths); the test BCE and the tours use batches of
    ``cfg["test_batch_size"]``.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build()
    res = fit(model, train_set, val_set, cfg, patience=patience, log=log)
    test_loader = make_loader(*test_set[:2], cfg["test_batch_size"], shuffle=False)
    test_bce = mean_bce(model, test_loader)
    r = tour_ratios(model, test_set[0], test_set[2], cfg["beam_width"], cfg["test_batch_size"])
    return {"model": model, "val_bce": res["best_val_bce"], "best_epoch": res["best_epoch"],
            "epochs_run": res["epochs_run"], "end_reason": res["end_reason"],
            "test_bce": test_bce, "tour_mean": float(r.mean()),
            "tour_std": float(r.std()), "curve": res["curve"]}
