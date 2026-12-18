"""Each training loop reports the epochs it ran and why it ended."""
import torch

from mp_qgnns.configs import EARLY_TSP5_PROTOCOL, QM9_PROTOCOL, TSP_CONFIGS, TSP_PROTOCOL
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training import tsp
from mp_qgnns.training.runs import EARLY_STOP, EPOCH_BUDGET, MANUAL_STOP, TIME_LIMIT


def data(n=48, seed=0):
    gen = torch.Generator().manual_seed(seed)
    coords = torch.rand(n, 5, 2, generator=gen)
    heat = torch.zeros(n, 5, 5)
    for i in range(n):
        perm = torch.randperm(5, generator=gen)
        heat[i, perm, perm.roll(-1)] = 1.0
        heat[i, perm.roll(-1), perm] = 1.0
    return (coords[:32], heat[:32]), (coords[32:], heat[32:])


def fit(epochs, **kw):
    torch.manual_seed(0)
    model = build_tsp_model(5, TSP_CONFIGS[5])
    tr, va = data()
    return tsp.fit(model, tr, va, {**EARLY_TSP5_PROTOCOL, "epochs": epochs}, **kw)


def test_fit_epoch_budget_and_time_limit():
    res = fit(3)
    assert (res["epochs_run"], res["end_reason"]) == (3, EPOCH_BUDGET)
    res = fit(3, time_limit_s=0.0)
    assert (res["epochs_run"], res["end_reason"]) == (1, TIME_LIMIT)
    assert [p["epoch"] for p in res["curve"]] == [0]


def test_fit_early_stop():
    res = fit(30, patience=1)
    assert res["end_reason"] == EARLY_STOP
    assert res["epochs_run"] == res["best_epoch"] + 2


def test_manual_stop_keeps_the_best_state():
    calls = []

    def stop_at_second(_line):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt

    res = fit(5, log=stop_at_second)
    assert (res["epochs_run"], res["end_reason"]) == (2, MANUAL_STOP)
    torch.manual_seed(0)
    model = build_tsp_model(5, TSP_CONFIGS[5])
    tr, va = data()
    cfg = {**TSP_CONFIGS[5], "epochs": 5, "batch_size": 16}
    lines = []

    def log(line):
        lines.append(line)
        if len(lines) == 2:
            raise KeyboardInterrupt

    res = tsp.train(model, tr, va, cfg, TSP_PROTOCOL, 0, log=log)
    assert (res["epochs_run"], res["end_reason"]) == (2, MANUAL_STOP)
    assert res["val_bce"] == min(h["val_bce"] for h in res["history"])


def test_train_reports_the_epoch_budget():
    torch.manual_seed(0)
    model = build_tsp_model(5, TSP_CONFIGS[5])
    tr, va = data()
    res = tsp.train(model, tr, va, {**TSP_CONFIGS[5], "epochs": 2, "batch_size": 16}, TSP_PROTOCOL, 0,
                    log=lambda *_: None)
    assert (res["epochs_run"], res["end_reason"]) == (2, EPOCH_BUDGET)
    assert res["best_epoch"] in (1, 2)


def test_qm9_train_reports_the_epoch_budget():
    from mp_qgnns.data_io.qm9 import synthetic_molecules
    from mp_qgnns.models.qm9 import QM9QGNN
    from mp_qgnns.training.qm9 import train

    tensors = synthetic_molecules(6, 24, seed=0)
    split = (tuple(t[:16] for t in tensors), tuple(t[16:] for t in tensors))
    torch.manual_seed(0)
    model = QM9QGNN(6, 1)
    cfg = {**{k: QM9_PROTOCOL[k] for k in ("lr", "weight_decay", "eta_min")}, "batch_size": 8, "epochs": 2}
    res = train(model, *split, cfg, log=lambda *_: None)
    assert (res["epochs_run"], res["end_reason"]) == (2, EPOCH_BUDGET)
