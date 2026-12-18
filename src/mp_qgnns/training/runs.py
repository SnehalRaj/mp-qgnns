"""Helpers that the experiment scripts share: determinism, seed spreads, end reasons, record names."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

# Why a training run ended. Each training loop returns one of these as ``end_reason``.
EARLY_STOP = "early stop"        # no validation improvement for ``patience`` epochs
EPOCH_BUDGET = "epoch budget"    # every epoch of the budget ran
TIME_LIMIT = "time limit"        # the run reached its time limit at the end of an epoch
MANUAL_STOP = "manual stop"      # the user interrupted the run (Ctrl-C) after at least one epoch


def set_deterministic() -> dict:
    """Ask torch for deterministic kernels, without TF32 and with one CPU thread.

    Seeds stay with the caller: every script seeds torch and numpy before it builds
    a model, and the data loaders shuffle with the seeded global generator. This
    removes the run-to-run differences of one machine. Different hardware or
    library versions can still round differently. Torch warns about any operation
    that has no deterministic version.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    return {"deterministic_algorithms": True, "cudnn_benchmark": False, "tf32": False,
            "cpu_threads": 1, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]}


def seed_sd(values, ddof: int) -> float:
    """Standard deviation over seeds with divisor n - ddof; 0.0 for a single value.

    ``ddof`` is the divisor the paper states for the quantity: 1 for the sample SD
    (n - 1), 0 for the population SD (n).
    """
    values = np.asarray(values, dtype=float)
    if len(values) <= max(ddof, 1):
        return 0.0
    return float(values.std(ddof=ddof))


def record_name(results: Path, name: str, *, partial: bool, resume: bool = False,
                overwrite: bool = False) -> str:
    """The record name a run may write without losing an earlier record.

    A run that resumes (and so adds to) ``results/<name>.json``, or that has
    ``--overwrite``, keeps ``name``. Any other run gets ``<name>-<UTC time>`` if it
    is partial (fewer seeds, cells, sizes or epochs than the default) or if
    ``results/<name>.json`` exists. A partial run therefore never replaces a full
    record, and a stopped run never leaves a shorter record in place of a longer one.
    """
    if resume or overwrite:
        return name
    if partial or (Path(results) / f"{name}.json").exists():
        return f"{name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    return name
