"""Put ``src`` on the path so ``pytest`` works without installing the package.

Each test runs with the default dtype its module declares (``DEFAULT_DTYPE``,
float32 if absent), restored afterwards, so modules do not leak dtypes into
each other when the suite runs in one process.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))


@pytest.fixture(autouse=True)
def _module_default_dtype(request):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(getattr(request.module, "DEFAULT_DTYPE", torch.float32))
    yield
    torch.set_default_dtype(previous)
