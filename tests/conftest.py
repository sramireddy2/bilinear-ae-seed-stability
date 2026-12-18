import pathlib
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "manifolds" / "src"))

torch.set_default_dtype(torch.float64)


@pytest.fixture
def gen():
    return torch.Generator().manual_seed(0)


@pytest.fixture
def tiny(gen):
    """Factory for random tiny bilinear weights: d = 8, h = 16, k = 6."""
    from seedstab.forms import Bilinear

    def make(d=8, h=16, k=6, sparse=False, density=0.25):
        L = torch.randn(h, d, generator=gen)
        R = torch.randn(h, d, generator=gen)
        C = torch.randn(k, h, generator=gen)
        if sparse:
            C = C * (torch.rand(k, h, generator=gen) < density)
            C = C.to_sparse_csr()
        return Bilinear(L, R, C)
    return make
