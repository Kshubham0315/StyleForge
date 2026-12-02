"""Regression tests for AMP FP16/BF16 numerical stability in MinibatchStdDev and AdaIN."""

import pytest
import torch

from models.common import AdaIN, MinibatchStdDev


def test_minibatch_stddev_fp32_forward_and_backward_finite():
    layer = MinibatchStdDev()
    x = torch.randn(8, 16, 4, 4, requires_grad=True)
    out = layer(x)

    assert out.shape == (8, 17, 4, 4)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_minibatch_stddev_near_zero_variance_finite_gradients():
    layer = MinibatchStdDev()
    # Constant batch -> zero variance across minibatch
    x = torch.ones(8, 16, 4, 4, requires_grad=True)
    out = layer(x)

    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_adain_fp32_behavior_and_near_zero_variance():
    adain = AdaIN(style_dim=32, num_features=16)
    x = torch.ones(4, 16, 8, 8, requires_grad=True)
    w = torch.randn(4, 32, requires_grad=True)

    out = adain(x, w)
    assert out.shape == (4, 16, 8, 8)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for AMP FP16 test")
def test_minibatch_stddev_fp16_autocast_cuda_finite():
    device = torch.device("cuda")
    layer = MinibatchStdDev().to(device)
    # Constant and random FP16 inputs under FP16 autocast
    for x_init in (
        torch.ones(16, 512, 4, 4, device=device, dtype=torch.float16),
        torch.randn(16, 512, 4, 4, device=device, dtype=torch.float16) * 1e-3,
    ):
        x = x_init.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = layer(x)
        assert out.shape == (16, 513, 4, 4)
        assert out.dtype == torch.float16
        assert torch.isfinite(out).all()

        out.sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    reason="CUDA BF16 support required",
)
def test_minibatch_stddev_bf16_autocast_cuda_finite():
    device = torch.device("cuda")
    layer = MinibatchStdDev().to(device)
    x = torch.ones(16, 512, 4, 4, device=device, dtype=torch.bfloat16, requires_grad=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = layer(x)

    assert out.shape == (16, 513, 4, 4)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for AMP AdaIN test")
def test_adain_mixed_precision_cuda_finite():
    device = torch.device("cuda")
    adain = AdaIN(style_dim=64, num_features=32).to(device)
    x = torch.ones(8, 32, 8, 8, device=device, dtype=torch.float16, requires_grad=True)
    w = torch.randn(8, 64, device=device, dtype=torch.float16, requires_grad=True)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = adain(x, w)

    assert out.shape == (8, 32, 8, 8)
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()
