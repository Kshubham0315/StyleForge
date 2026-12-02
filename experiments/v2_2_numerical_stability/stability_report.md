# StyleForge v2.2 — Task 03: AMP Numerical Stability Report

**Date:** 2026-12-02  
**GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (`6,140.5 MB` total VRAM)  
**Environment:** PyTorch `2.5.1+cu121`, CUDA `12.1`  
**Workload:** 36-step synthetic 64×64 GAN training (`batch_size=16`, `loss_mode="logistic"`, `lazy_r1=True`, `lazy_interval=16`, `r1_gamma=10.0`, `lr_g=0.0005`, `lr_d=0.001`, `max_grad_norm=10.0`)

---

## 1. Root Cause Confirmed

`MinibatchStdDev.forward()` in `models/common.py` computed `torch.var(y, dim=1, unbiased=False)` and `torch.sqrt(y + self.eps)` with `eps=1e-8` inside the caller's FP16 autocast context:
- Under `torch.amp.autocast("cuda", dtype=torch.float16)`, `1e-8` underflows to **`0.0`** in IEEE 754 FP16.
- Forward outputs remained finite (`True`), but the backward derivative of `sqrt(y + 0.0)` produced `NaN`/`Inf` gradients across `26` parameters in `StyleCritic` (`from_rgb.weight`, `blocks.*`), causing `GradScaler` to skip `36/36` critic updates in Experiment A.
- Disabling `MinibatchStdDev` (`use_minibatch_std=False`) eliminated all FP16 backward NaNs (`0` bad parameters), confirming `MinibatchStdDev` as the primary root cause.
- `AdaIN.forward()` had the same structural risk (`var` + `sqrt(var + 1e-5)` under FP16 autocast) and was hardened identically.

---

## 2. Numerical Fix Applied (`models/common.py`)

- **`MinibatchStdDev.forward()`:** Wrapped variance, `eps` addition, `sqrt`, mean, and expand in `with torch.amp.autocast(x.device.type, enabled=False):` on `x.float()`, then cast the appended channel back with `y.to(dtype=orig_dtype)` before `torch.cat`.
- **`AdaIN.forward()`:** Wrapped `mean`, `var`, and `(x_fp32 - mean) / torch.sqrt(var + self.eps)` in `with torch.amp.autocast(x.device.type, enabled=False):` on `x.float()`, then cast `normalized` back to `orig_dtype` before affine modulation.

---

## 3. Experiment Comparison (A vs B vs C vs D)

| Metric | A: FP16 (Before Fix) | B: FP16 (After Fix) | C: BF16 (After Fix) | D: FP32 (Reference) |
|---|---:|---:|---:|---:|
| Completed 36 Steps | Yes | Yes | Yes | Yes |
| Critic Updates (`d_updates`) | `0 / 36` | `32 / 36` | `36 / 36` | `36 / 36` |
| Critic Skipped (AMP Overflow) | `36` | `4` *(initial backoff)* | `0` | `0` |
| Generator Updates (`g_updates`) | `3 / 36` | `30 / 36` | `36 / 36` | `36 / 36` |
| Generator Skipped (AMP Overflow) | `33` | `6` *(initial backoff)* | `0` | `0` |
| Critic NaN/Inf Grad Steps | `36` | `4` *(caught by scaler)* | `0` | `0` |
| Gen NaN/Inf Grad Steps | `33` | `6` *(caught by scaler)* | `0` | `0` |
| GradScaler Scale (`init -> final`) | `65536 -> 1.11e-16` | `65536 -> 64.0` | N/A | N/A |
| R1 Activation Steps (`eff_gamma=160`) | `[16, 32]` | `[16, 32]` | `[16, 32]` | `[16, 32]` |
| R1 Penalties (`step 16`, `step 32`) | `3e-6`, `3e-6` | `9.276`, `0.238` | `1.606`, `640.501` | `23.545`, `0.782` |
| Peak VRAM (`MB`) | `1,165.00` | `1,267.08` | `1,267.08` | `1,502.29` |
| Throughput (`steps/sec`) | `3.72` | `3.22` | **`5.02`** | `3.91` |

*(Exact per-step telemetry saved in `experiments/v2_2_numerical_stability/stability_comparison.json`.)*

---

## 4. Analysis & Verdict

- **FP16 (Experiment B):** Fixed the catastrophic `MinibatchStdDev` `NaN` (`0/36` -> `32/36` critic updates) and produced finite R1 second-order gradients on steps `16` and `32`. However, `GradScaler` starting at `65536.0` still experienced `4` critic and `6` generator AMP overflow skips during initial scale backoff down to `64.0`.
- **BF16 (Experiment C):** Achieved **0** NaN/Inf gradients, **0** skipped updates (`36/36` D and G updates), `1,267.08 MB` peak VRAM (`15.7%` lower than FP32), and the highest throughput (`5.02 steps/sec`).
- **Verdict:** **PASS WITH LIMITATIONS** — The `MinibatchStdDev` / `AdaIN` FP16 underflow root cause is fixed and verified, BF16 AMP is 100% overflow-free (`36/36` updates), and FP16 AMP stabilizes after `GradScaler` backs off from `65536` to `64`. Full CelebA training validation has not yet been run.
