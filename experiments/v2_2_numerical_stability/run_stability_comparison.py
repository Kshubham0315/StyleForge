"""StyleForge v2.2 Task 03: Controlled 36-Step GPU Numerical Stability Comparison (A/B/C/D)."""

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader
from data.dataset import SyntheticFaceDataset
from models.critic import StyleCritic
from models.style_generator import StyleGenerator
from training.trainer import GANTrainer


def run_experiment(exp_key: str, amp_enabled: bool, amp_dtype: torch.dtype, use_scaler: bool) -> dict:
    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    dataset = SyntheticFaceDataset(num_samples=128, img_size=64, seed=42)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    generator = StyleGenerator(
        latent_dim=512,
        style_dim=512,
        num_mapping_layers=8,
        img_size=64,
        base_channels=512,
        max_channels=512,
    )
    critic = StyleCritic(
        img_size=64,
        base_channels=64,
        max_channels=512,
        use_minibatch_std=True,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"sf_stab_{exp_key}_"))
    config = {
        "experiment": {"name": f"v2_2_stability_{exp_key}", "exp_dir": str(tmp_dir), "seed": 42},
        "model": {"img_size": 64, "latent_dim": 512, "style_dim": 512, "base_channels": 512, "max_channels": 512},
        "training": {
            "batch_size": 16,
            "n_critic": 1,
            "loss_mode": "logistic",
            "lazy_r1": True,
            "lazy_interval": 16,
            "r1_gamma": 10.0,
            "lr_g": 0.0005,
            "lr_d": 0.001,
            "beta1": 0.0,
            "beta2": 0.99,
            "amp": amp_enabled,
            "max_grad_norm": 10.0,
        },
    }

    trainer = GANTrainer(generator, critic, dataloader, config, device=device)
    # Configure autocast dtype & scaler for controlled A/B/C/D comparison
    trainer.use_amp = amp_enabled
    trainer.scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and use_scaler))

    # Patch autocast dtype via monkeypatching torch.amp.autocast inside trainer if BF16
    orig_autocast = torch.amp.autocast

    class _DtypeAutocast:
        def __init__(self, dev_type, enabled=True, **kwargs):
            self.ctx = orig_autocast(dev_type, dtype=amp_dtype, enabled=enabled)

        def __enter__(self):
            return self.ctx.__enter__()

        def __exit__(self, *args):
            return self.ctx.__exit__(*args)

    if amp_enabled and amp_dtype == torch.bfloat16:
        torch.amp.autocast = _DtypeAutocast  # type: ignore

    total_steps = 36
    data_iter = iter(dataloader)
    step_logs = []
    d_updates = 0
    g_updates = 0
    d_skipped = 0
    g_skipped = 0
    d_nan_count = 0
    g_nan_count = 0

    t0 = time.perf_counter()
    try:
        for step in range(1, total_steps + 1):
            try:
                real_images = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                real_images = next(data_iter)
            real_images = real_images.to(device, non_blocking=True)

            scale_before_d = trainer.scaler.get_scale() if use_scaler and amp_enabled else 1.0
            d_stats = trainer.train_step_critic(real_images)
            scale_after_d = trainer.scaler.get_scale() if use_scaler and amp_enabled else 1.0
            d_ovf = (use_scaler and amp_enabled and scale_after_d < scale_before_d)
            if d_ovf:
                d_skipped += 1
            else:
                d_updates += 1
            if not math.isfinite(d_stats.get("critic_grad_norm", float("nan"))):
                d_nan_count += 1

            scale_before_g = trainer.scaler.get_scale() if use_scaler and amp_enabled else 1.0
            g_stats = trainer.train_step_generator(real_images.size(0))
            scale_after_g = trainer.scaler.get_scale() if use_scaler and amp_enabled else 1.0
            g_ovf = (use_scaler and amp_enabled and scale_after_g < scale_before_g)
            if g_ovf:
                g_skipped += 1
            else:
                g_updates += 1
            if not math.isfinite(g_stats.get("gen_grad_norm", float("nan"))):
                g_nan_count += 1

            trainer.global_step += 1
            critic_loss = d_stats.get("base_loss", 0.0) + d_stats.get("penalty", 0.0)
            step_logs.append({
                "step": step,
                "critic_step": trainer.critic_step,
                "g_loss": g_stats.get("g_loss", float("nan")),
                "critic_loss": critic_loss,
                "r1_penalty": d_stats.get("penalty", 0.0),
                "effective_r1_gamma": d_stats.get("effective_r1_gamma", 0.0),
                "gen_grad_norm": g_stats.get("gen_grad_norm", float("nan")),
                "critic_grad_norm": d_stats.get("critic_grad_norm", float("nan")),
                "scaler_scale_after_g": scale_after_g,
                "d_overflow": d_ovf,
                "g_overflow": g_ovf,
            })
    finally:
        torch.amp.autocast = orig_autocast

    elapsed = time.perf_counter() - t0
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)

    r1_steps = [r for r in step_logs if r["effective_r1_gamma"] > 0]
    return {
        "experiment": exp_key,
        "precision": f"amp_{amp_dtype}" if amp_enabled else "fp32",
        "use_scaler": bool(amp_enabled and use_scaler),
        "total_steps": total_steps,
        "completed_all_steps": len(step_logs) == total_steps,
        "elapsed_sec": round(elapsed, 3),
        "steps_per_sec": round(total_steps / elapsed, 2),
        "peak_vram_mb": peak_vram_mb,
        "d_updates": d_updates,
        "d_skipped_amp_overflow": d_skipped,
        "g_updates": g_updates,
        "g_skipped_amp_overflow": g_skipped,
        "critic_nan_inf_grad_count": d_nan_count,
        "gen_nan_inf_grad_count": g_nan_count,
        "all_losses_finite": all(math.isfinite(r["g_loss"]) and math.isfinite(r["critic_loss"]) for r in step_logs),
        "r1_activation_steps": [r["critic_step"] for r in r1_steps],
        "r1_effective_gammas": [r["effective_r1_gamma"] for r in r1_steps],
        "r1_penalties": [round(r["r1_penalty"], 6) for r in r1_steps],
        "final_g_loss": round(step_logs[-1]["g_loss"], 6),
        "final_critic_loss": round(step_logs[-1]["critic_loss"], 6),
        "final_gen_grad_norm": step_logs[-1]["gen_grad_norm"],
        "final_critic_grad_norm": step_logs[-1]["critic_grad_norm"],
        "scaler_initial_scale": 65536.0 if (amp_enabled and use_scaler) else None,
        "scaler_final_scale": step_logs[-1]["scaler_scale_after_g"] if (amp_enabled and use_scaler) else None,
        "key_steps": [r for r in step_logs if r["step"] in (1, 16, 32, 36)],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["A", "B", "C", "D"], required=True)
    args = parser.parse_args()

    out_path = ROOT / "experiments" / "v2_2_numerical_stability" / "stability_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out_path.read_text()) if out_path.exists() else {}

    cfg_map = {
        "A": (True, torch.float16, True),
        "B": (True, torch.float16, True),
        "C": (True, torch.bfloat16, False),
        "D": (False, torch.float32, False),
    }
    amp_en, dtype, scaler = cfg_map[args.exp]
    res = run_experiment(args.exp, amp_en, dtype, scaler)
    data[args.exp] = res
    data["gpu_environment"] = {
        "gpu_name": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "total_vram_mb": round(torch.cuda.mem_get_info(0)[1] / (1024 ** 2), 2),
    }
    out_path.write_text(json.dumps(data, indent=2))
    print(f"=== Experiment {args.exp} ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
