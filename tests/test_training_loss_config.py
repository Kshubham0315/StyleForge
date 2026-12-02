"""Regression tests for GAN loss configuration validation, R1 gamma wiring, and Lazy R1."""

import math
import tempfile
import warnings

import pytest
import torch

from models.critic import StyleCritic
from models.style_generator import StyleGenerator
from training.losses import GANLoss
from training.trainer import GANTrainer


class _SyntheticDataset(torch.utils.data.Dataset):
    def __init__(self, size: int = 8, img_size: int = 64):
        self.size = size
        self.img_size = img_size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(idx)
        return torch.randn(3, self.img_size, self.img_size, generator=g)


def _make_trainer(training_cfg: dict) -> GANTrainer:
    gen = StyleGenerator(
        latent_dim=32,
        style_dim=32,
        num_mapping_layers=2,
        img_size=64,
        base_channels=32,
        max_channels=32,
    )
    critic = StyleCritic(img_size=64, base_channels=32, max_channels=32)
    loader = torch.utils.data.DataLoader(_SyntheticDataset(size=8), batch_size=4)
    config = {
        "experiment": {"exp_dir": tempfile.mkdtemp()},
        "model": {"latent_dim": 32},
        "training": training_cfg,
    }
    return GANTrainer(gen, critic, loader, config, device=torch.device("cpu"))


def test_logistic_loss_configuration():
    trainer = _make_trainer({"loss_mode": "logistic", "r1_gamma": 5.0, "amp": False})
    assert trainer.loss_fn.mode == "logistic"
    assert trainer.loss_mode == "logistic"
    assert trainer.loss_fn.r1_gamma == 5.0


def test_wgan_gp_configuration():
    trainer = _make_trainer({"loss_mode": "wgan_gp", "penalty_weight": 10.0, "amp": False})
    assert trainer.loss_fn.mode == "wgan_gp"
    assert trainer.loss_fn.penalty_weight == 10.0


def test_logistic_lazy_r1_configuration():
    trainer = _make_trainer(
        {
            "loss_mode": "logistic",
            "lazy_r1": True,
            "lazy_interval": 16,
            "r1_gamma": 10.0,
            "amp": False,
        }
    )
    assert trainer.loss_fn.mode == "logistic"
    assert trainer.loss_fn.lazy_r1 is True
    assert trainer.loss_fn.lazy_interval == 16
    assert trainer.loss_fn.r1_gamma == 10.0


def test_legacy_loss_type_compatibility_warns():
    with pytest.warns(DeprecationWarning, match="loss_type"):
        trainer = _make_trainer({"loss_type": "logistic", "r1_gamma": 8.0, "amp": False})
    assert trainer.loss_fn.mode == "logistic"
    assert trainer.config["training"]["loss_mode"] == "logistic"


def test_conflicting_and_missing_loss_config_rejected():
    with pytest.raises(ValueError, match="Conflicting loss configuration"):
        _make_trainer({"loss_mode": "logistic", "loss_type": "wgan_gp", "amp": False})

    with pytest.raises(ValueError, match="Missing required training configuration key 'loss_mode'"):
        _make_trainer({"amp": False})


def test_r1_gamma_applied_independently_of_penalty_weight():
    torch.manual_seed(0)
    critic = StyleCritic(img_size=64, base_channels=32, max_channels=32)
    real = torch.randn(4, 3, 64, 64)
    fake = torch.randn(4, 3, 64, 64)

    loss_g2 = GANLoss(mode="logistic", penalty_weight=10.0, r1_gamma=2.0, lazy_r1=False)
    loss_g6 = GANLoss(mode="logistic", penalty_weight=10.0, r1_gamma=6.0, lazy_r1=False)

    _, stats_2 = loss_g2.critic_loss(critic, real, fake, step=1)
    _, stats_6 = loss_g6.critic_loss(critic, real, fake, step=1)

    assert stats_2["effective_r1_gamma"] == 2.0
    assert stats_6["effective_r1_gamma"] == 6.0
    assert stats_6["penalty"] == pytest.approx(stats_2["penalty"] * 3.0, rel=1e-5)


def test_lazy_r1_interval_and_scaling():
    torch.manual_seed(1)
    critic = StyleCritic(img_size=64, base_channels=32, max_channels=32)
    real = torch.randn(4, 3, 64, 64)
    fake = torch.randn(4, 3, 64, 64)

    loss_lazy = GANLoss(mode="logistic", r1_gamma=5.0, lazy_r1=True, lazy_interval=4)
    loss_dense = GANLoss(mode="logistic", r1_gamma=20.0, lazy_r1=False)

    for step in (1, 2, 3):
        _, stats_skip = loss_lazy.critic_loss(critic, real, fake, step=step)
        assert stats_skip["penalty"] == 0.0
        assert stats_skip["grad_norm"] == 0.0
        assert stats_skip["effective_r1_gamma"] == 0.0

    _, stats_reg = loss_lazy.critic_loss(critic, real, fake, step=4)
    _, stats_dense = loss_dense.critic_loss(critic, real, fake, step=4)
    assert stats_reg["effective_r1_gamma"] == 20.0
    assert stats_reg["penalty"] > 0.0
    assert stats_reg["penalty"] == pytest.approx(stats_dense["penalty"], rel=1e-5)


def test_finite_losses_and_gradient_norms_during_logistic_lazy_r1_steps():
    torch.manual_seed(42)
    trainer = _make_trainer(
        {
            "loss_mode": "logistic",
            "lazy_r1": True,
            "lazy_interval": 2,
            "r1_gamma": 10.0,
            "n_critic": 1,
            "lr_g": 0.0002,
            "lr_d": 0.0002,
            "amp": False,
        }
    )

    trainer.train(total_steps=3, sample_every=100, checkpoint_every=100)
    assert len(trainer.history) == 3

    # Step 1 (non-R1), Step 2 (R1 applied), Step 3 (non-R1)
    assert trainer.history[0]["penalty"] == 0.0
    assert trainer.history[1]["penalty"] > 0.0
    assert trainer.history[2]["penalty"] == 0.0

    for entry in trainer.history:
        assert math.isfinite(entry["g_loss"])
        assert math.isfinite(entry["base_loss"])
        assert math.isfinite(entry["critic_grad_norm"])
        assert math.isfinite(entry["gen_grad_norm"])
        assert entry["critic_grad_norm"] > 0.0
        assert entry["gen_grad_norm"] > 0.0


def test_loss_configuration_persisted_in_checkpoint():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        trainer = _make_trainer(
            {
                "loss_type": "logistic",
                "lazy_r1": True,
                "lazy_interval": 16,
                "r1_gamma": 10.0,
                "amp": False,
            }
        )

    trainer.save_checkpoint("ckpt_loss_cfg.pt")
    ckpt = torch.load(
        trainer.checkpoints_dir / "ckpt_loss_cfg.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert ckpt["config"]["training"]["loss_mode"] == "logistic"
    assert ckpt["config"]["training"]["r1_gamma"] == 10.0
    assert ckpt["config"]["training"]["lazy_r1"] is True
    assert ckpt["config"]["training"]["lazy_interval"] == 16
