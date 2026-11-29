"""
Main components
---------------
1. Generator:
   - 1D UNet-like convolutional encoder-decoder
   - Transformer bottleneck
   - skip connections
   - Tanh output

2. Discriminator / Critic:
   - 3 Conv1D layers with kernel sizes (65, 33, 17)
   - Transformer encoder with CLS token
   - scalar critic score output
   - optional self-supervised transformation classification head

3. Training:
   - WGAN-GP loss
   - gradient penalty
   - self-supervised pretraining support
   - GAN fine-tuning support

Expected tensor shapes
----------------------
PPG: (B, 1, T)
ECG: (B, 1, T)

"""

from __future__ import annotations

import os
import json
import hashlib
import math
import inspect
import yaml
import copy
import random
import argparse
import re
from datetime import datetime
from dataclasses import asdict, fields
from importlib import import_module
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List, Union

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from self_supervised_transformation import apply_transformation


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)


# ============================================================
# Configuration
# ============================================================

@dataclass
class ModelConfig:
    # Optional run name. Combined with YAML filename and timestamp in results/.
    model_name: str = "ppg_to_ecg_gan"

    # Experiment tracking:
    wandb_enabled: bool = True
    wandb_project: str = "ppg-to-ecg"
    wandb_entity: Optional[str] = None  # Team/account; None = default account
    wandb_mode: str = "online"        # "online", "offline" or "disabled"
    wandb_group: Optional[str] = None  # Groups runs of one experiment series in W&B

    # signal
    sampling_rate: int = 130
    in_channels: int = 1
    out_channels: int = 1

    # UNet encoder/decoder depth
    num_unet_layers: int = 4
    base_channels: int = 8

    # transformer bottleneck in generator
    gen_transformer_dim: int = 16
    gen_transformer_layers: int = 2
    gen_transformer_heads: int = 2
    gen_transformer_mlp_ratio: int = 4
    gen_transformer_dropout: float = 0.1
    max_tokens: int = 4096

    # discriminator CNN encoder
    disc_conv_channels: Tuple[int, ...] = (64, 128, 256)
    disc_conv_kernels: Tuple[int, ...] = (65, 33, 17)
    disc_conv_stride: int = 1

    # discriminator transformer
    disc_model_dim: int = 256
    disc_transformer_layers: int = 2
    disc_transformer_heads: int = 2
    disc_ffn_dim: int = 512
    disc_dropout: float = 0.1
    disc_max_tokens: int = 8192

    # self-supervised pretraining head
    ssl_hidden_dim1: int = 128
    ssl_hidden_dim2: int = 128
    ssl_num_classes: int = 6  # six transformations

    # fine-tuning discriminator head
    finetune_hidden_dim1: int = 512
    finetune_hidden_dim2: int = 256

    # training
    batch_size: int = 128
    epochs_pretrain: int = 90
    epochs_gan: int = 90
    lr_generator: float = 1e-4
    lr_discriminator: float = 1e-4
    betas: Tuple[float, float] = (0.5, 0.9)
    lambda_gp: float = 10.0
    lambda_l1: float = 10.0
    n_critic: int = 5
    early_stopping_patience: int = 12

    # data & dataset
    data_loader: str = "alyx_data:load_alyx_segments"
    data_dir: Optional[Union[Path, str]] = None
    # Validation and test sets ALWAYS contain a fixed number of subjects,
    # drawn first (from all participants). data_fraction is applied only to
    # the REMAINING subjects and controls the size of the TRAINING set.
    num_val_subjects: int = 2
    num_test_subjects: int = 2
    data_fraction: float = 1.0  # Fraction of remaining (non-val/test) SUBJECTS used for training
    window_seconds: float = 8.0
    overlap: float = 0.2
    # Optional subject ID (or list of IDs) forced into the test set; the rest
    # of the test set (up to num_test_subjects) is drawn randomly.
    held_out_subject: Optional[Union[str, int, List[Union[str, int]]]] = None

    # environment & execution
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    check_data: bool = False

    def __post_init__(self):
        if self.wandb_mode not in {"online", "offline", "disabled"}:
            raise ValueError("wandb_mode must be 'online', 'offline' or 'disabled'")
        if not isinstance(self.data_fraction, (int, float)) or not math.isfinite(self.data_fraction) or not 0 < self.data_fraction <= 1:
            raise ValueError("data_fraction must be in (0, 1], e.g. 0.25")
        for name in ("num_val_subjects", "num_test_subjects", "num_unet_layers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        # Fail before data loading if the window cannot pass through the U-Net.
        # Uses the loaders' window formula: round(window_seconds * sampling_rate).
        # max_tokens is checked in main() on the real window length only.
        window_size = int(round(self.window_seconds * self.sampling_rate))
        check_unet_window(window_size, self.num_unet_layers)
        # Konwersja list z YAML-a na tuple
        if isinstance(self.disc_conv_channels, list):
            self.disc_conv_channels = tuple(self.disc_conv_channels)
        if isinstance(self.disc_conv_kernels, list):
            self.disc_conv_kernels = tuple(self.disc_conv_kernels)
        if isinstance(self.betas, list):
            self.betas = tuple(self.betas)

        # Konwersja data_dir ze str na Path (jeśli podano)
        if self.data_dir is not None:
            self.data_dir = Path(self.data_dir)

        # Obsługa dynamicznego przydzielania urządzenia
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"

    @classmethod
    def read_file(cls, filename: str = "base.yaml", config_dir: str = "configs",
                  overrides: Optional[Dict[str, object]] = None) -> "ModelConfig":
        """Wczytuje plik YAML (ścieżka lub nazwa w 'configs/') i nakłada overrides.

        Overrides są nakładane PRZED walidacją w __post_init__, więc złe
        wartości z linii poleceń kończą się tym samym błędem co w YAML-u.
        """
        file_path = Path(filename)
        if not file_path.is_file():
            file_path = Path(config_dir) / filename

        if not file_path.exists():
            raise FileNotFoundError(f"Nie znaleziono pliku konfiguracji: {file_path.resolve()}")

        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"Nieznane klucze w {file_path}: {unknown}")
        if overrides:
            unknown = sorted(set(overrides) - known)
            if unknown:
                raise ValueError(f"Nieznane klucze w --set: {unknown}")
            data.update(overrides)

        return cls(**data)


def check_unet_window(window_size: int, num_unet_layers: int,
                      max_tokens: Optional[int] = None) -> None:
    """Each U-Net level halves the length, so the window must divide by 2^N."""
    factor = 2 ** num_unet_layers
    if window_size % factor:
        allowed = [n for n in range(1, 13) if window_size % 2 ** n == 0]
        raise ValueError(
            f"Window of {window_size} samples is not divisible by 2^{num_unet_layers}={factor} "
            f"(num_unet_layers={num_unet_layers}). Allowed num_unet_layers for this window: "
            f"{allowed or 'none'}; otherwise change window_seconds.")
    if max_tokens is not None and window_size // factor > max_tokens:
        raise ValueError(
            f"Generator bottleneck has {window_size // factor} tokens, "
            f"more than max_tokens={max_tokens}")


def parse_override(item: str) -> Tuple[str, object]:
    """Parse 'key=value'; the value is read as YAML (0.25, [8, 16], null, true)."""
    key, sep, raw = item.partition("=")
    key = key.strip()
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"Oczekiwano KLUCZ=WARTOŚĆ, otrzymano: {item!r}")
    return key, yaml.safe_load(raw)


CFG = ModelConfig()


# ============================================================
# Experiment directory and Weights & Biases logging
# ============================================================

def _yaml_safe(value):
    """Convert dataclass values into plain YAML types (without Python tags)."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _yaml_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_yaml_safe(v) for v in value]
    return value


def _run_slug(value: str) -> str:
    """Make a readable, file-system-safe run name."""
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_-").lower() or "model"


def create_run_directory(cfg: ModelConfig, config_file: str, run_tag: Optional[str] = None) -> Path:
    """Create results/<model>_<config>[_<tag>]_<timestamp>/ """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    tag = f"_{_run_slug(run_tag)}" if run_tag else ""
    run_stem = f"{_run_slug(cfg.model_name)}_{_run_slug(Path(config_file).stem)}{tag}_{timestamp}"
    results_root = Path("results")
    results_root.mkdir(parents=True, exist_ok=True)
    run_dir = results_root / run_stem
    suffix = 2
    while run_dir.exists():
        run_dir = results_root / f"{run_stem}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)

    config_text = yaml.safe_dump(_yaml_safe(asdict(cfg)), allow_unicode=True, sort_keys=False)
    (run_dir / "config.yaml").write_text(config_text, encoding="utf-8")
    print(f"Experiment directory: {run_dir.resolve()}")
    return run_dir


def create_wandb_run(cfg: ModelConfig, run_dir: Path):
    """Create one optional W&B run for both SSL and GAN.

    Only metrics and hyperparameters are logged; raw PPG/ECG are not uploaded.
    """
    if not cfg.wandb_enabled:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B tracking is enabled. Install the SDK: python -m pip install wandb"
        ) from exc

    # Avoid publishing local filesystem paths and subject identifiers as cloud metadata.
    run_config = _yaml_safe(asdict(cfg))
    run_config.pop("data_dir", None)
    run_config.pop("held_out_subject", None)

    run = wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        name=run_dir.name,
        dir=str(run_dir),
        mode=cfg.wandb_mode,
        group=cfg.wandb_group,
        config=run_config,
        tags=["PPG-to-ECG", "WGAN-GP"],
    )

    # SSL and GAN restart epoch counting independently without clashing on W&B's
    # global internal step. Log one dictionary per epoch in each stage.
    run.define_metric("ssl_epoch")
    run.define_metric("ssl/*", step_metric="ssl_epoch")
    run.define_metric("gan_epoch")
    run.define_metric("gan/*", step_metric="gan_epoch")
    print(f"W&B logging: {cfg.wandb_mode} | project={cfg.wandb_project} | run={run.name}")
    if cfg.wandb_mode == "online" and getattr(run, "url", None):
        print(f"W&B dashboard: {run.url}")
    return run


def save_best_checkpoint(
    run_dir: Path,
    cfg: ModelConfig,
    generator: nn.Module,
    discriminator: nn.Module,
    history: dict,
) -> Path:
    """Save the best validation-L1 GAN weights ONCE, after GAN training.

    train_wgan_gp restores the generator and the matching critic from the best
    validation epoch before returning. This checkpoint is for inference/model
    loading, not full optimizer-state training resumption.
    """
    best_epoch = history["best_epoch"]
    if not best_epoch:
        raise RuntimeError("Cannot checkpoint a GAN that did not complete any epoch")

    def to_cpu_state_dict(model):
        return {name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()}

    checkpoint = {
        "model_name": cfg.model_name,
        "config": _yaml_safe(asdict(cfg)),
        "best_epoch": best_epoch,
        "selection_metric": "validation_l1" if history["best_val_l1"] is not None else "last_epoch_no_validation",
        "best_val_l1": history["best_val_l1"],
        "generator_state_dict": to_cpu_state_dict(generator),
        "discriminator_state_dict": to_cpu_state_dict(discriminator),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    path = run_dir / "best_model.pt"
    temp_path = run_dir / "best_model.pt.tmp"
    try:
        torch.save(checkpoint, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Best GAN checkpoint: {path.resolve()} (epoch {best_epoch})")
    return path


def evaluate_generator(generator: nn.Module, loader: DataLoader, device: str):
    """Compute sample-weighted L1, global RMSE and mean window-wise Pearson r."""
    generator.eval()
    abs_sum = sq_sum = corr_sum = 0.0
    elements = windows = 0
    with torch.no_grad():
        for ppg, real_ecg in loader:
            ppg = ppg.to(device)
            real_ecg = real_ecg.to(device)
            fake_ecg = generator(ppg)
            difference = fake_ecg - real_ecg
            abs_sum += difference.abs().sum().item()
            sq_sum += difference.square().sum().item()
            elements += difference.numel()

            real_flat = real_ecg.reshape(real_ecg.size(0), -1)
            fake_flat = fake_ecg.reshape(fake_ecg.size(0), -1)
            real_centered = real_flat - real_flat.mean(dim=1, keepdim=True)
            fake_centered = fake_flat - fake_flat.mean(dim=1, keepdim=True)
            numerator = (real_centered * fake_centered).sum(dim=1)
            denominator = (
                real_centered.square().sum(dim=1) *
                fake_centered.square().sum(dim=1)
            ).sqrt().clamp_min(1e-12)
            corr_sum += (numerator / denominator).sum().item()
            windows += ppg.size(0)

    if elements == 0:
        raise ValueError("Cannot evaluate on an empty dataset")
    return {
        "l1": abs_sum / elements,
        "rmse": math.sqrt(sq_sum / elements),
        "pearson": corr_sum / windows,
    }


# ============================================================
# Positional embedding
# ============================================================

class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, dim: int):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)

    def forward(self, x: torch.Tensor):
        # x: (B, T, D)
        T = x.size(1)
        return x + self.pos_embed[:, :T, :]


# ============================================================
# Transformer blocks
# ============================================================

class TransformerEncoderBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, causal: bool = False):
        # x: (B, T, D)
        residual = x
        x_norm = self.norm1(x)

        attn_mask = None
        if causal:
            T = x.shape[1]
            attn_mask = torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool),
                diagonal=1
            )

        attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=attn_mask, need_weights=False)
        x = residual + attn_out

        x = x + self.mlp(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, causal: bool = False):
        for blk in self.blocks:
            x = blk(x, causal=causal)
        return self.norm(x)


# ============================================================
# Generator modules
# ============================================================

class ConvBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 1, padding: Optional[int] = None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, stride=1, padding=padding),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DownsampleBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = ConvBlock1D(in_ch, out_ch)
        self.down = nn.Conv1d(out_ch, out_ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        feat = self.conv(x)
        down = self.down(feat)
        return feat, down


class UpsampleBlock1D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
        self.conv = ConvBlock1D(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)

        # match lengths if needed
        if x.size(-1) != skip.size(-1):
            min_len = min(x.size(-1), skip.size(-1))
            x = x[..., :min_len]
            skip = skip[..., :min_len]

        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class GeneratorTransformerBottleneck(nn.Module):
    """
    CNN feature map -> channel expansion to transformer dim -> tokens -> transformer -> back
    """

    def __init__(self, in_channels: int, transformer_dim: int, depth: int, heads: int, mlp_ratio: int, dropout: float, max_tokens: int):
        super().__init__()
        self.proj_in = nn.Conv1d(in_channels, transformer_dim, kernel_size=1)
        self.pos_embed = LearnedPositionalEmbedding(max_tokens, transformer_dim)
        self.transformer = TransformerEncoder(
            dim=transformer_dim,
            depth=depth,
            num_heads=heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.proj_out = nn.Conv1d(transformer_dim, in_channels, kernel_size=1)

    def forward(self, x):
        # x: (B, C, T)
        x = self.proj_in(x)          # (B, D, T)
        x = x.transpose(1, 2)        # (B, T, D)
        x = self.pos_embed(x)
        x = self.transformer(x, causal=False)
        x = x.transpose(1, 2)        # (B, D, T)
        x = self.proj_out(x)         # (B, C, T)
        return x


def unet_level_channels(base: int, depth: int) -> List[int]:
    """Encoder channels per U-Net level: base * 2^(i-1), capped at base * 8."""
    return [base * 2 ** min(level, 3) for level in range(depth)]


class PPGtoECGGenerator(nn.Module):
    """
    UNet-inspired 1D CNN encoder-decoder with Transformer.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        base = cfg.base_channels
        depth = cfg.num_unet_layers
        self.depth = depth

        # Channels of encoder level i (1-based): base * 2^(i-1), capped at base * 8.
        # With depth=4 this is exactly the original 8 -> 16 -> 32 -> 64 (for base=8).
        channels = unet_level_channels(base, depth)

        # Encoder. Modules are named enc1..encN (not a ModuleList) so state_dict
        # keys stay identical to the original fixed 4-level model and old
        # checkpoints keep loading. Creation order is also unchanged, so a
        # given seed yields the same initial weights as before.
        in_ch = cfg.in_channels
        for level, out_ch in enumerate(channels, start=1):
            self.add_module(f"enc{level}", DownsampleBlock1D(in_ch, out_ch))
            in_ch = out_ch

        bottleneck_ch = channels[-1]
        self.bottleneck_conv = ConvBlock1D(bottleneck_ch, bottleneck_ch)

        # Transformer branch after CNN encoder
        # channels expanded from 8 to 16 after encoder feature map;
        # here we apply transformer with projection to transformer_dim.
        self.transformer_bottleneck = GeneratorTransformerBottleneck(
            in_channels=bottleneck_ch,
            transformer_dim=cfg.gen_transformer_dim,
            depth=cfg.gen_transformer_layers,
            heads=cfg.gen_transformer_heads,
            mlp_ratio=cfg.gen_transformer_mlp_ratio,
            dropout=cfg.gen_transformer_dropout,
            max_tokens=cfg.max_tokens,
        )

        # Decoder with skip connections, built deepest-first (decN .. dec1).
        # dec_i: input and skip have channels[i-1], output has the channels of
        # the next shallower level (base for dec1).
        for level in range(depth, 0, -1):
            ch = channels[level - 1]
            out_ch = channels[level - 2] if level > 1 else base
            self.add_module(f"dec{level}", UpsampleBlock1D(ch, ch, out_ch))

        self.final = nn.Sequential(
            nn.Conv1d(base, cfg.out_channels, kernel_size=7, padding=3),
            nn.Tanh(),
        )

    def forward(self, ppg: torch.Tensor):
        # ppg: (B, 1, T); T must be divisible by 2^depth, otherwise the
        # decoder output would be shorter than the input.
        factor = 2 ** self.depth
        if ppg.size(-1) % factor:
            raise ValueError(
                f"Input length {ppg.size(-1)} is not divisible by 2^{self.depth}={factor} "
                f"(num_unet_layers={self.depth})")

        skips = []
        x = ppg
        for level in range(1, self.depth + 1):
            skip, x = getattr(self, f"enc{level}")(x)
            skips.append(skip)

        x = self.bottleneck_conv(x)
        x = self.transformer_bottleneck(x)

        for level in range(self.depth, 0, -1):
            x = getattr(self, f"dec{level}")(x, skips[level - 1])

        ecg_hat = self.final(x)
        return ecg_hat


# ============================================================
# Discriminator / Critic modules
# ============================================================

class CNNFeatureEncoder1D(nn.Module):
    """
    Three Conv1D layers:
    kernels = (65, 33, 17)
    channels = (64, 128, 256)
    stride = 1
    LayerNorm at first layer and encoder output
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        c1, c2, c3 = cfg.disc_conv_channels
        k1, k2, k3 = cfg.disc_conv_kernels

        self.conv1 = nn.Conv1d(1, c1, kernel_size=k1, stride=cfg.disc_conv_stride, padding=k1 // 2)
        self.conv2 = nn.Conv1d(c1, c2, kernel_size=k2, stride=cfg.disc_conv_stride, padding=k2 // 2)
        self.conv3 = nn.Conv1d(c2, c3, kernel_size=k3, stride=cfg.disc_conv_stride, padding=k3 // 2)

        self.ln1 = nn.LayerNorm(c1)
        self.ln_out = nn.LayerNorm(c3)

        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor):
        # x: (B, 1, T)

        x = self.conv1(x)            # (B, 64, T)
        x = x.transpose(1, 2)        # (B, T, 64)
        x = self.ln1(x)
        x = x.transpose(1, 2)
        x = self.act(x)

        x = self.act(self.conv2(x))  # (B, 128, T)
        x = self.act(self.conv3(x))  # (B, 256, T)

        x = x.transpose(1, 2)        # (B, T, 256)
        x = self.ln_out(x)
        return x


class ECGTransformerDiscriminator(nn.Module):
    """
    Transformer critic with CLS token.
    Supports:
    - critic score output for WGAN-GP
    - optional SSL head for transformation classification
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.feature_encoder = CNNFeatureEncoder1D(cfg)

        self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.disc_model_dim) * 0.02)
        self.pos_embed = LearnedPositionalEmbedding(cfg.disc_max_tokens, cfg.disc_model_dim)

        self.transformer = TransformerEncoder(
            dim=cfg.disc_model_dim,
            depth=cfg.disc_transformer_layers,
            num_heads=cfg.disc_transformer_heads,
            mlp_ratio=cfg.disc_ffn_dim // cfg.disc_model_dim,
            dropout=cfg.disc_dropout,
        )

        # WGAN critic head -> scalar
        self.critic_head = nn.Linear(cfg.disc_model_dim, 1)

        # self-supervised pretraining head
        self.ssl_head = nn.Sequential(
            nn.Linear(cfg.disc_model_dim, cfg.ssl_hidden_dim1),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.ssl_hidden_dim1, cfg.ssl_hidden_dim2),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.ssl_hidden_dim2, cfg.ssl_num_classes),
        )

        # fine-tuning discriminator auxiliary head
        self.finetune_head = nn.Sequential(
            nn.Linear(cfg.disc_model_dim, cfg.finetune_hidden_dim1),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.finetune_hidden_dim1, cfg.finetune_hidden_dim2),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.finetune_hidden_dim2, 1),
        )

    def forward_features(self, ecg: torch.Tensor):
        # ecg: (B, 1, T)
        x = self.feature_encoder(ecg)    # (B, T, 256)

        B = x.size(0)
        cls = self.cls_token.expand(B, -1, -1)   # (B,1,256)
        x = torch.cat([cls, x], dim=1)           # (B,T+1,256)
        x = self.pos_embed(x)
        x = self.transformer(x, causal=False)

        e_cls = x[:, 0]                          # (B,256)
        return e_cls, x

    def forward(self, ecg: torch.Tensor, mode: str = "critic"):
        e_cls, contextual = self.forward_features(ecg)

        if mode == "critic":
            return self.critic_head(e_cls).squeeze(-1)

        if mode == "ssl":
            return self.ssl_head(e_cls)

        if mode == "finetune":
            return self.finetune_head(e_cls).squeeze(-1)

        raise ValueError(f"Unknown mode: {mode}")

    def freeze_transformer_backbone(self):
        for p in self.feature_encoder.parameters():
            p.requires_grad = False
        for p in self.transformer.parameters():
            p.requires_grad = False
        self.cls_token.requires_grad = False
        self.pos_embed.pos_embed.requires_grad = False

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True


# ============================================================
# Datasets
# ============================================================

class PairedPPGECGDataset(Dataset):
    """
    For GAN training:
    returns (ppg, ecg)
    shapes:
        ppg -> (1, T)
        ecg -> (1, T)
    """

    def __init__(self, ppg_segments: np.ndarray, ecg_segments: np.ndarray):
        assert ppg_segments.shape == ecg_segments.shape
        assert ppg_segments.ndim == 2
        self.ppg = ppg_segments.astype(np.float32)
        self.ecg = ecg_segments.astype(np.float32)

    def __len__(self):
        return len(self.ppg)

    def __getitem__(self, idx):
        ppg = torch.tensor(self.ppg[idx], dtype=torch.float32).unsqueeze(0)
        ecg = torch.tensor(self.ecg[idx], dtype=torch.float32).unsqueeze(0)
        return ppg, ecg


class SSLTransformationDataset(Dataset):
    """
    For discriminator self-supervised pretraining.
    Expects transformed ECG segments and pseudo-labels.
    """

    def __init__(self, ecg_segments: np.ndarray, labels: np.ndarray):
        assert len(ecg_segments) == len(labels)
        self.x = ecg_segments.astype(np.float32)
        self.y = labels.astype(np.int64)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        x = torch.tensor(self.x[idx], dtype=torch.float32).unsqueeze(0)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y


# ============================================================
# Losses
# ============================================================

def generator_wgan_loss(fake_scores: torch.Tensor):
    # LG = - E[D(G(p))]
    return -fake_scores.mean()


def discriminator_wgan_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor):
    # LD = -E[D(real)] + E[D(fake)]
    return -real_scores.mean() + fake_scores.mean()


def compute_gradient_penalty(
    discriminator: ECGTransformerDiscriminator,
    real_ecg: torch.Tensor,
    fake_ecg: torch.Tensor,
    lambda_gp: float,
    mode: str = "critic",
):
    """
    WGAN-GP gradient penalty:
        lambda * E[(||grad D(x_hat)||_2 - 1)^2]
    """
    B = real_ecg.size(0)
    device = real_ecg.device

    eps = torch.rand(B, 1, 1, device=device)
    x_hat = eps * real_ecg + (1.0 - eps) * fake_ecg
    x_hat.requires_grad_(True)

    # Flash attention lacks the second derivatives needed by gradient penalty.
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        d_hat = discriminator(x_hat, mode=mode)

    grads = torch.autograd.grad(
        outputs=d_hat,
        inputs=x_hat,
        grad_outputs=torch.ones_like(d_hat),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    grads = grads.view(B, -1)
    grad_norm = grads.norm(2, dim=1)
    gp = lambda_gp * ((grad_norm - 1.0) ** 2).mean()
    return gp


# ============================================================
# Early stopping
# ============================================================

class EarlyStopping:
    def __init__(self, patience: int = 10, mode: str = "min"):
        self.patience = patience
        self.mode = mode
        self.best_value = None
        self.best_state = None
        self.counter = 0

    def step(self, value: float, model: nn.Module):
        improved = False
        if self.best_value is None:
            improved = True
        elif self.mode == "min" and value < self.best_value:
            improved = True
        elif self.mode == "max" and value > self.best_value:
            improved = True

        if improved:
            self.best_value = value
            self.best_state = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience


# ============================================================
# Training: self-supervised pretraining
# ============================================================

def train_ssl_pretraining(
    discriminator: ECGTransformerDiscriminator,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: ModelConfig,
    wandb_run=None,
):
    device = cfg.device
    discriminator.to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, discriminator.parameters()),
        lr=cfg.lr_discriminator,
        betas=cfg.betas,
    )
    criterion = nn.CrossEntropyLoss()
    stopper = EarlyStopping(patience=cfg.early_stopping_patience, mode="min")

    for epoch in range(cfg.epochs_pretrain):
        discriminator.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = discriminator(x, mode="ssl")
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)
            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == y).sum().item()
            train_total += y.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        discriminator.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                logits = discriminator(x, mode="ssl")
                loss = criterion(logits, y)

                val_loss += loss.item() * x.size(0)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == y).sum().item()
                val_total += y.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        print(
            f"[SSL] Epoch {epoch+1:03d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        if wandb_run is not None:
            wandb_run.log({
                "ssl_epoch": epoch + 1,
                "ssl/train/loss": train_loss,
                "ssl/train/accuracy": train_acc,
                "ssl/validation/loss": val_loss,
                "ssl/validation/accuracy": val_acc,
                "ssl/lr/discriminator": optimizer.param_groups[0]["lr"],
            })

        should_stop = stopper.step(val_loss, discriminator)
        if should_stop:
            print("Early stopping in SSL pretraining.")
            break

    if stopper.best_state is not None:
        discriminator.load_state_dict(stopper.best_state)

    return discriminator


# ============================================================
# Training: WGAN-GP
# ============================================================

def train_wgan_gp(
    generator: PPGtoECGGenerator,
    discriminator: ECGTransformerDiscriminator,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    cfg: ModelConfig,
    wandb_run=None,
):
    device = cfg.device
    generator.to(device)
    discriminator.to(device)

    opt_g = torch.optim.Adam(generator.parameters(), lr=cfg.lr_generator, betas=cfg.betas)
    opt_d = torch.optim.Adam(
        filter(lambda p: p.requires_grad, discriminator.parameters()),
        lr=cfg.lr_discriminator,
        betas=cfg.betas,
    )

    stopper = EarlyStopping(patience=cfg.early_stopping_patience, mode="min")
    best_discriminator_state = None
    best_epoch = None

    history = {
        "d_loss": [],
        "g_loss": [],
        "val_l1": [],
        "val_rmse": [],
        "val_pearson": [],
        "gradient_penalty": [],
        "wasserstein_estimate": [],
    }

    for epoch in range(cfg.epochs_gan):
        print(f"== Epoch {epoch + 1}/{cfg.epochs_gan}")
        generator.train()
        discriminator.train()

        running_d = 0.0
        running_d_base = 0.0
        running_gp = 0.0
        running_real_score = 0.0
        running_fake_score = 0.0
        critic_steps = 0
        running_g = 0.0
        running_g_wgan = 0.0
        running_g_l1 = 0.0
        total_batches = 0

        for i, (ppg, real_ecg) in enumerate(train_loader):
            ppg = ppg.to(device)
            real_ecg = real_ecg.to(device)

            # --------------------------------------------------
            # Train critic n_critic times
            # --------------------------------------------------
            for _ in range(cfg.n_critic):
                fake_ecg = generator(ppg).detach()

                real_scores = discriminator(real_ecg, mode="critic")
                fake_scores = discriminator(fake_ecg, mode="critic")

                d_loss_base = discriminator_wgan_loss(real_scores, fake_scores)
                gp = compute_gradient_penalty(
                    discriminator=discriminator,
                    real_ecg=real_ecg,
                    fake_ecg=fake_ecg,
                    lambda_gp=cfg.lambda_gp,
                    mode="critic",
                )
                d_loss = d_loss_base + gp

                opt_d.zero_grad()
                d_loss.backward()
                opt_d.step()

                # Include ALL n_critic steps in the epoch averages.
                running_d += d_loss.item()
                running_d_base += d_loss_base.item()
                running_gp += gp.item()
                running_real_score += real_scores.mean().item()
                running_fake_score += fake_scores.mean().item()
                critic_steps += 1

            # --------------------------------------------------
            # Train generator
            # --------------------------------------------------
            fake_ecg = generator(ppg)
            fake_scores = discriminator(fake_ecg, mode="critic")
            g_wgan = generator_wgan_loss(fake_scores)
            g_l1 = F.l1_loss(fake_ecg, real_ecg)
            g_loss = g_wgan + cfg.lambda_l1 * g_l1

            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            running_g += g_loss.item()
            running_g_wgan += g_wgan.item()
            running_g_l1 += g_l1.item()
            total_batches += 1

        epoch_d = running_d / max(1, critic_steps)
        epoch_g = running_g / max(1, total_batches)
        epoch_gp = running_gp / max(1, critic_steps)
        epoch_real_score = running_real_score / max(1, critic_steps)
        epoch_fake_score = running_fake_score / max(1, critic_steps)
        epoch_wdist = epoch_real_score - epoch_fake_score

        history["d_loss"].append(epoch_d)
        history["g_loss"].append(epoch_g)
        history["gradient_penalty"].append(epoch_gp)
        history["wasserstein_estimate"].append(epoch_wdist)

        step = epoch + 1
        wandb_metrics = {
            "gan_epoch": step,
            "gan/loss/discriminator": epoch_d,
            "gan/loss/discriminator_wasserstein": running_d_base / max(1, critic_steps),
            "gan/loss/generator": epoch_g,
            "gan/loss/generator_wasserstein": running_g_wgan / max(1, total_batches),
            "gan/loss/generator_l1_unweighted": running_g_l1 / max(1, total_batches),
            "gan/critic/gradient_penalty": epoch_gp,
            "gan/critic/real_score": epoch_real_score,
            "gan/critic/fake_score": epoch_fake_score,
            "gan/critic/wasserstein_estimate": epoch_wdist,
            "gan/lr/generator": opt_g.param_groups[0]["lr"],
            "gan/lr/discriminator": opt_d.param_groups[0]["lr"],
        }

        msg = f"[GAN] Epoch {step:03d} | D Loss: {epoch_d:.4f} | G Loss: {epoch_g:.4f}"

        # Validation is for monitoring/early stopping, not for backpropagation.
        if val_loader is not None:
            val = evaluate_generator(generator, val_loader, device)
            history["val_l1"].append(val["l1"])
            history["val_rmse"].append(val["rmse"])
            history["val_pearson"].append(val["pearson"])
            msg += (f" | Val L1: {val['l1']:.4f}"
                    f" | Val RMSE: {val['rmse']:.4f}"
                    f" | Val Pearson: {val['pearson']:.4f}")
            wandb_metrics.update({
                "gan/validation/l1": val["l1"],
                "gan/validation/rmse_normalized": val["rmse"],
                "gan/validation/pearson": val["pearson"],
            })
            previous_best = stopper.best_value
            should_stop = stopper.step(val["l1"], generator)
            if stopper.best_value != previous_best:
                # Save the critic from the SAME epoch as the best generator.
                best_discriminator_state = copy.deepcopy(discriminator.state_dict())
                best_epoch = step
        else:
            should_stop = False

        if wandb_run is not None:
            wandb_run.log(wandb_metrics)
        print(msg)
        if should_stop:
            print("Early stopping in GAN training.")
            break

    if stopper.best_state is not None:
        generator.load_state_dict(stopper.best_state)
        if best_discriminator_state is not None:
            discriminator.load_state_dict(best_discriminator_state)

    history["best_epoch"] = best_epoch if best_epoch is not None else len(history["g_loss"])
    history["best_val_l1"] = stopper.best_value

    return generator, discriminator, history


# ============================================================
# Transfer learning utility
# ============================================================

def transfer_pretrained_discriminator_backbone(
    pretrained_discriminator: ECGTransformerDiscriminator,
    gan_discriminator: ECGTransformerDiscriminator,
    freeze_backbone: bool = True,
):
    gan_discriminator.feature_encoder.load_state_dict(pretrained_discriminator.feature_encoder.state_dict())
    gan_discriminator.transformer.load_state_dict(pretrained_discriminator.transformer.state_dict())
    gan_discriminator.cls_token.data.copy_(pretrained_discriminator.cls_token.data)
    gan_discriminator.pos_embed.pos_embed.data.copy_(pretrained_discriminator.pos_embed.pos_embed.data)

    if freeze_backbone:
        gan_discriminator.freeze_transformer_backbone()

    return gan_discriminator


# ============================================================
# Subject-level split: fixed validation/test sizes, data_fraction for train
# ============================================================

def _subject_sort_key(subject):
    text = str(subject)
    return (not text.isdigit(), int(text) if text.isdigit() else 0, text)


def _sorted_subjects(subjects) -> list:
    """Unique subjects (compared as strings), numeric IDs first in numeric order."""
    unique = {}
    for s in subjects:
        unique.setdefault(str(s), s)
    return sorted(unique.values(), key=_subject_sort_key)


def _as_subject_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    return [value]


def plan_subject_split(available_subjects, *, num_val_subjects: int, num_test_subjects: int,
                       data_fraction: float = 1.0, seed: int = 42,
                       held_out_subject=None) -> Dict[str, list]:
    """Assign SUBJECTS (never single windows) to train/validation/test.

    1. Test: subjects from held_out_subject (if given), filled up to
       num_test_subjects by a seeded random draw from all subjects.
    2. Validation: the next num_val_subjects subjects of the same draw.
    3. Train: ceil(data_fraction * remaining) of the REMAINING subjects.

    Validation/test do not depend on data_fraction, so changing data_fraction
    changes only the training set. Training subsets are nested: the subjects
    used with data_fraction=0.1 are also used with data_fraction=0.2.
    """
    if not 0 < data_fraction <= 1:
        raise ValueError("data_fraction must be in (0, 1]")
    unique = _sorted_subjects(available_subjects)
    n_fixed = num_val_subjects + num_test_subjects
    if len(unique) <= n_fixed:
        raise ValueError(
            f"Found {len(unique)} subjects, but num_test_subjects + num_val_subjects = "
            f"{n_fixed}; at least one subject must remain for training")

    by_name = {str(s): s for s in unique}
    forced = []
    for subject in _as_subject_list(held_out_subject):
        if str(subject) not in by_name:
            raise ValueError(f"held_out_subject={subject} not found in available subjects")
        if by_name[str(subject)] not in forced:
            forced.append(by_name[str(subject)])
    if len(forced) > num_test_subjects:
        raise ValueError(f"held_out_subject lists {len(forced)} subjects, "
                         f"but num_test_subjects={num_test_subjects}")

    forced_names = {str(s) for s in forced}
    rest = [s for s in unique if str(s) not in forced_names]
    order = [rest[int(i)] for i in np.random.default_rng(seed).permutation(len(rest))]

    n_fill = num_test_subjects - len(forced)
    test = forced + order[:n_fill]
    val = order[n_fill:n_fill + num_val_subjects]
    pool = order[n_fill + num_val_subjects:]
    # Small epsilon: 0.1 * 30 = 3.0000000000000004 must give 3, not 4.
    n_train = min(len(pool), max(1, math.ceil(len(pool) * data_fraction - 1e-9)))
    train = pool[:n_train]

    return {
        "train": _sorted_subjects(train),
        "validation": _sorted_subjects(val),
        "test": _sorted_subjects(test),
        "available_for_train": len(pool),
    }


def split_indices(subject_ids: np.ndarray, split: Dict[str, list]):
    """Window indices for each split; every window of a subject stays in one split."""
    ids = np.asarray(subject_ids).astype(str)
    present = set(ids.tolist())
    result = {}
    for name in ("train", "validation", "test"):
        names = [str(s) for s in split[name]]
        missing = [s for s in names if s not in present]
        if missing:
            print(f"WARNING: {name} subjects without usable windows: {missing}")
        idx = np.where(np.isin(ids, names))[0]
        if not len(idx):
            raise ValueError(f"The {name} split has no usable windows "
                             f"(subjects: {split[name]})")
        result[name] = idx
    return result["train"], result["validation"], result["test"]


def _alyx_participant_folders(data_dir: Optional[Path]):
    """Discover subject directories without opening PPG/ECG files.

    This is only a convenience for the 'who-is-alyx' directory layout.
    Other loaders may expose their own subject-selection interface.
    """
    project_root = Path(__file__).resolve().parent.parent
    candidates = (
        [Path(data_dir)] if data_dir is not None else [
            Path.cwd() / "data" / "who-is-alyx",
            Path.cwd() / "data" / "who-is-alyx-2.1",
            project_root / "data" / "who-is-alyx",
            project_root / "data" / "who-is-alyx-2.1",
        ]
    )
    for root in candidates:
        players_dir = root if root.name == "players" else root / "players"
        if players_dir.is_dir():
            folder_names = [d.name for d in players_dir.iterdir() if d.is_dir()]
            if folder_names:
                return [int(name) if name.isdecimal() else name for name in folder_names]
    return None


def _plain_subject(subject):
    """numpy scalar -> plain Python value (for JSON / loader arguments)."""
    return subject.item() if hasattr(subject, "item") else subject


def _usable_subjects_cache_path(loader_spec: str, data_dir: Optional[Path], *,
                                sampling_rate: int, window_seconds: float,
                                overlap_ratio: float) -> Path:
    """One cache file per loader + data directory + windowing settings."""
    key = json.dumps({
        "loader": loader_spec,
        "data_dir": str(Path(data_dir).resolve()) if data_dir is not None else None,
        "sampling_rate": sampling_rate,
        "window_seconds": float(window_seconds),
        "overlap": float(overlap_ratio),
    }, sort_keys=True)
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return Path("cache") / f"usable_subjects_{digest}.json"


def _read_usable_subjects(path: Path, folder_subjects: list):
    """Cached usable subjects, or None if missing/stale (folder list changed)."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if sorted(map(str, data.get("folders", []))) != sorted(map(str, folder_subjects)):
        print(f"Participant folders changed; ignoring stale cache {path}")
        return None
    return data.get("usable") or None


def _write_usable_subjects(path: Path, folder_subjects: list, usable: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps({
        "folders": [str(s) for s in _sorted_subjects(folder_subjects)],
        "usable": [_plain_subject(s) for s in usable],
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    os.replace(temp, path)
    print(f"Saved list of {len(usable)} usable participants to {path.resolve()}")


def load_training_data(loader_spec: str, data_dir: Optional[Path], *,
                       sampling_rate: int, window_seconds: float, overlap_ratio: float,
                       num_val_subjects: int, num_test_subjects: int,
                       data_fraction: float = 1.0, seed: int = 42,
                       held_out_subject=None):
    """Return paired PPG/ECG windows and the subject split.

    The split is always planned on subjects that HAVE usable windows, so
    validation/test can never be empty because of unusable recordings.
    Usable subjects are only known after loading, so:
      * first run (or after the cache is invalidated): load ALL participants,
        save the list of usable ones to cache/usable_subjects_<hash>.json;
      * next runs: read that list, plan the split and pass 'selected_subjects'
        to the loader so only the selected participants are read.
    Loaders without 'selected_subjects' always load everything.
    Delete the cache/ file to force a full re-scan.
    """
    if sampling_rate <= 0 or not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("Sampling rate and window length must be positive")
    if not 0 <= overlap_ratio < 1:
        raise ValueError("Overlap must satisfy 0 <= overlap < 1")
    if not 0 < data_fraction <= 1:
        raise ValueError("data_fraction must be in (0, 1]")

    module_name, separator, function_name = loader_spec.partition(":")
    if not separator or not module_name or not function_name:
        raise ValueError("Data loader must use module:function syntax")
    loader = getattr(import_module(module_name), function_name)

    loader_kwargs = dict(
        data_dir=data_dir, sampling_rate=sampling_rate,
        window_seconds=window_seconds, overlap_ratio=overlap_ratio
    )
    split_kwargs = dict(num_val_subjects=num_val_subjects, num_test_subjects=num_test_subjects,
                        data_fraction=data_fraction, seed=seed,
                        held_out_subject=held_out_subject)

    try:
        supports_subject_filter = "selected_subjects" in inspect.signature(loader).parameters
    except (TypeError, ValueError):
        supports_subject_filter = False
    folder_subjects = _alyx_participant_folders(data_dir) if supports_subject_filter else None
    cache_path = _usable_subjects_cache_path(
        loader_spec, data_dir, sampling_rate=sampling_rate,
        window_seconds=window_seconds, overlap_ratio=overlap_ratio)

    split = None
    if folder_subjects is not None:
        usable = _read_usable_subjects(cache_path, folder_subjects)
        if usable is not None:
            split = plan_subject_split(usable, **split_kwargs)
            selected = {str(s) for s in split["train"] + split["validation"] + split["test"]}
            # Pass IDs in the same form as the folder names (int or str).
            loader_kwargs["selected_subjects"] = _sorted_subjects(
                [s for s in folder_subjects if str(s) in selected])
            print(f"Using cached list of {len(usable)} usable participants ({cache_path}); "
                  f"loading only {len(selected)} selected")
        else:
            print("No usable-participant cache yet: loading ALL participants once "
                  "to find out which have usable PPG/ECG")
    elif data_fraction < 1.0:
        print("WARNING: data loader does not support 'selected_subjects' (or participant "
              "directories could not be found). Loading all participants first; "
              "applying the split to the returned arrays.")

    ppg, ecg, subject_ids = loader(**loader_kwargs)
    ppg, ecg = np.asarray(ppg, dtype=np.float32), np.asarray(ecg, dtype=np.float32)
    subject_ids = np.asarray(subject_ids)
    if ppg.ndim != 2 or ecg.shape != ppg.shape or not len(ppg) or ppg.shape[1] < 16:
        raise ValueError("Loader must return nonempty paired PPG/ECG arrays of shape (N, T), T >= 16")
    if subject_ids.ndim != 1 or len(subject_ids) != len(ppg):
        raise ValueError("Loader must return one subject ID per paired window")
    if not np.isfinite(ppg).all() or not np.isfinite(ecg).all():
        raise ValueError("Loader returned non-finite PPG/ECG samples")
    if max(np.max(np.abs(ppg)), np.max(np.abs(ecg))) > 1.00001:
        raise ValueError("Loader must normalize PPG/ECG to [-1, 1]")

    if split is None:
        # Everything was loaded: the returned subjects ARE the usable ones.
        usable = _sorted_subjects([_plain_subject(s) for s in subject_ids])
        if folder_subjects is not None:
            _write_usable_subjects(cache_path, folder_subjects, usable)
            print(f"{len(usable)}/{len(_sorted_subjects(folder_subjects))} participant "
                  f"folders contain usable PPG/ECG")
        split = plan_subject_split(usable, **split_kwargs)
    elif any(str(s) not in set(subject_ids.astype(str).tolist())
             for s in split["validation"] + split["test"]):
        print(f"WARNING: some cached participants returned no windows; "
              f"delete {cache_path} to re-scan the data")

    selected = [str(s) for s in split["train"] + split["validation"] + split["test"]]
    mask = np.isin(subject_ids.astype(str), selected)
    ppg, ecg, subject_ids = ppg[mask], ecg[mask], subject_ids[mask]

    print(f"Subjects: test={len(split['test'])}, validation={len(split['validation'])}, "
          f"train={len(split['train'])}/{split['available_for_train']} "
          f"(data_fraction={data_fraction})")
    print(f"Dataset after filtering: {len(subject_ids)} windows, "
          f"{len(np.unique(subject_ids))} participants")
    return ppg, ecg, subject_ids, split


class TransformationRecognitionDataset(Dataset):
    """Six actual ECG transformations, with contiguous labels 0..5.

    Generate on demand to avoid materializing six copies of the recordings.
    Each index has a fixed seed so validation transformations remain stable.
    """
    names = ("noise_addition", "scaling", "temporal_inversion", "permutation", "negation", "time_warping")

    def __init__(self, ecg_segments: np.ndarray, seed: int = 42):
        self.ecg = ecg_segments
        self.seed = seed

    def __len__(self):
        return len(self.ecg) * len(self.names)

    def __getitem__(self, idx):
        sample_idx, label = divmod(idx, len(self.names))
        state = np.random.get_state()
        try:
            np.random.seed((self.seed + idx) % (2 ** 32))
            transformed, _ = apply_transformation(self.ecg[sample_idx], self.names[label])
        finally:
            np.random.set_state(state)
        return torch.from_numpy(transformed.copy()).unsqueeze(0), torch.tensor(label, dtype=torch.long)

CONFIG = "lite.yaml"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the PPG-to-ECG GAN.")
    parser.add_argument("--config", default=CONFIG,
                        help="YAML path or file name inside configs/ (default: %(default)s)")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        type=parse_override, metavar="KEY=VALUE",
                        help="Override a config field, e.g. --set data_fraction=0.25 (repeatable)")
    parser.add_argument("--run-tag", default=None,
                        help="Suffix added to the results/ directory and W&B run name")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)
    overrides = dict(args.overrides)
    cfg = ModelConfig.read_file(args.config, overrides=overrides)
    print("Read config", args.config, "with seed", cfg.seed)
    if overrides:
        print("Overrides:", ", ".join(f"{k}={v!r}" for k, v in overrides.items()))
    set_seed(cfg.seed)
    try:
        print("Loading data")
        ppg_segments, ecg_segments, subject_ids, split = load_training_data(
            cfg.data_loader, cfg.data_dir, sampling_rate=cfg.sampling_rate,
            window_seconds=cfg.window_seconds, overlap_ratio=cfg.overlap,
            num_val_subjects=cfg.num_val_subjects, num_test_subjects=cfg.num_test_subjects,
            data_fraction=cfg.data_fraction, seed=cfg.seed,
            held_out_subject=cfg.held_out_subject)
        window_size = ppg_segments.shape[1]
        if window_size + 1 > cfg.disc_max_tokens:
            raise ValueError("Window exceeds discriminator positional embedding capacity")
        # Re-check on the real window length (a custom loader may differ).
        check_unet_window(window_size, cfg.num_unet_layers, cfg.max_tokens)
        final_train_idx, val_idx, test_idx = split_indices(subject_ids, split)
    except (FileNotFoundError, ValueError, KeyError, ImportError, AttributeError, TypeError) as exc:
        raise RuntimeError(f"Data loading or splitting failed: {exc}") from exc
    for name, indices in (("train", final_train_idx), ("validation", val_idx), ("test", test_idx)):
        print(f"{name}: {len(indices)} windows, subjects {np.unique(subject_ids[indices]).tolist()}")
    if cfg.check_data:
        return

    train_dataset = PairedPPGECGDataset(ppg_segments[final_train_idx], ecg_segments[final_train_idx])
    val_dataset = PairedPPGECGDataset(ppg_segments[val_idx], ecg_segments[val_idx])
    test_dataset = PairedPPGECGDataset(ppg_segments[test_idx], ecg_segments[test_idx])

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False)

    run_dir = create_run_directory(cfg, args.config, args.run_tag)
    wandb_run = None
    run_failed = True
    try:
        wandb_run = create_wandb_run(cfg, run_dir)
        if wandb_run is not None:
            wandb_run.log({
                "data/train_windows": len(train_dataset),
                "data/validation_windows": len(val_dataset),
                "data/test_windows": len(test_dataset),
                "data/train_subjects": len(np.unique(subject_ids[final_train_idx])),
                "data/validation_subjects": len(np.unique(subject_ids[val_idx])),
                "data/test_subjects": len(np.unique(subject_ids[test_idx])),
            })

        # --------------------------------------------------------
        # Self-supervised pretraining on training players only
        # --------------------------------------------------------
        ssl_train = TransformationRecognitionDataset(ecg_segments[final_train_idx], seed=cfg.seed)
        ssl_val = TransformationRecognitionDataset(ecg_segments[val_idx], seed=cfg.seed + 1)

        ssl_train_loader = DataLoader(ssl_train, batch_size=cfg.batch_size, shuffle=True)
        ssl_val_loader = DataLoader(ssl_val, batch_size=cfg.batch_size, shuffle=False)

        pretrained_discriminator = ECGTransformerDiscriminator(cfg)
        if cfg.epochs_pretrain:
            print("= Self-supervised pretraining on training players only")
            pretrained_discriminator = train_ssl_pretraining(
                discriminator=pretrained_discriminator,
                train_loader=ssl_train_loader,
                val_loader=ssl_val_loader,
                cfg=cfg,
                wandb_run=wandb_run,
            )
        else:
            if wandb_run is not None:
                wandb_run.summary["ssl/skipped"] = True

        # --------------------------------------------------------
        # Build GAN model
        # --------------------------------------------------------
        print("= Build GAN model")
        generator = PPGtoECGGenerator(cfg)
        discriminator = ECGTransformerDiscriminator(cfg)

        if cfg.epochs_pretrain:
            discriminator = transfer_pretrained_discriminator_backbone(
                pretrained_discriminator=pretrained_discriminator,
                gan_discriminator=discriminator,
                freeze_backbone=True,
            )

        generator, discriminator, history = train_wgan_gp(
            generator=generator,
            discriminator=discriminator,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            wandb_run=wandb_run,
        )

        # Save the best validation checkpoint once, AFTER training finishes.
        checkpoint_path = save_best_checkpoint(
            run_dir, cfg, generator, discriminator, history
        )
        if wandb_run is not None:
            wandb_run.summary["checkpoint/filename"] = checkpoint_path.name
            wandb_run.summary["checkpoint/best_epoch"] = history["best_epoch"]
            if history["best_val_l1"] is not None:
                wandb_run.summary["checkpoint/best_val_l1"] = history["best_val_l1"]

        # --------------------------------------------------------
        # Final held-out test: only after training, without updates
        # --------------------------------------------------------
        test_metrics = evaluate_generator(generator, test_loader, cfg.device)
        print("[TEST] " + " | ".join(f"{key}: {value:.4f}" for key, value in test_metrics.items()))
        if wandb_run is not None:
            wandb_run.log({
                "test/l1": test_metrics["l1"],
                "test/rmse_normalized": test_metrics["rmse"],
                "test/pearson": test_metrics["pearson"],
            })
            wandb_run.summary["gan/epochs_completed"] = len(history["g_loss"])
            if history["val_l1"]:
                wandb_run.summary["gan/best_validation_l1"] = min(history["val_l1"])

        # Quick test forward pass (preserved from the original script).
        generator.eval()
        with torch.no_grad():
            sample_ppg, sample_ecg = next(iter(test_loader))
            sample_ppg = sample_ppg.to(cfg.device)
            fake_ecg = generator(sample_ppg)
            print("Sample PPG shape:", sample_ppg.shape)
            print("Generated ECG shape:", fake_ecg.shape)

        print("Training complete.")
        print(f"This run: {run_dir}")
        run_failed = False
    finally:
        if wandb_run is not None:
            wandb_run.finish(exit_code=1 if run_failed else 0)


if __name__ == "__main__":
    main()
