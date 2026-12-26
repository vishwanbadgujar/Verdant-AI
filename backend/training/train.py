"""Two-stage EfficientNet-B0 transfer-learning training script for VERDANT AI.

Uses strictly the ``train`` and ``val`` splits of
``backend/data/processed/mvp_15_model_ready_manifest.csv``. The held-out
``test`` split is never loaded or accessed here.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .config import (
    DEFAULT_AUDIT_REPORT_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_OUTPUT_DIR,
    TrainingConfig,
    VALID_AMP_DTYPES,
    VALID_CLASS_WEIGHT_MODES,
)
from .dataset import create_dataloaders
from .metrics import compute_classification_metrics
from .model import (
    build_efficientnet_b0,
    count_parameters,
    freeze_backbone,
    set_train_mode_for_frozen_bn,
    unfreeze_backbone,
)
from .utils import (
    capture_rng_state,
    compute_class_weights,
    format_vram_mb,
    load_checkpoint,
    resolve_device,
    restore_rng_state,
    save_checkpoint,
    save_json,
    seed_everything,
    write_history_csv,
)


def _get_amp_settings(config: TrainingConfig, device: torch.device) -> tuple[bool, torch.dtype | None, bool]:
    """Return ``(amp_enabled, autocast_dtype, use_grad_scaler)``."""
    if not config.use_amp or device.type != "cuda":
        return False, None, False
    dtype = torch.float16 if config.amp_dtype == "float16" else torch.bfloat16
    use_scaler = dtype == torch.float16
    return True, dtype, use_scaler


def _build_optimizer(model: nn.Module, config: TrainingConfig, stage: int) -> AdamW:
    """Create AdamW optimizer for Stage 1 (head warmup) or Stage 2 (fine-tuning)."""
    if stage == 1:
        head_params = [p for p in model.classifier.parameters() if p.requires_grad]
        return AdamW(
            [{"params": head_params, "lr": config.head_lr, "name": "head"}],
            weight_decay=config.weight_decay,
        )

    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    head_params = [p for p in model.classifier.parameters() if p.requires_grad]
    param_groups: list[dict[str, Any]] = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": config.backbone_lr, "name": "backbone"})
    if head_params:
        param_groups.append({"params": head_params, "lr": config.head_finetune_lr, "name": "head"})
    return AdamW(param_groups, weight_decay=config.weight_decay)


def _extract_learning_rates(optimizer: AdamW, stage: int) -> tuple[float, float]:
    """Return ``(backbone_lr, head_lr)`` from optimizer param groups."""
    backbone_lr = 0.0
    head_lr = 0.0
    for group in optimizer.param_groups:
        name = group.get("name")
        lr = float(group["lr"])
        if name == "backbone":
            backbone_lr = lr
        elif name == "head":
            head_lr = lr
        elif stage == 1:
            head_lr = lr
        elif backbone_lr == 0.0:
            backbone_lr = lr
        else:
            head_lr = lr
    return backbone_lr, head_lr


def _validate_resume_compatibility(
    checkpoint: dict[str, Any],
    config: TrainingConfig,
    class_to_index: dict[str, int],
) -> None:
    """Validate that key training settings match before resuming from a checkpoint."""
    required_keys = {"model_state_dict", "optimizer_state_dict", "epoch", "stage"}
    missing = sorted(required_keys - set(checkpoint.keys()))
    if missing:
        raise ValueError(f"Resume checkpoint is missing required key(s): {missing}.")

    ckpt_stage = checkpoint["stage"]
    if ckpt_stage not in (1, 2):
        raise ValueError(f"Resume checkpoint has invalid stage {ckpt_stage!r}; expected 1 or 2.")

    ckpt_classes = checkpoint.get("class_to_index")
    if ckpt_classes is not None and ckpt_classes != class_to_index:
        raise ValueError(
            "Resume checkpoint class_to_index does not match the current audit_report.json mapping."
        )

    ckpt_cfg = checkpoint.get("config")
    if isinstance(ckpt_cfg, dict):
        current_cfg = config.to_dict()
        checks = (
            "arch",
            "num_classes",
            "image_size",
            "pad_color",
            "mean",
            "std",
            "warmup_epochs",
            "unfreeze_last_n_blocks",
            "class_weight_mode",
            "label_smoothing",
            "dropout",
        )
        mismatches = [
            f"{key}: checkpoint={ckpt_cfg.get(key)!r} != current={current_cfg.get(key)!r}"
            for key in checks
            if key in ckpt_cfg and ckpt_cfg.get(key) != current_cfg.get(key)
        ]
        if mismatches:
            raise ValueError(
                "Incompatible configuration when resuming checkpoint:\n  - " + "\n  - ".join(mismatches)
            )


def _handle_cuda_oom(exc: BaseException, phase: str, config: TrainingConfig, device: torch.device) -> None:
    """Release cached CUDA memory and raise an actionable RuntimeError on OOM."""
    peak_mb = format_vram_mb(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    raise RuntimeError(
        f"CUDA out of memory during {phase} (batch_size={config.batch_size}, "
        f"grad_accum_steps={config.grad_accum_steps}, use_amp={config.use_amp}, "
        f"peak_vram_mb={peak_mb}). Try lowering --batch-size (e.g. 8), increasing "
        "--grad-accum-steps (e.g. 2), or enabling --amp-dtype float16."
    ) from None


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    config: TrainingConfig,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
) -> tuple[float, float]:
    """Run one training epoch and return ``(mean_loss, accuracy)``."""
    set_train_mode_for_frozen_bn(model)  # type: ignore[arg-type]
    optimizer.zero_grad(set_to_none=True)

    running_loss = 0.0
    correct = 0
    total = 0
    num_batches = len(loader)
    accum_steps = config.grad_accum_steps

    for batch_idx, (images, targets) in enumerate(loader):
        try:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            autocast_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_enabled and amp_dtype is not None
                else nullcontext()
            )
            group_start = (batch_idx // accum_steps) * accum_steps
            group_size = min(accum_steps, num_batches - group_start)

            with autocast_ctx:
                logits = model(images)
                raw_loss = criterion(logits, targets)
                scaled_loss = raw_loss / group_size

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            is_step = ((batch_idx + 1) % accum_steps == 0) or ((batch_idx + 1) == num_batches)
            if is_step:
                if config.grad_clip_norm > 0:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(
                        (p for p in model.parameters() if p.requires_grad),
                        max_norm=config.grad_clip_norm,
                    )
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            batch_size = targets.size(0)
            running_loss += float(raw_loss.detach().item()) * batch_size
            preds = logits.detach().argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += batch_size

        except torch.cuda.OutOfMemoryError as exc:
            _handle_cuda_oom(exc, phase="training", config=config, device=device)

    mean_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return mean_loss, accuracy


@torch.inference_mode()
def evaluate_validation(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    config: TrainingConfig,
    class_names: Sequence[str],
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    ce_criterion: nn.Module | None = None,
) -> tuple[float, float, dict[str, Any]]:
    """Evaluate model strictly on the validation split.

    Computes both the training objective loss (weighted / label-smoothed when
    configured) and an unweighted cross-entropy loss (``val_ce_loss``) for
    clean comparison across weighting strategies.
    """
    model.eval()
    unweighted_ce = ce_criterion if ce_criterion is not None else nn.CrossEntropyLoss()
    running_loss = 0.0
    running_ce_loss = 0.0
    total = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    for images, targets in loader:
        try:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            autocast_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_enabled and amp_dtype is not None
                else nullcontext()
            )
            with autocast_ctx:
                logits = model(images)
                loss = criterion(logits, targets)
                ce_loss = unweighted_ce(logits, targets)

            batch_size = targets.size(0)
            running_loss += float(loss.detach().item()) * batch_size
            running_ce_loss += float(ce_loss.detach().item()) * batch_size
            preds = logits.argmax(dim=1)
            total += batch_size
            all_targets.append(targets.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

        except torch.cuda.OutOfMemoryError as exc:
            _handle_cuda_oom(exc, phase="validation", config=config, device=device)

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=config.num_classes,
        class_names=class_names,
    )
    denom = max(total, 1)
    return running_loss / denom, running_ce_loss / denom, metrics


def _build_best_checkpoint_payload(
    model: nn.Module,
    config: TrainingConfig,
    class_to_index: dict[str, int],
    epoch: int,
    val_loss: float,
    val_ce_loss: float,
    val_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Assemble self-contained best checkpoint payload for future FastAPI inference."""
    return {
        "model_state_dict": model.state_dict(),
        "arch": config.arch,
        "num_classes": config.num_classes,
        "class_to_index": class_to_index,
        "image_size": list(config.image_size),
        "pad_color": list(config.pad_color),
        "normalization": {"mean": list(config.mean), "std": list(config.std)},
        "best_epoch": epoch,
        "best_val_loss": round(val_loss, 6),
        "best_val_ce_loss": round(val_ce_loss, 6),
        "best_val_metrics": val_metrics,
        "config": config.to_dict(),
    }


def run_training(config: TrainingConfig) -> dict[str, Any]:
    """Execute the full two-stage EfficientNet-B0 training run."""
    config.validate()
    seed_everything(config.seed, deterministic=config.deterministic)
    device = resolve_device(config.device)
    amp_enabled, amp_dtype, use_scaler = _get_amp_settings(config, device)

    train_loader, val_loader, class_to_index, train_counts = create_dataloaders(config, device)
    index_to_class = [label for label, _ in sorted(class_to_index.items(), key=lambda kv: kv[1])]

    class_weights = compute_class_weights(
        class_counts=train_counts,
        mode=config.class_weight_mode,
        effective_num_beta=config.effective_num_beta,
    )
    weight_tensor = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=config.label_smoothing)
    unweighted_ce_criterion = nn.CrossEntropyLoss()

    model = build_efficientnet_b0(
        num_classes=config.num_classes,
        pretrained=config.pretrained,
        dropout=config.dropout,
    ).to(device)

    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    start_epoch = 1
    current_stage = 1 if config.warmup_epochs > 0 else 2
    best_val_macro_f1 = -1.0
    best_val_loss: float | None = None
    best_val_ce_loss: float | None = None
    best_epoch = 0
    best_val_metrics: dict[str, Any] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    if current_stage == 1:
        freeze_backbone(model)
    else:
        unfreeze_backbone(model, unfreeze_last_n_blocks=config.unfreeze_last_n_blocks)

    optimizer = _build_optimizer(model, config, stage=current_stage)
    stage2_epochs = max(1, config.epochs - config.warmup_epochs)
    scheduler: CosineAnnealingLR | None = (
        CosineAnnealingLR(optimizer, T_max=stage2_epochs, eta_min=config.min_lr)
        if current_stage == 2
        else None
    )

    if config.resume_path is not None:
        ckpt = load_checkpoint(config.resume_path, map_location=device)
        _validate_resume_compatibility(ckpt, config=config, class_to_index=class_to_index)

        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        current_stage = int(ckpt["stage"])

        if current_stage == 1:
            freeze_backbone(model)
        else:
            unfreeze_backbone(model, unfreeze_last_n_blocks=config.unfreeze_last_n_blocks)

        # Skip loading Stage 1 optimizer state when immediately transitioning to Stage 2.
        transitioning_to_stage2 = current_stage == 1 and start_epoch > config.warmup_epochs
        if not transitioning_to_stage2:
            optimizer = _build_optimizer(model, config, stage=current_stage)
            saved_opt = ckpt["optimizer_state_dict"]
            if len(saved_opt.get("param_groups", [])) != len(optimizer.param_groups):
                raise ValueError(
                    "Resume checkpoint optimizer param_groups count does not match current model."
                )
            optimizer.load_state_dict(saved_opt)
            if current_stage == 2:
                scheduler = CosineAnnealingLR(optimizer, T_max=stage2_epochs, eta_min=config.min_lr)
                if ckpt.get("scheduler_state_dict") is not None:
                    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            else:
                scheduler = None

        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])

        best_val_macro_f1 = float(ckpt.get("best_val_macro_f1", -1.0))
        best_val_loss = ckpt.get("best_val_loss")
        best_val_ce_loss = ckpt.get("best_val_ce_loss")
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_val_metrics = ckpt.get("best_val_metrics")
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        history = list(ckpt.get("history", []))

        saved_rng = ckpt.get("rng_state")
        if isinstance(saved_rng, dict):
            restore_rng_state(saved_rng, dataloader_generator=train_loader.generator)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(config.to_dict(), config.output_dir / "training_config.json")
    save_json(class_to_index, config.output_dir / "class_to_index.json")

    param_stats = count_parameters(model)
    print(
        f"Device: {device} | AMP: {amp_enabled} ({config.amp_dtype if amp_enabled else 'off'}) | "
        f"Params: {param_stats['trainable']:,}/{param_stats['total']:,} trainable"
    )
    print(
        f"Train samples: {len(train_loader.dataset)} | Val samples: {len(val_loader.dataset)} | "  # type: ignore[arg-type]
        f"Batch size: {config.batch_size} (accum={config.grad_accum_steps}) | "
        f"Class weight mode: {config.class_weight_mode}"
    )

    if start_epoch > config.epochs:
        print(
            f"Resume checkpoint already reached epoch {start_epoch - 1}/{config.epochs}; "
            "no additional epochs to run."
        )

    for epoch in range(start_epoch, config.epochs + 1):
        # Transition from Stage 1 (frozen backbone) to Stage 2 (fine-tuning).
        if current_stage == 1 and epoch > config.warmup_epochs:
            current_stage = 2
            epochs_without_improvement = 0
            unfreeze_backbone(model, unfreeze_last_n_blocks=config.unfreeze_last_n_blocks)
            optimizer = _build_optimizer(model, config, stage=2)
            scheduler = CosineAnnealingLR(optimizer, T_max=stage2_epochs, eta_min=config.min_lr)
            stats = count_parameters(model)
            print(
                f"--- Entering Stage 2 fine-tuning at epoch {epoch} "
                f"({stats['trainable']:,}/{stats['total']:,} trainable params) ---"
            )

        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        # Capture the exact learning rates used to train this epoch before stepping scheduler.
        backbone_lr, head_lr = _extract_learning_rates(optimizer, stage=current_stage)

        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            config=config,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        val_loss, val_ce_loss, val_metrics = evaluate_validation(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            config=config,
            class_names=index_to_class,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            ce_criterion=unweighted_ce_criterion,
        )
        elapsed_s = round(time.perf_counter() - t0, 2)
        peak_vram_mb = format_vram_mb(device)

        if scheduler is not None:
            scheduler.step()

        val_macro_f1 = float(val_metrics["macro_f1"])
        val_weighted_f1 = float(val_metrics["weighted_f1"])
        val_acc = float(val_metrics["accuracy"])

        row = {
            "epoch": epoch,
            "stage": current_stage,
            "backbone_lr": round(backbone_lr, 8),
            "head_lr": round(head_lr, 8),
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_ce_loss": round(val_ce_loss, 6),
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
            "val_weighted_f1": val_weighted_f1,
            "peak_vram_mb": peak_vram_mb,
            "epoch_time_s": elapsed_s,
        }
        history.append(row)
        write_history_csv(history, config.output_dir / "history.csv")

        improved = val_macro_f1 > (best_val_macro_f1 + config.early_stopping_min_delta)
        if improved:
            best_val_macro_f1 = val_macro_f1
            best_val_loss = round(val_loss, 6)
            best_val_ce_loss = round(val_ce_loss, 6)
            best_epoch = epoch
            best_val_metrics = val_metrics
            epochs_without_improvement = 0
            best_payload = _build_best_checkpoint_payload(
                model=model,
                config=config,
                class_to_index=class_to_index,
                epoch=epoch,
                val_loss=val_loss,
                val_ce_loss=val_ce_loss,
                val_metrics=val_metrics,
            )
            save_checkpoint(best_payload, config.output_dir / "best_model.pt")
            save_json(val_metrics, config.output_dir / "val_metrics.json")
        elif current_stage == 2:
            # Apply early stopping only during Stage 2 so warmup cannot terminate fine-tuning.
            epochs_without_improvement += 1

        last_payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch,
            "stage": current_stage,
            "best_val_macro_f1": best_val_macro_f1,
            "best_val_loss": best_val_loss,
            "best_val_ce_loss": best_val_ce_loss,
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
            "rng_state": capture_rng_state(dataloader_generator=train_loader.generator),
            "class_to_index": class_to_index,
            "config": config.to_dict(),
        }
        save_checkpoint(last_payload, config.output_dir / "last_model.pt")

        marker = " *best*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{config.epochs} [S{current_stage}] | "
            f"tr_loss={train_loss:.4f} tr_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_ce={val_ce_loss:.4f} val_acc={val_acc:.4f} "
            f"val_macro_f1={val_macro_f1:.4f} | "
            f"bb_lr={backbone_lr:.2e} hd_lr={head_lr:.2e} "
            f"vram={peak_vram_mb:.0f}MB ({elapsed_s:.1f}s){marker}"
        )

        if current_stage == 2 and epochs_without_improvement >= config.early_stopping_patience:
            print(
                f"Early stopping triggered after {epoch} epochs "
                f"(no val_macro_f1 improvement for {config.early_stopping_patience} Stage 2 epochs)."
            )
            break

    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "best_val_loss": best_val_loss,
        "best_val_ce_loss": best_val_ce_loss,
        "best_val_metrics": best_val_metrics,
        "output_dir": config.output_dir.as_posix(),
        "history_len": len(history),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for EfficientNet-B0 training."""
    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B0 on PlantVillage MVP-15 (train/val splits only)."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--audit-report", type=Path, default=DEFAULT_AUDIT_REPORT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--unfreeze-last-n-blocks", type=int, default=None)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-finetune-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument(
        "--class-weight-mode",
        choices=sorted(VALID_CLASS_WEIGHT_MODES),
        default="sqrt_inv",
    )
    parser.add_argument("--effective-num-beta", type=float, default=0.9999)
    parser.add_argument("--no-pretrained", action="store_true", help="Initialize with weights=None.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision.")
    parser.add_argument("--amp-dtype", choices=sorted(VALID_AMP_DTYPES), default="float16")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--non-deterministic", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    config = TrainingConfig(
        manifest_path=args.manifest,
        audit_report_path=args.audit_report,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        num_workers=args.num_workers,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        unfreeze_last_n_blocks=args.unfreeze_last_n_blocks,
        head_lr=args.head_lr,
        backbone_lr=args.backbone_lr,
        head_finetune_lr=args.head_finetune_lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        class_weight_mode=args.class_weight_mode,
        effective_num_beta=args.effective_num_beta,
        pretrained=not args.no_pretrained,
        use_amp=not args.no_amp,
        amp_dtype=args.amp_dtype,
        enable_augmentation=not args.no_augmentation,
        early_stopping_patience=args.early_stopping_patience,
        seed=args.seed,
        deterministic=not args.non_deterministic,
        resume_path=args.resume,
    )
    try:
        summary = run_training(config)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(
        f"Training finished. Best epoch: {summary['best_epoch']} | "
        f"Best val_macro_f1: {summary['best_val_macro_f1']:.4f} | "
        f"Artifacts: {summary['output_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
