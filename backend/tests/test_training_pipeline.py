"""Offline unit tests for the VERDANT AI EfficientNet-B0 training pipeline.

All model tests use ``pretrained=False`` (``weights=None``) and never download
weights, access real training/test runs, or execute a dry-run training session.
"""

from __future__ import annotations

import csv
from io import BytesIO
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.preprocessing_service import (  # noqa: E402
    decode_image_to_rgb,
    letterbox_resize,
    normalize_image,
)
from training.config import (  # noqa: E402
    ALLOWED_TRAINING_SPLITS,
    DEFAULT_AUDIT_REPORT_PATH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TrainingConfig,
)
from training.dataset import (  # noqa: E402
    ManifestSample,
    PlantVillageDataset,
    build_train_augmentation,
    count_samples_per_class,
    load_class_to_index,
    load_manifest_samples,
    verify_disjoint_splits,
)
from training.metrics import (  # noqa: E402
    compute_classification_metrics,
    compute_confusion_matrix,
)
from training.model import (  # noqa: E402
    build_efficientnet_b0,
    count_parameters,
    freeze_backbone,
    set_train_mode_for_frozen_bn,
    unfreeze_backbone,
)
from training.train import (  # noqa: E402
    _build_optimizer,
    _extract_learning_rates,
    _handle_cuda_oom,
    _validate_resume_compatibility,
    evaluate_validation,
    parse_args,
    run_training,
    train_one_epoch,
)
from training.utils import (  # noqa: E402
    capture_rng_state,
    compute_class_weights,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
    seed_everything,
)


def _save_temp_image(path: Path, size: tuple[int, int] = (64, 48), color: tuple[int, int, int] = (40, 140, 60)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    path.write_bytes(buf.getvalue())


def _write_synthetic_manifest(
    root: Path,
    class_to_index: dict[str, int],
) -> tuple[Path, Path]:
    audit_path = root / "audit_report.json"
    audit_path.write_text(json.dumps({"class_to_index": class_to_index}), encoding="utf-8")

    manifest_path = root / "manifest.csv"
    rows = []
    idx = 0
    for split in ("train", "val", "test"):
        for label in sorted(class_to_index):
            rel = f"imgs/{split}/{label}.png"
            _save_temp_image(root / rel, size=(80, 40), color=((idx * 17) % 256, 120, 60))
            rows.append(
                {
                    "image_path": rel,
                    "label": label,
                    "crop": label.split("___", 1)[0],
                    "split": split,
                    "format": "PNG",
                    "width": 80,
                    "height": 40,
                    "file_size_bytes": 100,
                    "sha256": f"hash_{split}_{idx:04d}",
                    "is_duplicate": "False",
                    "duplicate_group_size": 1,
                }
            )
            idx += 1

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return manifest_path, audit_path


class TestConfigAndCli(unittest.TestCase):
    """Tests for TrainingConfig defaults and validation."""

    def test_required_defaults(self) -> None:
        cfg = TrainingConfig()
        cfg.validate()
        self.assertEqual(cfg.batch_size, 16)
        self.assertEqual(cfg.num_workers, 0)
        self.assertEqual(cfg.class_weight_mode, "sqrt_inv")
        self.assertTrue(cfg.pretrained)
        self.assertTrue(cfg.use_amp)
        self.assertEqual(cfg.amp_dtype, "float16")
        self.assertEqual(cfg.seed, 42)
        self.assertEqual(ALLOWED_TRAINING_SPLITS, frozenset({"train", "val"}))

    def test_cli_defaults_and_flags(self) -> None:
        args = parse_args([])
        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.num_workers, 0)
        self.assertEqual(args.class_weight_mode, "sqrt_inv")
        self.assertFalse(args.no_pretrained)
        self.assertFalse(args.no_amp)

        args_custom = parse_args(["--no-pretrained", "--no-amp", "--batch-size", "8", "--class-weight-mode", "effective"])
        self.assertTrue(args_custom.no_pretrained)
        self.assertTrue(args_custom.no_amp)
        self.assertEqual(args_custom.batch_size, 8)
        self.assertEqual(args_custom.class_weight_mode, "effective")

    def test_invalid_config_values_rejected(self) -> None:
        for bad_kwargs in (
            {"batch_size": 0},
            {"num_workers": -1},
            {"class_weight_mode": "unknown"},
            {"warmup_epochs": 25, "epochs": 20},
            {"amp_dtype": "float64"},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                cfg = TrainingConfig(**bad_kwargs)
                with self.assertRaises(ValueError):
                    cfg.validate()


class TestManifestAndDataset(unittest.TestCase):
    """Tests for canonical class mapping, test-split isolation, and preprocessing reuse."""

    def test_loads_canonical_class_to_index_from_audit_report(self) -> None:
        mapping = load_class_to_index(DEFAULT_AUDIT_REPORT_PATH)
        self.assertEqual(len(mapping), 15)
        self.assertEqual(sorted(mapping.values()), list(range(15)))
        self.assertEqual(mapping["Pepper,_bell___Bacterial_spot"], 0)
        self.assertEqual(mapping["Tomato___healthy"], 14)

    def test_strictly_blocks_test_split_access(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mapping = {"ClassA": 0, "ClassB": 1}
            manifest_path, audit_path = _write_synthetic_manifest(root, mapping)
            loaded_map = load_class_to_index(audit_path)

            with self.assertRaises(ValueError):
                load_manifest_samples(manifest_path, split="test", class_to_index=loaded_map, repo_root=root)

            train_samples = load_manifest_samples(manifest_path, split="train", class_to_index=loaded_map, repo_root=root)
            val_samples = load_manifest_samples(manifest_path, split="val", class_to_index=loaded_map, repo_root=root)
            self.assertEqual(len(train_samples), 2)
            self.assertEqual(len(val_samples), 2)
            verify_disjoint_splits(train_samples, val_samples)

            # Defense-in-depth check on PlantVillageDataset itself.
            forbidden_sample = ManifestSample(
                image_path=root / "imgs/test/ClassA.png",
                relative_path="imgs/test/ClassA.png",
                label="ClassA",
                class_index=0,
                split="test",
                sha256="hash_forbidden",
            )
            with self.assertRaises(ValueError):
                PlantVillageDataset([forbidden_sample])

    def test_val_dataset_matches_preprocessing_service_plus_imagenet_norm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "wide.png"
            _save_temp_image(img_path, size=(120, 60), color=(90, 180, 45))
            sample = ManifestSample(
                image_path=img_path,
                relative_path="wide.png",
                label="Tomato___healthy",
                class_index=14,
                split="val",
                sha256="abc123",
            )
            ds = PlantVillageDataset([sample], train_augmentation=None)
            tensor, label = ds[0]

            # Build reference strictly from preprocessing_service + ImageNet norm.
            rgb = decode_image_to_rgb(img_path.read_bytes(), pad_color=(0, 0, 0))
            padded, _, _, _ = letterbox_resize(rgb, target_size=(224, 224), pad_color=(0, 0, 0))
            ref = np.transpose(normalize_image(padded), (2, 0, 1)).astype(np.float32)
            mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
            std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
            ref_norm = (ref - mean) / std

            self.assertEqual(label, 14)
            self.assertEqual(tuple(tensor.shape), (3, 224, 224))
            self.assertEqual(tensor.dtype, torch.float32)
            np.testing.assert_allclose(tensor.numpy(), ref_norm, rtol=1e-5, atol=1e-5)

    def test_train_dataset_augmentation_returns_normalized_chw_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "leaf.png"
            _save_temp_image(img_path, size=(100, 100), color=(60, 170, 80))
            sample = ManifestSample(
                image_path=img_path,
                relative_path="leaf.png",
                label="Potato___healthy",
                class_index=4,
                split="train",
                sha256="def456",
            )
            seed_everything(42)
            cfg = TrainingConfig()
            ds = PlantVillageDataset([sample], train_augmentation=build_train_augmentation(cfg))
            tensor, label = ds[0]

            self.assertEqual(label, 4)
            self.assertEqual(tuple(tensor.shape), (3, 224, 224))
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertTrue(torch.isfinite(tensor).all())

    def test_count_samples_per_class(self) -> None:
        samples = [
            ManifestSample(Path("a"), "a", "C0", 0, "train", "h1"),
            ManifestSample(Path("b"), "b", "C0", 0, "train", "h2"),
            ManifestSample(Path("c"), "c", "C2", 2, "train", "h3"),
        ]
        self.assertEqual(count_samples_per_class(samples, 3), [2, 0, 1])


class TestClassWeightsAndMetrics(unittest.TestCase):
    """Tests for class weighting modes and pure-NumPy classification metrics."""

    def test_class_weight_modes_and_exact_sqrt_inv_formula(self) -> None:
        counts = [100, 400]
        self.assertIsNone(compute_class_weights(counts, mode="none"))

        w_sqrt = compute_class_weights(counts, mode="sqrt_inv")
        assert w_sqrt is not None
        self.assertAlmostEqual(float(w_sqrt.mean().item()), 1.0, places=5)
        # sqrt(400 / 100) == 2.0 ratio between minority and majority class.
        self.assertAlmostEqual(float(w_sqrt[0] / w_sqrt[1]), 2.0, places=5)

        w_inv = compute_class_weights(counts, mode="inv")
        assert w_inv is not None
        self.assertAlmostEqual(float(w_inv.mean().item()), 1.0, places=5)
        self.assertAlmostEqual(float(w_inv[0] / w_inv[1]), 4.0, places=5)

        w_eff = compute_class_weights(counts, mode="effective", effective_num_beta=0.99)
        assert w_eff is not None
        self.assertAlmostEqual(float(w_eff.mean().item()), 1.0, places=5)
        self.assertGreater(float(w_eff[0]), float(w_eff[1]))

    def test_metrics_match_hand_calculated_values(self) -> None:
        # Class 0: TP=2, FP=1, FN=0 -> P=2/3, R=1.0, F1=4/5=0.8
        # Class 1: TP=1, FP=0, FN=1 -> P=1.0, R=0.5, F1=2/3
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 0, 1]
        cm = compute_confusion_matrix(y_true, y_pred, num_classes=2)
        np.testing.assert_array_equal(cm, np.array([[2, 0], [1, 1]]))

        m = compute_classification_metrics(y_true, y_pred, num_classes=2, class_names=["A", "B"])
        self.assertAlmostEqual(m["accuracy"], 0.75, places=5)
        self.assertAlmostEqual(m["macro_f1"], (0.8 + 2 / 3) / 2, places=5)
        self.assertAlmostEqual(m["weighted_f1"], (0.8 + 2 / 3) / 2, places=5)
        self.assertEqual(m["per_class"][0]["support"], 2)
        self.assertEqual(m["per_class"][1]["recall"], 0.5)


class TestModelAndUtils(unittest.TestCase):
    """Tests for EfficientNet-B0 builder (weights=None), freezing, checkpoints, and OOM handler."""

    def test_efficientnet_b0_head_and_stage_freezing_without_downloads(self) -> None:
        model = build_efficientnet_b0(num_classes=15, pretrained=False, dropout=0.3)
        x = torch.randn(2, 3, 224, 224)
        with torch.inference_mode():
            logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 15))

        freeze_backbone(model)
        frozen_stats = count_parameters(model)
        self.assertLess(frozen_stats["trainable"], frozen_stats["total"])
        self.assertEqual(
            frozen_stats["trainable"],
            sum(p.numel() for p in model.classifier.parameters()),
        )

        set_train_mode_for_frozen_bn(model)
        bn_states = [
            m.training for m in model.features.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        self.assertTrue(bn_states and not any(bn_states))

        unfreeze_backbone(model, unfreeze_last_n_blocks=2)
        partial_stats = count_parameters(model)
        self.assertGreater(partial_stats["trainable"], frozen_stats["trainable"])
        self.assertLess(partial_stats["trainable"], partial_stats["total"])

        unfreeze_backbone(model, unfreeze_last_n_blocks=None)
        full_stats = count_parameters(model)
        self.assertEqual(full_stats["trainable"], full_stats["total"])

    def test_checkpoint_round_trip_and_oom_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "test_ckpt.pt"
            payload = {"epoch": 3, "best_val_macro_f1": 0.9123, "class_to_index": {"A": 0, "B": 1}}
            save_checkpoint(payload, ckpt_path)
            loaded = load_checkpoint(ckpt_path)
            self.assertEqual(loaded["epoch"], 3)
            self.assertAlmostEqual(loaded["best_val_macro_f1"], 0.9123, places=4)

        cfg = TrainingConfig(batch_size=16, grad_accum_steps=1)
        with patch("torch.cuda.empty_cache"):
            with self.assertRaises(RuntimeError) as ctx:
                _handle_cuda_oom(
                    RuntimeError("simulated oom"),
                    phase="training",
                    config=cfg,
                    device=torch.device("cpu"),
                )
        self.assertIn("batch_size=16", str(ctx.exception))
        self.assertIn("out of memory", str(ctx.exception).lower())


class TestHardeningFixes(unittest.TestCase):
    """Focused tests for gradient accumulation, atomic saves, RNG, LR logging, val_ce_loss, and resume."""

    def test_gradient_accumulation_remainder_scaling_is_exact(self) -> None:
        # 5 single-sample batches with accum_steps=2 -> groups of size [2, 2, 1].
        xs = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
        ys = torch.tensor([0, 1, 0, 1, 1])
        loader = DataLoader(TensorDataset(xs, ys), batch_size=1, shuffle=False)

        class DummyLinear(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = nn.Identity()
                self.classifier = nn.Linear(1, 2)
                with torch.no_grad():
                    self.classifier.weight.fill_(0.5)
                    self.classifier.bias.zero_()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.classifier(self.features(x))

        model = DummyLinear()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        # Capture gradient seen on each optimizer step.
        captured_grads: list[torch.Tensor] = []
        orig_step = optimizer.step

        def record_step(*args, **kwargs):
            captured_grads.append(model.classifier.weight.grad.detach().clone())
            return orig_step(*args, **kwargs)

        cfg = TrainingConfig(batch_size=1, grad_accum_steps=2, grad_clip_norm=0.0)
        with patch.object(optimizer, "step", side_effect=record_step):
            train_one_epoch(
                model=model,
                loader=loader,
                criterion=criterion,
                optimizer=optimizer,
                scaler=None,
                device=torch.device("cpu"),
                config=cfg,
                amp_enabled=False,
                amp_dtype=None,
            )

        # Verify we stepped exactly 3 times (after batch 2, batch 4, and batch 5).
        self.assertEqual(len(captured_grads), 3)

        # Single-sample remainder group (size=1) with accum_steps=4 must divide by 1, NOT 4.
        model_check = DummyLinear()
        opt_check = torch.optim.SGD(model_check.parameters(), lr=0.1)
        one_loader = DataLoader(TensorDataset(xs[4:5], ys[4:5]), batch_size=1, shuffle=False)
        grads_single: list[torch.Tensor] = []
        orig_single = opt_check.step

        def rec_single(*args, **kwargs):
            grads_single.append(model_check.classifier.weight.grad.detach().clone())
            return orig_single(*args, **kwargs)

        with patch.object(opt_check, "step", side_effect=rec_single):
            train_one_epoch(
                model=model_check,
                loader=one_loader,
                criterion=criterion,
                optimizer=opt_check,
                scaler=None,
                device=torch.device("cpu"),
                config=TrainingConfig(batch_size=1, grad_accum_steps=4, grad_clip_norm=0.0),
                amp_enabled=False,
                amp_dtype=None,
            )
        ref_direct = DummyLinear()
        loss = criterion(ref_direct(xs[4:5]), ys[4:5])
        loss.backward()
        torch.testing.assert_close(grads_single[0], ref_direct.classifier.weight.grad)

    def test_atomic_checkpoint_save_preserves_existing_file_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "model.pt"
            save_checkpoint({"version": 1}, ckpt_path)

            with patch("training.utils.torch.save", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    save_checkpoint({"version": 2}, ckpt_path)

            # Original checkpoint remains intact and no temp files remain.
            self.assertEqual(load_checkpoint(ckpt_path)["version"], 1)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["model.pt"])

    def test_rng_state_capture_and_restore(self) -> None:
        seed_everything(123)
        gen = torch.Generator().manual_seed(123)
        _ = random.random()
        _ = np.random.rand(3)
        _ = torch.rand(3)
        _ = torch.rand(3, generator=gen)

        saved = capture_rng_state(dataloader_generator=gen)
        expected_py = random.random()
        expected_np = np.random.rand(3)
        expected_t = torch.rand(3)
        expected_gen = torch.rand(3, generator=gen)

        # Advance RNGs further, then restore and confirm exact replay.
        _ = random.random()
        _ = np.random.rand(5)
        _ = torch.rand(5)
        _ = torch.rand(5, generator=gen)

        restore_rng_state(saved, dataloader_generator=gen)
        self.assertEqual(random.random(), expected_py)
        np.testing.assert_array_equal(np.random.rand(3), expected_np)
        torch.testing.assert_close(torch.rand(3), expected_t)
        torch.testing.assert_close(torch.rand(3, generator=gen), expected_gen)

    def test_resume_compatibility_validation(self) -> None:
        cfg = TrainingConfig(num_classes=15, warmup_epochs=3, class_weight_mode="sqrt_inv")
        class_map = {f"C{i}": i for i in range(15)}
        good_ckpt = {
            "model_state_dict": {},
            "optimizer_state_dict": {"param_groups": []},
            "epoch": 2,
            "stage": 1,
            "class_to_index": class_map,
            "config": cfg.to_dict(),
        }
        _validate_resume_compatibility(good_ckpt, config=cfg, class_to_index=class_map)

        # Mismatched warmup_epochs rejected.
        bad_cfg = TrainingConfig(num_classes=15, warmup_epochs=5, class_weight_mode="sqrt_inv")
        with self.assertRaises(ValueError):
            _validate_resume_compatibility(good_ckpt, config=bad_cfg, class_to_index=class_map)

        # Mismatched class_to_index rejected.
        with self.assertRaises(ValueError):
            _validate_resume_compatibility(good_ckpt, config=cfg, class_to_index={"X": 0})

    def test_evaluate_validation_reports_unweighted_ce_loss_separately(self) -> None:
        xs = torch.randn(4, 3, 224, 224)
        ys = torch.tensor([0, 0, 1, 1])
        loader = DataLoader(TensorDataset(xs, ys), batch_size=4, shuffle=False)

        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 224 * 224, 2))
        weighted_crit = nn.CrossEntropyLoss(weight=torch.tensor([3.0, 0.5]), label_smoothing=0.1)
        unweighted_crit = nn.CrossEntropyLoss()

        cfg = TrainingConfig(num_classes=2)
        val_loss, val_ce_loss, metrics = evaluate_validation(
            model=model,
            loader=loader,
            criterion=weighted_crit,
            device=torch.device("cpu"),
            config=cfg,
            class_names=["A", "B"],
            amp_enabled=False,
            amp_dtype=None,
            ce_criterion=unweighted_crit,
        )

        with torch.inference_mode():
            expected_ce = float(unweighted_crit(model(xs), ys).item())
            expected_w = float(weighted_crit(model(xs), ys).item())

        self.assertAlmostEqual(val_ce_loss, expected_ce, places=5)
        self.assertAlmostEqual(val_loss, expected_w, places=5)
        self.assertNotAlmostEqual(val_loss, val_ce_loss, places=3)
        self.assertEqual(metrics["total_samples"], 4)

    def test_stage_transition_lr_logging_early_stopping_and_resume_synthetic(self) -> None:
        class TinyEfficientNetLike(nn.Module):
            def __init__(self, num_classes: int = 2) -> None:
                super().__init__()
                self.features = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.AdaptiveAvgPool2d(1), nn.Flatten())
                self.classifier = nn.Sequential(nn.Dropout(0.0), nn.Linear(4, num_classes))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.classifier(self.features(x))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mapping = {"ClassA": 0, "ClassB": 1}
            manifest_path, audit_path = _write_synthetic_manifest(root, mapping)
            out_dir = root / "artifacts"

            # Verify helper returns exact dual learning rates.
            tiny = TinyEfficientNetLike(2)
            opt1 = _build_optimizer(tiny, TrainingConfig(head_lr=1e-3), stage=1)
            self.assertEqual(_extract_learning_rates(opt1, stage=1), (0.0, 1e-3))
            opt2 = _build_optimizer(tiny, TrainingConfig(backbone_lr=1e-4, head_finetune_lr=3e-4), stage=2)
            self.assertEqual(_extract_learning_rates(opt2, stage=2), (1e-4, 3e-4))

            # Run 3 epochs (warmup=2, patience=1): Stage 1 MUST NOT early-stop before epoch 3!
            cfg = TrainingConfig(
                manifest_path=manifest_path,
                audit_report_path=audit_path,
                repo_root=root,
                output_dir=out_dir,
                num_classes=2,
                pretrained=False,
                device="cpu",
                use_amp=False,
                batch_size=2,
                grad_accum_steps=1,
                num_workers=0,
                epochs=3,
                warmup_epochs=2,
                early_stopping_patience=1,
                seed=42,
            )
            with patch("training.train.build_efficientnet_b0", return_value=TinyEfficientNetLike(2)):
                summary = run_training(cfg)

            self.assertEqual(summary["history_len"], 3)
            self.assertIsNotNone(summary["best_val_metrics"])
            self.assertIsNotNone(summary["best_val_ce_loss"])

            with (out_dir / "history.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            # Epochs 1-2 in Stage 1: backbone_lr == 0, head_lr == 1e-3.
            self.assertEqual(float(rows[0]["backbone_lr"]), 0.0)
            self.assertAlmostEqual(float(rows[0]["head_lr"]), 1e-3, places=6)
            self.assertEqual(int(rows[1]["stage"]), 1)
            # Epoch 3 in Stage 2: exact initial differential LRs logged BEFORE scheduler.step().
            self.assertEqual(int(rows[2]["stage"]), 2)
            self.assertAlmostEqual(float(rows[2]["backbone_lr"]), 1e-4, places=6)
            self.assertAlmostEqual(float(rows[2]["head_lr"]), 3e-4, places=6)
            self.assertIn("val_ce_loss", rows[0])

            # Resume from last_model.pt for 1 more epoch with impossible min_delta so it doesn't improve.
            resume_cfg = TrainingConfig(
                manifest_path=manifest_path,
                audit_report_path=audit_path,
                repo_root=root,
                output_dir=out_dir,
                num_classes=2,
                pretrained=False,
                device="cpu",
                use_amp=False,
                batch_size=2,
                grad_accum_steps=1,
                num_workers=0,
                epochs=4,
                warmup_epochs=2,
                early_stopping_patience=5,
                early_stopping_min_delta=10.0,
                seed=42,
                resume_path=out_dir / "last_model.pt",
            )
            with patch("training.train.build_efficientnet_b0", return_value=TinyEfficientNetLike(2)):
                resumed_summary = run_training(resume_cfg)

            self.assertEqual(resumed_summary["history_len"], 4)
            # Even without improving on epoch 4, best_val_metrics must be restored from checkpoint!
            self.assertIsNotNone(resumed_summary["best_val_metrics"])
            self.assertEqual(resumed_summary["best_epoch"], summary["best_epoch"])
            self.assertAlmostEqual(resumed_summary["best_val_macro_f1"], summary["best_val_macro_f1"], places=6)

            last_ckpt = load_checkpoint(out_dir / "last_model.pt")
            self.assertIn("rng_state", last_ckpt)
            self.assertIn("best_val_metrics", last_ckpt)
            self.assertIsNotNone(last_ckpt["rng_state"]["dataloader_generator"])


if __name__ == "__main__":
    unittest.main()
