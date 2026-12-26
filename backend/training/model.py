"""EfficientNet-B0 model builder and stage freeze/unfreeze helpers."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import EfficientNet, EfficientNet_B0_Weights, efficientnet_b0


def build_efficientnet_b0(
    num_classes: int = 15,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> EfficientNet:
    """Instantiate EfficientNet-B0 with a custom classification head.

    Args:
        num_classes: Number of output classes (15 for PlantVillage MVP-15).
        pretrained: If ``True``, loads ``EfficientNet_B0_Weights.IMAGENET1K_V1``.
            If ``False``, uses ``weights=None`` (no network download).
        dropout: Dropout probability before the final linear layer.

    Returns:
        Configured ``EfficientNet`` model.
    """
    if num_classes <= 1:
        raise ValueError(f"num_classes must be > 1, got {num_classes}.")
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"dropout must be in [0, 1), got {dropout}.")

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    in_features = model.classifier[-1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features=in_features, out_features=num_classes),
    )
    return model


def freeze_backbone(model: EfficientNet) -> None:
    """Freeze all feature-extractor weights and leave the classifier trainable."""
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_backbone(
    model: EfficientNet,
    unfreeze_last_n_blocks: int | None = None,
) -> None:
    """Unfreeze the entire backbone or only the final ``N`` feature blocks.

    The classifier head always remains trainable.
    """
    total_blocks = len(model.features)
    if unfreeze_last_n_blocks is None:
        for param in model.features.parameters():
            param.requires_grad = True
    else:
        if unfreeze_last_n_blocks <= 0:
            raise ValueError(
                f"unfreeze_last_n_blocks must be None or > 0, got {unfreeze_last_n_blocks}."
            )
        freeze_until = max(0, total_blocks - unfreeze_last_n_blocks)
        for idx, block in enumerate(model.features):
            trainable = idx >= freeze_until
            for param in block.parameters():
                param.requires_grad = trainable

    for param in model.classifier.parameters():
        param.requires_grad = True


def set_train_mode_for_frozen_bn(model: EfficientNet) -> None:
    """Set model to train mode while keeping completely frozen BatchNorm layers in eval mode.

    Prevents running mean/variance drift when feature-extractor blocks are frozen
    during Stage 1 warmup.
    """
    model.train()
    for module in model.features.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            params = list(module.parameters(recurse=False))
            if params and all(not p.requires_grad for p in params):
                module.eval()


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
