"""EfficientNet-B0 transfer-learning pipeline for VERDANT AI (PlantVillage MVP-15).

All modules in this package are strictly isolated from the FastAPI inference
layer and the React frontend, and never access the held-out ``test`` split
during training or model selection.
"""

from .config import (
    ALLOWED_TRAINING_SPLITS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TrainingConfig,
)

__all__ = [
    "ALLOWED_TRAINING_SPLITS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "TrainingConfig",
]
