"""Constants for Mahjong Soul from-scratch CNN classifier and board detector."""

from typing import Dict, Tuple

TILE_CLASSES: Tuple[str, ...] = (
    "0m", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
    "0p", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
    "0s", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
    "1z", "2z", "3z", "4z", "5z", "6z", "7z",
)

BAD_CLASS: str = "bad"

CLASSIFIER_CLASSES: Tuple[str, ...] = TILE_CLASSES + (BAD_CLASS,)

CLASS_TO_IDX: Dict[str, int] = {
    label: idx for idx, label in enumerate(CLASSIFIER_CLASSES)
}
IDX_TO_CLASS: Dict[int, str] = {
    idx: label for idx, label in enumerate(CLASSIFIER_CLASSES)
}

TILE_TO_IDX: Dict[str, int] = {
    label: idx for idx, label in enumerate(TILE_CLASSES)
}
IDX_TO_TILE: Dict[int, str] = {
    idx: label for idx, label in enumerate(TILE_CLASSES)
}

TILE_INPUT_SIZE: int = 64
DETECTOR_INPUT_SIZE: int = 640
DETECTOR_STRIDE: int = 4

NORM_MEAN: float = 0.5
NORM_STD: float = 0.5

DEFAULT_PAD_COLOR: Tuple[int, int, int] = (28, 38, 48)
