from pathlib import Path
from typing import Optional, Union

from datasets.coral_instance import CoralInstance
from datasets.criobe_finegrained_annotated import CriobeFineGrainedAnnotatedStuffDataset
from datasets.banggai_extended_annotated import BanggaiExtendedAnnotatedStuffDataset
from datasets.transforms import ValTransforms


class CoralSemantic(CoralInstance):
    """Base LightningDataModule for coral semantic segmentation.
    Val images are min-scaled to max_val_img_size; 2D sliding window handles tiling."""

    def __init__(
        self,
        path,
        num_workers: int = 2,
        batch_size: int = 1,
        img_size: tuple[int, int] = (518, 518),
        num_classes: Optional[int] = None,
        color_jitter_enabled: bool = True,
        scale_range: tuple = (0.5, 2.0),
        vertical_flip_enabled: bool = False,
        max_val_img_size: tuple[int, int] = (1920, 1920),
        check_empty_targets: bool = True,
    ) -> None:
        super().__init__(
            path=path,
            num_workers=num_workers,
            batch_size=batch_size,
            img_size=img_size,
            num_classes=num_classes,
            color_jitter_enabled=color_jitter_enabled,
            scale_range=scale_range,
            vertical_flip_enabled=vertical_flip_enabled,
            check_empty_targets=check_empty_targets,
        )
        self.save_hyperparameters(ignore=["_class_path"])
        self.max_val_img_size = max_val_img_size

    def setup(self, stage: Union[str, None] = None):
        root = Path(self.path)
        self.train_dataset = self.DATASET_CLASS(
            img_dir=root / "train" / "data",
            labels_json=root / "train" / "labels.json",
            transforms=self.transforms,
        )
        self.val_dataset = self.DATASET_CLASS(
            img_dir=root / "val" / "data",
            labels_json=root / "val" / "labels.json",
            transforms=ValTransforms(img_size=self.max_val_img_size),
        )
        return self


class CriobeFineGrainedAnnotatedSemantic(CoralSemantic):
    DATASET_CLASS = CriobeFineGrainedAnnotatedStuffDataset
    NUM_CLASSES = 16


class BanggaiExtendedAnnotatedSemantic(CoralSemantic):
    DATASET_CLASS = BanggaiExtendedAnnotatedStuffDataset
    NUM_CLASSES = 10
