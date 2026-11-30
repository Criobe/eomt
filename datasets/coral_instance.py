# ---------------------------------------------------------------
# Base classes for coral instance segmentation datasets.
# Reads directly from a FiftyOne COCO export (no zip required).
#
# Expected layout:
#   {path}/
#     train/
#       data/        ← images (.JPG)
#       labels.json  ← COCO-format annotations
#     val/
#       data/
#       labels.json
# ---------------------------------------------------------------

import json
from pathlib import Path
from typing import Optional, Union

import torch
from PIL import Image
from pycocotools import mask as coco_mask
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors

from datasets.lightning_data_module import LightningDataModule
from datasets.transforms import Transforms, ValTransforms


class CoralDataset(Dataset):
    """Base dataset for coral instance segmentation from FiftyOne COCO exports.
    Subclasses must define CLASS_MAPPING as a class attribute."""

    CLASS_MAPPING: dict[int, int] = {}

    def __init__(self, img_dir: Path, labels_json: Path, transforms=None):
        self.img_dir = img_dir
        self.transforms = transforms

        with open(labels_json) as f:
            data = json.load(f)

        id_to_filename = {img["id"]: img["file_name"] for img in data["images"]}

        # Build per-image annotation dicts keyed by filename
        self.labels_by_name: dict[str, dict] = {}
        self.polygons_by_name: dict[str, dict] = {}
        self.is_crowd_by_name: dict[str, dict] = {}

        for ann in data["annotations"]:
            name = id_to_filename[ann["image_id"]]
            if name not in self.labels_by_name:
                self.labels_by_name[name] = {}
                self.polygons_by_name[name] = {}
                self.is_crowd_by_name[name] = {}
            ann_id = ann["id"]
            self.labels_by_name[name][ann_id] = ann["category_id"]
            self.polygons_by_name[name][ann_id] = ann["segmentation"]
            self.is_crowd_by_name[name][ann_id] = bool(ann["iscrowd"])

        # Only keep images that have at least one annotation
        self.filenames = sorted(
            name for name in self.labels_by_name if self.labels_by_name[name]
        )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        name = self.filenames[index]
        img = tv_tensors.Image(Image.open(self.img_dir / name).convert("RGB"))
        h, w = img.shape[-2], img.shape[-1]

        masks, labels, is_crowd = [], [], []
        for ann_id, cat_id in self.labels_by_name[name].items():
            if cat_id not in self.CLASS_MAPPING:
                continue
            segmentation = self.polygons_by_name[name][ann_id]
            rles = coco_mask.frPyObjects(segmentation, h, w)
            rle = coco_mask.merge(rles) if isinstance(rles, list) else rles
            masks.append(tv_tensors.Mask(coco_mask.decode(rle), dtype=torch.bool))
            labels.append(self.CLASS_MAPPING[cat_id])
            is_crowd.append(self.is_crowd_by_name[name][ann_id])

        target = {
            "masks": tv_tensors.Mask(torch.stack(masks)),
            "labels": torch.tensor(labels),
            "is_crowd": torch.tensor(is_crowd),
        }

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target


class CoralStuffDataset(CoralDataset):
    """CoralDataset variant that merges per-instance masks into one mask per class (stuff-style).
    Suitable for semantic segmentation where instances of the same class are not distinguished."""

    def __getitem__(self, index):
        name = self.filenames[index]
        img = tv_tensors.Image(Image.open(self.img_dir / name).convert("RGB"))
        h, w = img.shape[-2], img.shape[-1]

        class_masks: dict[int, torch.Tensor] = {}
        for ann_id, cat_id in self.labels_by_name[name].items():
            if cat_id not in self.CLASS_MAPPING:
                continue
            segmentation = self.polygons_by_name[name][ann_id]
            rles = coco_mask.frPyObjects(segmentation, h, w)
            rle = coco_mask.merge(rles) if isinstance(rles, list) else rles
            mask = torch.from_numpy(coco_mask.decode(rle)).bool()
            mapped_id = self.CLASS_MAPPING[cat_id]
            if mapped_id in class_masks:
                class_masks[mapped_id] |= mask
            else:
                class_masks[mapped_id] = mask

        sorted_items = sorted(class_masks.items())
        target = {
            "masks": tv_tensors.Mask(torch.stack([m for _, m in sorted_items])),
            "labels": torch.tensor([lbl for lbl, _ in sorted_items]),
            "is_crowd": torch.zeros(len(sorted_items), dtype=torch.bool),
        }

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target


class CoralInstance(LightningDataModule):
    """Base LightningDataModule for coral instance segmentation.
    Subclasses must define DATASET_CLASS and NUM_CLASSES as class attributes."""

    DATASET_CLASS: type[CoralDataset] = CoralDataset
    NUM_CLASSES: int = 0

    def __init__(
        self,
        path,
        num_workers: int = 2,
        batch_size: int = 1,
        img_size: tuple[int, int] = (640, 640),
        num_classes: Optional[int] = None,
        color_jitter_enabled: bool = True,
        scale_range: tuple = (0.1, 2.0),
        vertical_flip_enabled: bool = False,
        val_img_size: Optional[tuple[int, int]] = None,
        check_empty_targets: bool = True,
    ) -> None:
        super().__init__(
            path=path,
            batch_size=batch_size,
            num_workers=num_workers,
            num_classes=num_classes if num_classes is not None else self.NUM_CLASSES,
            img_size=img_size,
            check_empty_targets=check_empty_targets,
        )
        self.save_hyperparameters(ignore=["_class_path"])
        self.val_img_size = val_img_size if val_img_size is not None else img_size
        self.transforms = Transforms(
            img_size=img_size,
            color_jitter_enabled=color_jitter_enabled,
            scale_range=scale_range,
            vertical_flip_enabled=vertical_flip_enabled,
        )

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
            transforms=ValTransforms(img_size=self.val_img_size),
        )
        return self

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            drop_last=True,
            collate_fn=self.train_collate,
            **self.dataloader_kwargs,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            collate_fn=self.eval_collate,
            **self.dataloader_kwargs,
        )
