"""
Visualize coral data augmentations and save the result as an HTML report.

Usage:
    python visualize_augmentations.py \
        --config configs/dinov3/coral/instance/eomt_base_640_banggai.yaml \
        --data   /path/to/coral/data \
        --idx    0 \
        --n      8 \
        --split  train \
        --out    augmentations.html
"""

import argparse
import base64
import importlib
import io
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from datasets.transforms import Transforms, ValTransforms

# ── colours for mask overlay ──────────────────────────────────────────────────
COLORS = plt.cm.hsv(np.linspace(0, 0.9, 20))[:, :3]


# ── helpers ───────────────────────────────────────────────────────────────────

def overlay_masks(img_tensor, target, alpha=0.45):
    img_np = img_tensor.permute(1, 2, 0).numpy().astype(np.uint8).copy()
    for mask, label in zip(target["masks"], target["labels"]):
        color = (COLORS[label.item() % len(COLORS)] * 255).astype(np.uint8)
        img_np[mask.numpy()] = (
            (1 - alpha) * img_np[mask.numpy()] + alpha * color
        ).astype(np.uint8)
    return img_np


def legend_patches(labels_tensor):
    return [
        mpatches.Patch(color=COLORS[c % len(COLORS)], label=str(c))
        for c in labels_tensor.unique().tolist()
    ]


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def img_tag(b64: str, title: str = "") -> str:
    header = f"<h2>{title}</h2>" if title else ""
    return (
        f"{header}"
        f'<img src="data:image/png;base64,{b64}" '
        f'style="max-width:100%;display:block;margin:12px 0;">'
    )


# ── figures ───────────────────────────────────────────────────────────────────

def make_augmentation_grid(raw_ds, img_idx, train_tfm, val_tfm,
                            img_size, val_img_size, n_augmented):
    img_raw, target_raw = raw_ds[img_idx]

    ncols = n_augmented // 2
    fig, axes = plt.subplots(4, ncols, figsize=(ncols * 3.5, 4 * 3.5))
    fig.suptitle(
        f"img_idx={img_idx}  raw={tuple(img_raw.shape[-2:])}  "
        f"train_crop={img_size}  val_size={val_img_size}",
        fontsize=11,
    )

    # row 0: raw + val transform
    img_val, target_val = val_tfm(
        img_raw.clone(), {k: v.clone() for k, v in target_raw.items()}
    )
    axes[0, 0].imshow(overlay_masks(img_raw, target_raw))
    axes[0, 0].set_title(f"Raw  {tuple(img_raw.shape[-2:])}", fontsize=8)
    axes[0, 0].axis("off")
    axes[0, 1].imshow(overlay_masks(img_val, target_val))
    axes[0, 1].set_title(f"Val transform  {tuple(img_val.shape[-2:])}", fontsize=8)
    axes[0, 1].axis("off")
    for col in range(2, ncols):
        axes[0, col].axis("off")

    # rows 1-3: train augmentations
    for ax_i, ax in enumerate(axes[1:].flatten()):
        img_aug, target_aug = train_tfm(
            img_raw.clone(), {k: v.clone() for k, v in target_raw.items()}
        )
        ax.imshow(overlay_masks(img_aug, target_aug))
        ax.set_title(
            f"Aug #{ax_i + 1}  {tuple(img_aug.shape[-2:])}  "
            f"n={len(target_aug['labels'])}",
            fontsize=7,
        )
        ax.axis("off")

    fig.legend(
        handles=legend_patches(target_raw["labels"]),
        title="class", loc="lower right", fontsize=7,
        ncol=len(target_raw["labels"].unique()),
    )
    plt.tight_layout()
    return fig, img_raw, target_raw


def make_ablation(img_raw, target_raw, img_size):
    variants = [
        ("no flip  scale [0.1–2.0]",
         Transforms(img_size, True, (0.1, 2.0), False)),
        ("hflip only  scale [0.1–2.0]",
         Transforms(img_size, True, (0.1, 2.0), False)),
        ("hflip+vflip  scale [0.1–2.0]",
         Transforms(img_size, True, (0.1, 2.0), True)),
        ("hflip+vflip  scale [0.3–0.5]  (coral)",
         Transforms(img_size, True, (0.3, 0.5), True)),
    ]

    fig, axes = plt.subplots(1, len(variants), figsize=(len(variants) * 4, 4))
    fig.suptitle("Ablation: scale_range & vertical_flip (seed=42)", fontsize=11)

    for ax, (title, tfm) in zip(axes, variants):
        torch.manual_seed(42)
        img_a, tgt_a = tfm(
            img_raw.clone(), {k: v.clone() for k, v in target_raw.items()}
        )
        ax.imshow(overlay_masks(img_a, tgt_a))
        ax.set_title(title, fontsize=8, wrap=True)
        ax.axis("off")

    plt.tight_layout()
    return fig


# ── HTML template ─────────────────────────────────────────────────────────────

HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Augmentation report — {config_name}</title>
<style>
  body  {{ font-family: sans-serif; max-width: 1400px; margin: 0 auto; padding: 20px; background: #f8f8f8; }}
  h1   {{ color: #333; }}
  h2   {{ color: #555; margin-top: 32px; }}
  pre  {{ background: #eee; padding: 10px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
<h1>Data augmentation report</h1>
<pre>{config_summary}</pre>
{grid_tag}
{ablation_tag}
</body>
</html>
"""


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dinov3/coral/instance/eomt_base_640_banggai.yaml")
    parser.add_argument("--data",   required=True, help="Path to dataset root")
    parser.add_argument("--idx",    type=int, default=0, help="Image index")
    parser.add_argument("--n",      type=int, default=8, help="Number of augmented views")
    parser.add_argument("--split",  default="train", choices=["train", "val"])
    parser.add_argument("--out",    default="augmentations.html")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # ── dataset ──────────────────────────────────────────────────────────────
    data_cfg = config["data"]
    mod_name, cls_name = data_cfg["class_path"].rsplit(".", 1)
    dm_cls = getattr(importlib.import_module(mod_name), cls_name)
    explicit_keys = {"path", "batch_size", "num_workers", "check_empty_targets"}
    extra_args = {
        k: v for k, v in data_cfg.get("init_args", {}).items()
        if k not in explicit_keys
    }
    dm = dm_cls(
        path=args.data, batch_size=1, num_workers=0,
        check_empty_targets=False,
        **extra_args,
    )
    dm.setup()

    root = Path(args.data)
    raw_ds = dm.DATASET_CLASS(
        img_dir     = root / args.split / "data",
        labels_json = root / args.split / "labels.json",
        transforms  = None,
    )
    print(f"{args.split} images: {len(raw_ds)}")

    # ── transforms ───────────────────────────────────────────────────────────
    init_args    = data_cfg.get("init_args", {})
    img_size     = tuple(init_args.get("img_size",     [640, 640]))
    val_img_size = tuple(init_args.get("val_img_size", list(img_size)))

    train_tfm = Transforms(
        img_size              = img_size,
        color_jitter_enabled  = init_args.get("color_jitter_enabled", True),
        scale_range           = tuple(init_args.get("scale_range", [0.1, 2.0])),
        vertical_flip_enabled = init_args.get("vertical_flip_enabled", False),
    )
    val_tfm = ValTransforms(img_size=val_img_size)

    config_summary = (
        f"config        : {args.config}\n"
        f"data          : {args.data}\n"
        f"split         : {args.split}  ({len(raw_ds)} images)\n"
        f"img_idx       : {args.idx}\n"
        f"img_size      : {img_size}\n"
        f"val_img_size  : {val_img_size}\n"
        f"scale_range   : {init_args.get('scale_range')}\n"
        f"vertical_flip : {init_args.get('vertical_flip_enabled', False)}\n"
        f"color_jitter  : {init_args.get('color_jitter_enabled', True)}"
    )
    print(config_summary)

    # ── generate figures ──────────────────────────────────────────────────────
    fig_grid, img_raw, target_raw = make_augmentation_grid(
        raw_ds, args.idx, train_tfm, val_tfm, img_size, val_img_size, args.n
    )
    fig_ablation = make_ablation(img_raw, target_raw, img_size)

    # ── write HTML ────────────────────────────────────────────────────────────
    html = HTML_TEMPLATE.format(
        config_name    = Path(args.config).stem,
        config_summary = config_summary,
        grid_tag       = img_tag(fig_to_b64(fig_grid),     "Augmentation grid"),
        ablation_tag   = img_tag(fig_to_b64(fig_ablation), "Ablation: scale_range & vertical_flip"),
    )

    out_path = Path(args.out)
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved → {out_path.resolve()}")


if __name__ == "__main__":
    main()
