# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment Setup

```bash
conda create -n eomt python==3.13.2
conda activate eomt
python3 -m pip install -r requirements.txt
wandb login  # optional, for experiment logging
```

## Common Commands

**Training:**
```bash
python3 main.py fit \
  -c configs/dinov2/coco/panoptic/eomt_large_640.yaml \
  --trainer.devices 4 \
  --data.batch_size 4 \
  --data.path /path/to/dataset
```
Total batch size must equal `devices × batch_size = 16`.

**Evaluation:**
```bash
python3 main.py validate \
  -c configs/dinov2/coco/panoptic/eomt_large_640.yaml \
  --model.network.masked_attn_enabled False \
  --trainer.devices 4 \
  --data.batch_size 4 \
  --data.path /path/to/dataset \
  --model.ckpt_path /path/to/pytorch_model.bin
```

**Key flags:**
- `--compile_disabled` — skip `torch.compile` (useful for debugging)
- `--model.ckpt_path` — load a checkpoint for fine-tuning or evaluation
- `--model.load_ckpt_class_head False` — skip loading the classification head (e.g., when fine-tuning on a different dataset)
- `--model.delta_weights False` — load absolute weights instead of delta weights (DINOv3 models only; delta mode is the default)

**Inference notebook:** `inference.ipynb` provides interactive inference with auto-downloaded checkpoints.

## Architecture

EoMT repurposes a plain ViT for segmentation by injecting learnable query tokens directly into the ViT's token sequence during its final `num_blocks` transformer blocks (default: 4). There is no separate decoder.

### Data flow

1. `main.py` — Entry point. Uses `LightningCLI` (jsonargparse-based) to wire YAML configs to `LightningModule` + `LightningDataModule`. Automatically links `num_classes`, `img_size`, and `ckpt_path` from the data config to the model config via `parser.link_arguments`. Applies `torch.compile` unless `--compile_disabled`.
2. `models/vit.py` — `ViT` wraps either a `timm` backbone (DINOv2) or a HuggingFace `AutoModel` backbone (DINOv3). Normalizes images with ImageNet mean/std.
3. `models/eomt.py` — `EoMT` is the core module. It:
   - Embeds patches through the ViT backbone
   - Prepends `num_q` learnable query tokens at the start of the final `num_blocks` blocks
   - At each of those blocks, computes intermediate mask/class predictions and builds a boolean attention mask (queries attend only to their predicted foreground patches — "masked attention")
   - The masked attention probability is annealed from 1→0 during training via `attn_mask_probs` buffers
   - Returns lists of `mask_logits` and `class_logits` (one per block)
4. `models/scale_block.py` — Upscales patch-grid features (2× per block) before computing mask logits via einsum with query features.
5. `training/lightning_module.py` — Base `LightningModule`. Contains optimizer config (AdamW with layer-wise LR decay across ViT blocks), the `TwoStageWarmupPolySchedule` scheduler, evaluation utilities (windowed inference for semantic, resize+pad for instance/panoptic), metric logging to WandB.
6. `training/mask_classification_{panoptic,instance,semantic}.py` — Task-specific subclasses of `LightningModule`. Each defines `criterion` (Hungarian matching loss), `eval_step`, and `on_validation_epoch_end`.
7. `training/mask_classification_loss.py` — Hungarian matching + mask, dice, and cross-entropy losses applied at every block.
8. `datasets/` — Dataset classes (COCO panoptic/instance, ADE20K panoptic/semantic, Cityscapes semantic) read data directly from `.zip` files without extraction. `lightning_data_module.py` is the base class.

### Config structure

```
configs/
  dinov2/          # DINOv2 backbones
    coco/{panoptic,instance}/
    ade20k/{panoptic,semantic}/
    cityscapes/semantic/
  dinov3/          # DINOv3 backbones (delta weights by default)
    coco/{panoptic,instance}/
    ade20k/semantic/
```

YAML configs use jsonargparse's `class_path`/`init_args` pattern, so each config fully specifies the model, data, and trainer subclasses.

### DINOv3 delta weights

DINOv3 checkpoints store *delta weights* (differences from the base DINOv3 weights). On load, `LightningModule` zeros non-encoder parameters, loads the checkpoint, and adds the two state dicts element-wise. Pass `--model.delta_weights False` to use absolute weights instead.
