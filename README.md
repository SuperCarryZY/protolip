# ProtoLIP K39 training

This directory contains the training-only release for the ProtoLIP K39 main
model. It excludes K23, component ablations, public-backbone transfer, and
evaluation scripts.

## Main configuration

- Frozen ItemizedCLIP backbone
- 39 semantic families and 512 total prototypes
- Direct prototype-mediated training with no knowledge distillation
- Area loss: weight 1.5, tolerated area 0.14
- Pairwise overlap loss: weight 0.25, min-overlap margin 0.20
- Batch size 256 with four-step gradient accumulation (effective batch 1024)
- 6,000 optimization steps, seed 1713

The launcher reproduces the configuration stored in the completed main-model
`summary.json`. Training writes `strong_checkpoint.pt`, `history.json`, and
`summary.json` to the requested output directory. An existing compatible
checkpoint is resumed automatically.

## Required inputs

1. An Itemized-CC0.3M JSONL manifest. Each row must contain `image`, `queries`,
   and optionally `source_key`.
2. The frozen ItemizedCLIP checkpoint.
3. The ItemizedCLIP source tree. By default it is expected at
   `<repo-root>/official/ItemizedCLIP/2D_images_Tasks/src`.

Image paths in the manifest may be absolute or relative to the manifest.
Feature shards are extracted automatically when `--feature-dir` is empty.

## Run

```bash
python release/protolip_k39_training/train_k39.py \
  --repo-root /path/to/repository \
  --manifest /path/to/query_manifest.jsonl \
  --checkpoint /path/to/itemizedclip_natural.pt \
  --feature-dir /path/to/features \
  --output-dir /path/to/output
```

Use `--force-extract` to rebuild feature shards and `--dry-run` to print the
resolved training command without starting training. The included
`submit_loni_gpu4.sbatch` is the corresponding LONI template.

## Code layout

- `train_k39.py`: small reproducible launcher with the main K39 settings.
- `src/train_natural_full_sharded_prototypes.py`: sharded feature extraction,
  training loop, checkpointing, and distributed support.
- `src/train_natural_strong_prototypes.py`: ProtoLIP module, routing, and
  spatial regularizers.
- `src/validate_intrinsic_prototype_skeleton.py`: frozen ItemizedCLIP loading
  and shared feature utilities.
- `taxonomy/concept_patterns_k39.json`: the exact K39 routing dictionary used
  by this training configuration.

## Taxonomy provenance

The bundled K39 file is the exact same-vocabulary K39 dictionary used by the
existing main checkpoint. Its source audit labels it as a coverage/sensitivity
probe derived from a partial DeepSeek extraction, not as a completed
open-corpus taxonomy. Preserve that qualification when describing this
artifact publicly.
