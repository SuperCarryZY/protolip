# ProtoLIP

[Paper on arXiv](https://arxiv.org/abs/2609.16284) · *From Sentence-Level to Object-Level Evidence Disentanglement*

When a vision–language model matches a caption to an image, which regions support each object in the caption? ProtoLIP uses the text query to separate evidence for the target object from nearby objects and background cues. It computes the image–text score directly from localized prototypes, so each contribution can be traced to a semantic family, a prototype, and an image region.

This repository contains the training code for the main model. It includes internal validation on a held-out split. The paper’s out-of-distribution benchmarks, ablation experiments, and backbone transfer experiments are outside the scope of this release.

## Setup

Install the training dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

You will also need the [ItemizedCLIP source tree](https://github.com/MLNeurosurg/ItemizedCLIP), its pretrained checkpoint, and an Itemized-CC0.3M manifest in JSONL format. Each line should contain an image path and a list of queries. The `source_key` field is optional. Relative image paths resolve from the manifest directory.

```json
{"image": "images/boat.jpg", "queries": ["a boat", "a boat on a lake"]}
```

## Training

Run the launcher from the root of this repository. Replace the example paths with your local paths.

```bash
python train_k39.py \
  --repo-root . \
  --itemizedclip-src /path/to/ItemizedCLIP/2D_images_Tasks/src \
  --manifest /path/to/query_manifest.jsonl \
  --checkpoint /path/to/itemizedclip_natural.pt \
  --feature-dir /path/to/features \
  --output-dir /path/to/output
```

Add `--dry-run` to inspect the training command. The launcher extracts feature shards on the first run. Use `--force-extract` to rebuild them.

Training writes `strong_checkpoint.pt`, `history.json`, and `summary.json` to the output directory. The trainer resumes from a compatible checkpoint automatically. Use a new output directory to start a fresh run.

For Slurm, adapt the account, paths, and launcher location in [the LONI template](submit_loni_gpu4.sbatch) to your environment.

## Default configuration

| Setting | Value |
| --- | --- |
| Backbone | Frozen ItemizedCLIP |
| Prototype layer | 512 prototypes across 39 semantic families |
| Training objective | Direct image–text matching through prototypes, without knowledge distillation |
| Area loss | Weight 1.5, tolerated area 0.14 |
| Pairwise overlap loss | Weight 0.25, minimum-overlap margin 0.20 |
| Batch size | 256 per GPU, 4 gradient accumulation steps |
| Optimization | 6,000 steps, seed 1713 |

## Implementation

- [Training loop](src/train_natural_full_sharded_prototypes.py) handles feature shards, distributed training, and checkpoints.
- [Prototype model](src/train_natural_strong_prototypes.py) implements routing and spatial regularization.
- [Feature utilities](src/validate_intrinsic_prototype_skeleton.py) load ItemizedCLIP and extract visual and textual features.

The [routing dictionary](taxonomy/concept_patterns_k39.json) matches the one used for the main checkpoint. The [source audit](taxonomy/concept_patterns_k39.audit.json) documents its scope. It was built from a partial DeepSeek extraction to study coverage and sensitivity and does not cover the full corpus.
