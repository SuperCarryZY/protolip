import argparse
import gc
import inspect
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as gradient_checkpoint
from tqdm import tqdm


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("PROTOLIP_ROOT", PACKAGE_ROOT)).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_natural_strong_prototypes import (  # noqa: E402
    EnhancedPrototypeMatcher,
    compile_concept_patterns,
    concept_bank_specs,
    concept_family_spatial_losses,
    concept_multi_allowed_bank_loss,
    concept_multihot_for_queries,
    evidence_losses,
    kd_loss,
    project_prototypes_to_teacher_evidence,
    residual_bank_spec,
    route_decorrelation_loss,
)
from validate_intrinsic_prototype_skeleton import (  # noqa: E402
    PIPStylePrototypeMatcher,
    PrototypeMatcher,
    contrastive_loss,
    extract_features,
    load_itemizedclip,
    load_manifest,
    region_pool_features,
    region_pool_maps,
    sparsemax,
    set_seed,
)


def distributed_context():
    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    rank = int(os.environ.get("RANK", "0") or "0")
    local_rank = int(os.environ.get("LOCAL_RANK", "0") or "0")
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size


def hard_negative_contrastive_loss(scores, topk: int = 16, margin: float = 0.0):
    labels = torch.arange(scores.shape[0], device=scores.device)
    n = scores.shape[0]
    if n <= 1:
        return torch.zeros((), device=scores.device)
    k = min(max(1, int(topk)), n - 1)
    eye = torch.eye(n, dtype=torch.bool, device=scores.device)
    neg = scores.masked_fill(eye, -1e4)
    row_logits = torch.cat([scores.diag().unsqueeze(1) + margin, neg.topk(k, dim=1).values], dim=1)
    col_logits = torch.cat([scores.diag().unsqueeze(1) + margin, neg.t().topk(k, dim=1).values], dim=1)
    return 0.5 * (F.cross_entropy(row_logits, labels.new_zeros(n)) + F.cross_entropy(col_logits, labels.new_zeros(n)))


def same_image_score_consistency_loss(scores, image_ids):
    if image_ids is None:
        return torch.zeros((), device=scores.device)
    ids = image_ids.to(scores.device)
    diag = scores.diag()
    losses = []
    for image_id in torch.unique(ids):
        group = torch.nonzero(ids == image_id, as_tuple=False).flatten()
        if group.numel() < 2:
            continue
        vals = diag[group]
        losses.append((vals - vals.mean()).pow(2).mean())
    if not losses:
        return torch.zeros((), device=scores.device)
    return torch.stack(losses).mean()


def score_blend_kd_loss(scores, teacher_scores, alpha: float, temperature: float):
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blended = alpha * teacher_scores.detach() + (1.0 - alpha) * scores
    return contrastive_loss(blended / max(temperature, 1e-6))


def clip_kd_feature_loss(student_features, teacher_features):
    """CLIP-KD feature alignment for the trainable query-conditioned image representation."""
    student = F.normalize(student_features, dim=-1)
    teacher = F.normalize(teacher_features.detach(), dim=-1)
    return F.mse_loss(student, teacher)


def bidirectional_soft_alignment_loss(
    student_scores,
    teacher_scores,
    temperature: float,
    hard_label_alpha: float,
):
    """Bidirectional distillation toward a hard/teacher-soft hybrid alignment target."""
    if student_scores.shape[0] <= 1:
        return torch.zeros((), device=student_scores.device)
    scale = max(float(temperature), 1e-6)
    alpha = float(np.clip(hard_label_alpha, 0.0, 1.0))
    eye = torch.eye(student_scores.shape[0], device=student_scores.device, dtype=student_scores.dtype)

    def directional(student, teacher):
        teacher_prob = F.softmax(teacher.detach() / scale, dim=1)
        target = alpha * eye + (1.0 - alpha) * teacher_prob
        return -(target * F.log_softmax(student / scale, dim=1)).sum(dim=1).mean() * (scale**2)

    return 0.5 * (
        directional(student_scores, teacher_scores)
        + directional(student_scores.t(), teacher_scores.t())
    )


def progressive_soft_alignment_loss(
    student_scores,
    teacher_scores,
    temperature: float,
    step: int,
    start_step: int,
    end_step: int,
):
    """PSD-style schedule from hard pair labels to frozen-teacher soft alignments."""
    start = max(0, int(start_step))
    end = max(start + 1, int(end_step))
    soft_fraction = float(np.clip((int(step) - start) / (end - start), 0.0, 1.0))
    loss = bidirectional_soft_alignment_loss(
        student_scores,
        teacher_scores,
        temperature,
        hard_label_alpha=1.0 - soft_fraction,
    )
    return loss, soft_fraction


def caption_listwise_kd_loss(
    student_scores,
    teacher_scores,
    concept_hits,
    min_concepts: int,
    temperature: float,
):
    """Distill bidirectional rankings only among compositional captions."""
    if concept_hits is None:
        raise ValueError("caption listwise KD requires per-query concept-family hits")
    if torch.is_tensor(concept_hits):
        caption_mask = concept_hits.to(student_scores.device).sum(dim=1) >= max(1, int(min_concepts))
    else:
        caption_mask = torch.tensor(
            [len(hits) >= max(1, int(min_concepts)) for hits in concept_hits],
            dtype=torch.bool,
            device=student_scores.device,
        )
    caption_idx = torch.nonzero(caption_mask, as_tuple=False).flatten()
    if caption_idx.numel() < 2:
        return torch.zeros((), device=student_scores.device), caption_idx.numel()
    student_caption = student_scores.index_select(0, caption_idx).index_select(1, caption_idx)
    teacher_caption = teacher_scores.index_select(0, caption_idx).index_select(1, caption_idx)
    return kd_loss(student_caption, teacher_caption, temperature), caption_idx.numel()


def query_granularity_mask(concept_hits, min_concepts: int, device: torch.device):
    if concept_hits is None:
        raise ValueError("query-granularity loss requires per-query concept-family hits")
    threshold = max(1, int(min_concepts))
    if torch.is_tensor(concept_hits):
        counts = concept_hits.to(device).sum(dim=1)
    else:
        counts = torch.tensor([len(hits) for hits in concept_hits], device=device)
    return counts >= threshold


def exact_concept_count_mask(concept_hits, count: int, device: torch.device):
    if concept_hits is None:
        raise ValueError("query-granularity loss requires per-query concept-family hits")
    if torch.is_tensor(concept_hits):
        counts = concept_hits.to(device).sum(dim=1)
    else:
        counts = torch.tensor([len(hits) for hits in concept_hits], device=device)
    return counts == int(count)


def teacher_topk_indices(teacher_scores: torch.Tensor, topk: int):
    n = teacher_scores.shape[0]
    if n <= 1:
        return None
    k = min(max(1, int(topk)), n - 1)
    eye = torch.eye(n, dtype=torch.bool, device=teacher_scores.device)
    return teacher_scores.detach().masked_fill(eye, -torch.inf).topk(k, dim=1).indices


def directional_topk_listwise_kd(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    topk: int,
    temperature: float,
):
    neg_idx = teacher_topk_indices(teacher_scores, topk)
    if neg_idx is None:
        return torch.zeros((), device=student_scores.device)
    n = student_scores.shape[0]
    pos_idx = torch.arange(n, device=student_scores.device).unsqueeze(1)
    selected = torch.cat([pos_idx, neg_idx], dim=1)
    student_logits = student_scores.gather(1, selected) / max(float(temperature), 1e-6)
    teacher_logits = teacher_scores.detach().gather(1, selected) / max(float(temperature), 1e-6)
    return F.kl_div(
        F.log_softmax(student_logits, dim=1),
        F.softmax(teacher_logits, dim=1),
        reduction="batchmean",
    )


def caption_topk_listwise_kd_loss(
    student_scores,
    teacher_scores,
    concept_hits,
    min_concepts: int,
    topk: int,
    temperature: float,
):
    """Distill teacher rankings over the positive and teacher-selected hard negatives."""
    caption_mask = query_granularity_mask(concept_hits, min_concepts, student_scores.device)
    caption_idx = torch.nonzero(caption_mask, as_tuple=False).flatten()
    if caption_idx.numel() < 2:
        return torch.zeros((), device=student_scores.device), caption_idx.numel()
    student = student_scores.index_select(0, caption_idx).index_select(1, caption_idx)
    teacher = teacher_scores.index_select(0, caption_idx).index_select(1, caption_idx)
    loss = 0.5 * (
        directional_topk_listwise_kd(student, teacher, topk, temperature)
        + directional_topk_listwise_kd(student.t(), teacher.t(), topk, temperature)
    )
    return loss, caption_idx.numel()


def directional_pairwise_gap_kd(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    topk: int,
    temperature: float,
):
    neg_idx = teacher_topk_indices(teacher_scores, topk)
    if neg_idx is None:
        return torch.zeros((), device=student_scores.device)
    student_neg = student_scores.gather(1, neg_idx)
    teacher_neg = teacher_scores.detach().gather(1, neg_idx)
    student_gap = student_scores.diag().unsqueeze(1) - student_neg
    teacher_gap = teacher_scores.detach().diag().unsqueeze(1) - teacher_neg
    scale = max(float(temperature), 1e-6)
    return F.smooth_l1_loss(student_gap / scale, teacher_gap / scale) * scale


def caption_pairwise_gap_kd_loss(
    student_scores,
    teacher_scores,
    concept_hits,
    min_concepts: int,
    topk: int,
    temperature: float,
):
    """Match teacher positive-to-hard-negative score gaps for compositional captions."""
    caption_mask = query_granularity_mask(concept_hits, min_concepts, student_scores.device)
    caption_idx = torch.nonzero(caption_mask, as_tuple=False).flatten()
    if caption_idx.numel() < 2:
        return torch.zeros((), device=student_scores.device), caption_idx.numel()
    student = student_scores.index_select(0, caption_idx).index_select(1, caption_idx)
    teacher = teacher_scores.index_select(0, caption_idx).index_select(1, caption_idx)
    loss = 0.5 * (
        directional_pairwise_gap_kd(student, teacher, topk, temperature)
        + directional_pairwise_gap_kd(student.t(), teacher.t(), topk, temperature)
    )
    return loss, caption_idx.numel()


def directional_teacher_hard_negative_contrastive(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    topk: int,
    temperature: float,
):
    neg_idx = teacher_topk_indices(teacher_scores, topk)
    if neg_idx is None:
        return torch.zeros((), device=student_scores.device)
    student_neg = student_scores.gather(1, neg_idx)
    logits = torch.cat([student_scores.diag().unsqueeze(1), student_neg], dim=1)
    labels = torch.zeros(student_scores.shape[0], dtype=torch.long, device=student_scores.device)
    return F.cross_entropy(logits / max(float(temperature), 1e-6), labels)


def caption_teacher_hard_negative_loss(
    student_scores,
    teacher_scores,
    concept_hits,
    min_concepts: int,
    topk: int,
    temperature: float,
):
    """Train on teacher-selected caption hard negatives without using teacher scores at inference."""
    caption_mask = query_granularity_mask(concept_hits, min_concepts, student_scores.device)
    caption_idx = torch.nonzero(caption_mask, as_tuple=False).flatten()
    if caption_idx.numel() < 2:
        return torch.zeros((), device=student_scores.device), caption_idx.numel()
    student = student_scores.index_select(0, caption_idx).index_select(1, caption_idx)
    teacher = teacher_scores.index_select(0, caption_idx).index_select(1, caption_idx)
    loss = 0.5 * (
        directional_teacher_hard_negative_contrastive(student, teacher, topk, temperature)
        + directional_teacher_hard_negative_contrastive(student.t(), teacher.t(), topk, temperature)
    )
    return loss, caption_idx.numel()


def atomic_score_preservation_loss(
    student_scores,
    reference_scores,
    concept_hits,
    temperature: float,
):
    """Preserve the frozen main model's bidirectional score geometry on one-family queries."""
    atomic_mask = exact_concept_count_mask(concept_hits, 1, student_scores.device)
    atomic_idx = torch.nonzero(atomic_mask, as_tuple=False).flatten()
    if atomic_idx.numel() < 2:
        return torch.zeros((), device=student_scores.device), atomic_idx.numel()
    student = student_scores.index_select(0, atomic_idx).index_select(1, atomic_idx)
    reference = reference_scores.detach().index_select(0, atomic_idx).index_select(1, atomic_idx)
    scale = max(float(temperature), 1e-6)
    student_row = student - student.mean(dim=1, keepdim=True)
    reference_row = reference - reference.mean(dim=1, keepdim=True)
    student_col = student - student.mean(dim=0, keepdim=True)
    reference_col = reference - reference.mean(dim=0, keepdim=True)
    loss = 0.5 * (
        F.smooth_l1_loss(student_row / scale, reference_row / scale)
        + F.smooth_l1_loss(student_col / scale, reference_col / scale)
    ) * scale
    return loss, atomic_idx.numel()


def is_main_process() -> bool:
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def average_gradients(model) -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    world_size = dist.get_world_size()
    for param in model.parameters():
        if param.grad is None:
            continue
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
        param.grad.div_(world_size)


class StaticPrototypeAdapterMatcher(PrototypeMatcher):
    def __init__(
        self,
        dim: int,
        num_prototypes: int,
        proto_temperature: float = 0.07,
        route_topk: int = 0,
        q_gate_scale: float = 0.0,
        q_gate_margin: float = 0.0,
        q_gate_mode: str = "add",
        adapter_gamma: float = 0.25,
        adapter_hidden_mult: float = 0.5,
    ):
        super().__init__(dim, num_prototypes, proto_temperature, route_topk, q_gate_scale, q_gate_margin, q_gate_mode)
        hidden = max(16, int(dim * adapter_hidden_mult))
        self.adapter_gamma = adapter_gamma
        self.proto_adapter = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, dim),
        )

    def adapted_prototypes(self):
        base = F.normalize(self.prototypes, dim=-1)
        delta = self.proto_adapter(base)
        return F.normalize(base + float(self.adapter_gamma) * delta, dim=-1)

    def forward(self, patch_features: torch.Tensor, text_features: torch.Tensor):
        patches = F.normalize(patch_features, dim=-1)
        protos = self.adapted_prototypes()
        texts = F.normalize(text_features, dim=-1)

        sim = torch.einsum("bnd,md->bnm", patches, protos)
        beta = F.softmax(sim.transpose(1, 2) / self.proto_temperature, dim=-1)
        evidence = torch.einsum("bmn,bnd->bmd", beta, patches)
        evidence = F.normalize(evidence, dim=-1)

        q = torch.einsum("bmd,td->btm", evidence, texts) * self.logit_scale.exp().clamp(max=100)
        q_raw = sim.max(dim=1).values
        q = apply_route_constraints(self, q, q_raw)
        weights = sparsemax(q, dim=-1)
        composed = torch.einsum("btm,bmd->btd", weights, evidence)
        composed = F.normalize(composed, dim=-1)
        scores = torch.einsum("btd,td->bt", composed, texts)
        reasoning_maps = torch.einsum("btm,bmn->btn", weights, beta)
        reasoning_maps = reasoning_maps / reasoning_maps.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return scores, weights, reasoning_maps, beta, sim


class TextConditionedPrototypeAdapterMatcher(PrototypeMatcher):
    def __init__(
        self,
        dim: int,
        num_prototypes: int,
        proto_temperature: float = 0.07,
        route_topk: int = 0,
        q_gate_scale: float = 0.0,
        q_gate_margin: float = 0.0,
        q_gate_mode: str = "add",
        adapter_gamma: float = 0.10,
        adapter_hidden_mult: float = 0.25,
    ):
        super().__init__(dim, num_prototypes, proto_temperature, route_topk, q_gate_scale, q_gate_margin, q_gate_mode)
        hidden = max(16, int(dim * adapter_hidden_mult))
        self.adapter_gamma = adapter_gamma
        self.text_proto_adapter = torch.nn.Sequential(
            torch.nn.Linear(dim * 2, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, dim),
        )

    def adapted_prototypes_for_text(self, text_features: torch.Tensor):
        base = F.normalize(self.prototypes, dim=-1)
        text = F.normalize(text_features, dim=-1)
        pair = torch.cat(
            [
                base.unsqueeze(0).expand(text.shape[0], -1, -1),
                text[:, None, :].expand(-1, base.shape[0], -1),
            ],
            dim=-1,
        )
        delta = self.text_proto_adapter(pair)
        return F.normalize(base.unsqueeze(0) + float(self.adapter_gamma) * delta, dim=-1)

    def forward(self, patch_features: torch.Tensor, text_features: torch.Tensor):
        patches = F.normalize(patch_features, dim=-1)
        texts = F.normalize(text_features, dim=-1)
        protos_t = self.adapted_prototypes_for_text(texts)
        rows = []
        weights_rows = []
        reasoning_rows = []
        beta_rows = []
        sim_rows = []
        for start in range(0, texts.shape[0], 1):
            protos = protos_t[start]
            sim = torch.einsum("bnd,md->bnm", patches, protos)
            beta = F.softmax(sim.transpose(1, 2) / self.proto_temperature, dim=-1)
            evidence = torch.einsum("bmn,bnd->bmd", beta, patches)
            evidence = F.normalize(evidence, dim=-1)
            q = torch.einsum("bmd,d->bm", evidence, texts[start]) * self.logit_scale.exp().clamp(max=100)
            q_raw = sim.max(dim=1).values
            q = apply_route_constraints(self, q[:, None, :], q_raw).squeeze(1)
            weights = sparsemax(q, dim=-1)
            composed = torch.einsum("bm,bmd->bd", weights, evidence)
            score = (F.normalize(composed, dim=-1) * texts[start]).sum(-1)
            reasoning = torch.einsum("bm,bmn->bn", weights, beta)
            reasoning = reasoning / reasoning.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            rows.append(score)
            weights_rows.append(weights)
            reasoning_rows.append(reasoning)
            beta_rows.append(beta)
            sim_rows.append(sim)
        scores = torch.stack(rows, dim=1)
        weights = torch.stack(weights_rows, dim=1)
        reasoning_maps = torch.stack(reasoning_rows, dim=1)
        if patch_features.shape[0] == text_features.shape[0]:
            beta = torch.stack([beta_rows[i][i] for i in range(text_features.shape[0])], dim=0)
            sim = torch.stack([sim_rows[i][i] for i in range(text_features.shape[0])], dim=0)
        else:
            beta = beta_rows[0]
            sim = sim_rows[0]
        return scores, weights, reasoning_maps, beta, sim


def read_manifest_rows(path: Path, max_images: int):
    rows = load_manifest(path, max_images)
    for i, row in enumerate(rows):
        row["row_id"] = i
    return rows


def split_rows(rows, train_frac: float, seed: int):
    rng = random.Random(seed)
    ids = list(range(len(rows)))
    rng.shuffle(ids)
    n_train = max(1, int(len(ids) * train_frac))
    train_ids = set(ids[:n_train])
    train = [row for i, row in enumerate(rows) if i in train_ids]
    test = [row for i, row in enumerate(rows) if i not in train_ids]
    return train, test


def shard_paths(feature_dir: Path, split: str):
    return sorted((feature_dir / split).glob("features_*.pt"))


def load_feature_shard(path: Path, *, mmap: bool = True):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)


def feature_shard_complete(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024 * 1024:
        return False
    try:
        data = load_feature_shard(path)
        return bool(len(data.get("queries", [])) > 0 and "patch_features" in data and "text_features" in data)
    except Exception:
        return False


def query_patch_features(data, idx):
    patch_features = data["patch_features"]
    if patch_features.shape[0] == len(data["queries"]):
        return patch_features[idx]
    image_ids = data.get("image_ids")
    if image_ids is None:
        raise RuntimeError("Compact feature shard requires image_ids for query-to-image lookup.")
    return patch_features[image_ids[idx].long()]


def query_teacher_image_features(data, idx):
    teacher_images = data.get("teacher_image_features")
    if teacher_images is None:
        return None
    if teacher_images.shape[0] == len(data["queries"]):
        return teacher_images[idx]
    image_ids = data.get("image_ids")
    if image_ids is None:
        raise RuntimeError("Compact teacher image features require image_ids.")
    return teacher_images[image_ids[idx].long()]


def extract_sharded_features(args, device):
    feature_dir = args.feature_dir
    done = feature_dir / "manifest.json"
    existing_train = shard_paths(feature_dir, "train")
    existing_test = shard_paths(feature_dir, "test")
    if done.exists() and existing_train and existing_test and not args.force_extract:
        return

    rows = read_manifest_rows(args.manifest, args.max_images)
    train_rows, test_rows = split_rows(rows, args.train_frac, args.seed)
    itemizedclip, preprocess, tokenizer = load_itemizedclip(args.checkpoint, device)
    feature_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "manifest": str(args.manifest),
        "max_images": args.max_images,
        "num_rows": len(rows),
        "num_train_rows": len(train_rows),
        "num_test_rows": len(test_rows),
        "train_frac": args.train_frac,
        "seed": args.seed,
        "shard_image_count": args.extract_shard_images,
    }
    for split, split_rows_ in [("train", train_rows), ("test", test_rows)]:
        out_dir = feature_dir / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for start in tqdm(range(0, len(split_rows_), args.extract_shard_images), desc=f"extract {split} shards"):
            shard_id = start // args.extract_shard_images
            out = out_dir / f"features_{shard_id:05d}.pt"
            if feature_shard_complete(out) and not args.force_extract:
                continue
            if out.exists():
                out.unlink()
            chunk = split_rows_[start : start + args.extract_shard_images]
            data = extract_features(
                itemizedclip,
                preprocess,
                tokenizer,
                chunk,
                device,
                include_text_tokens=bool(getattr(args, "include_text_tokens", False)),
            )
            data["source_row_ids"] = torch.tensor([row["row_id"] for row in chunk], dtype=torch.long)
            tmp = out.with_suffix(out.suffix + ".tmp")
            torch.save(data, tmp)
            tmp.replace(out)
    done.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def sample_projection(shards, args, device):
    patch_output = None
    teacher_output = None
    random.shuffle(shards)
    total = 0
    for path in shards:
        data = load_feature_shard(path)
        n = len(data["queries"])
        take = min(n, max(args.projection_sample - total, 0))
        if take <= 0:
            break
        idx = torch.randperm(n)[:take]
        for chunk_idx in idx.split(512):
            patch_chunk = region_pool_features(query_patch_features(data, chunk_idx), args.region_size)
            teacher_chunk = region_pool_maps(data["teacher_attn"][chunk_idx], args.region_size)
            if patch_output is None:
                patch_output = torch.empty(
                    (args.projection_sample, *patch_chunk.shape[1:]),
                    dtype=patch_chunk.dtype,
                )
                teacher_output = torch.empty(
                    (args.projection_sample, *teacher_chunk.shape[1:]),
                    dtype=teacher_chunk.dtype,
                )
            end = total + patch_chunk.shape[0]
            patch_output[total:end].copy_(patch_chunk)
            teacher_output[total:end].copy_(teacher_chunk)
            total = end
    if patch_output is None or teacher_output is None:
        raise RuntimeError("No feature rows available for prototype projection")
    return patch_output[:total], teacher_output[:total]


def load_random_batch(shards, batch_size, region_size, device):
    path = random.choice(shards)
    data = load_feature_shard(path)
    n = len(data["queries"])
    idx = torch.randperm(n)[: min(batch_size, n)]
    patch = region_pool_features(query_patch_features(data, idx).to(device), region_size)
    text = data["text_features"][idx].to(device)
    teacher = region_pool_maps(data["teacher_attn"][idx].to(device), region_size)
    return patch, text, teacher


@torch.inference_mode()
def teacher_scores_batch_fast(itemizedclip, patch_batch, text_batch):
    text_batch = F.normalize(text_batch, dim=-1)
    visual = itemizedclip.visual_proj(
        text_batch.unsqueeze(0).expand(patch_batch.shape[0], -1, -1),
        patch_batch,
        patch_batch,
        output_attn_weights=False,
        average_attn_weights=True,
    )
    if isinstance(visual, tuple):
        visual = visual[0]
    visual = F.normalize(visual, dim=-1)
    return torch.einsum("btd,td->bt", visual, text_batch)


@torch.inference_mode()
def teacher_positive_features_batch_fast(itemizedclip, patch_batch, text_batch):
    """Return the frozen teacher's query-conditioned visual feature for each positive pair."""
    texts = F.normalize(text_batch, dim=-1)
    visual = itemizedclip.visual_proj(
        texts.unsqueeze(1),
        patch_batch,
        patch_batch,
        output_attn_weights=False,
        average_attn_weights=True,
    )
    if isinstance(visual, tuple):
        visual = visual[0]
    return F.normalize(visual.squeeze(1), dim=-1)


@torch.inference_mode()
def teacher_scores_batch_fast_chunked(itemizedclip, patch_batch, text_batch, chunk_size: int):
    if chunk_size <= 0 or chunk_size >= text_batch.shape[0]:
        return teacher_scores_batch_fast(itemizedclip, patch_batch, text_batch)
    rows = []
    text_batch = F.normalize(text_batch, dim=-1)
    for start in range(0, text_batch.shape[0], chunk_size):
        text_chunk = text_batch[start : start + chunk_size]
        visual = itemizedclip.visual_proj(
            text_chunk.unsqueeze(0).expand(patch_batch.shape[0], -1, -1),
            patch_batch,
            patch_batch,
            output_attn_weights=False,
            average_attn_weights=True,
        )
        if isinstance(visual, tuple):
            visual = visual[0]
        visual = F.normalize(visual, dim=-1)
        rows.append(torch.einsum("btd,td->bt", visual, text_chunk))
    return torch.cat(rows, dim=1)


@torch.inference_mode()
def teacher_scores_cached_global(teacher_image_batch, text_batch):
    if teacher_image_batch is None:
        raise RuntimeError("kd_score_source=cached_global requires teacher_image_features in each shard.")
    images = F.normalize(teacher_image_batch, dim=-1)
    texts = F.normalize(text_batch, dim=-1)
    return images @ texts.t()


def apply_route_constraints(model, q, q_raw):
    q_gate_scale = float(getattr(model, "q_gate_scale", 0.0) or 0.0)
    q_gate_margin = float(getattr(model, "q_gate_margin", 0.0) or 0.0)
    q_gate_mode = getattr(model, "q_gate_mode", "add")
    if q_gate_scale > 0:
        if q_gate_mode == "hard":
            q = q.masked_fill(q_raw[:, None, :] < q_gate_margin, -1e4)
        elif q_gate_mode == "soft":
            q = q + q_gate_scale * F.logsigmoid((q_raw[:, None, :] - q_gate_margin) / 0.01)
        else:
            q = q + q_gate_scale * (q_raw[:, None, :] - q_gate_margin)
    route_topk = int(getattr(model, "route_topk", 0) or 0)
    if 0 < route_topk < q.shape[-1]:
        top_idx = torch.topk(q, k=route_topk, dim=-1).indices
        sparse_q = torch.full_like(q, -1e4)
        q = sparse_q.scatter(-1, top_idx, q.gather(-1, top_idx))
    return q


def normalize_route_logits(model, q):
    if getattr(model, "route_normalizer", "sparsemax") == "softmax":
        return F.softmax(q, dim=-1)
    if getattr(model, "route_normalizer", "sparsemax") == "evidence_positive":
        valid = (q > -1e3).to(q.dtype)
        weights = F.relu(q) * valid
        fallback = valid / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        denom = weights.sum(dim=-1, keepdim=True)
        return torch.where(denom > 1e-8, weights / denom.clamp_min(1e-8), fallback)
    if getattr(model, "route_normalizer", "sparsemax") == "positive":
        if hasattr(model, "proto_positive_weight_logits"):
            pos = F.softplus(model.proto_positive_weight_logits).view(*([1] * (q.dim() - 1)), -1)
        else:
            pos = torch.ones(*([1] * (q.dim() - 1)), q.shape[-1], device=q.device, dtype=q.dtype)
        weights = pos * (q > -1e3).to(q.dtype)
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return sparsemax(q, dim=-1)


def positive_evidence_scores(model, evidence, texts, allowed_mask):
    if hasattr(model, "proto_positive_weight_logits"):
        proto_w = F.softplus(model.proto_positive_weight_logits).to(evidence.device)
    else:
        proto_w = torch.ones(evidence.shape[1], device=evidence.device, dtype=evidence.dtype)
    raw = torch.einsum("bmd,td->btm", evidence, texts)
    if allowed_mask is None:
        allowed = torch.ones(texts.shape[0], evidence.shape[1], device=evidence.device, dtype=evidence.dtype)
    else:
        allowed = allowed_mask.to(device=evidence.device, dtype=evidence.dtype)
    weights = proto_w.view(1, 1, -1) * allowed.unsqueeze(0)
    denom = weights.sum(dim=-1).clamp_min(1e-8)
    return (weights * raw).sum(dim=-1) / denom


def positive_contribution_maps(model, evidence, texts, beta, allowed_mask):
    if hasattr(model, "proto_positive_weight_logits"):
        proto_w = F.softplus(model.proto_positive_weight_logits).to(evidence.device)
    else:
        proto_w = torch.ones(evidence.shape[1], device=evidence.device, dtype=evidence.dtype)
    if allowed_mask is None:
        allowed = torch.ones(evidence.shape[0], evidence.shape[1], device=evidence.device, dtype=evidence.dtype)
    else:
        allowed = allowed_mask.to(device=evidence.device, dtype=evidence.dtype)
    weights = proto_w.view(1, -1) * allowed
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    compatibility = torch.einsum("bmd,bd->bm", evidence, F.normalize(texts, dim=-1))
    signed = torch.einsum("bm,bmn->bn", weights * compatibility, beta)
    positive = F.relu(signed)
    denom = positive.sum(dim=-1, keepdim=True)
    routing = torch.einsum("bm,bmn->bn", weights, beta)
    routing = routing / routing.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.where(denom > 1e-8, positive / denom.clamp_min(1e-8), routing)


def normalize_token_proto_route(model, logits, valid_mask):
    logits = logits.masked_fill(~valid_mask, -1e4)
    bsz, txt_count, token_count, proto_count = logits.shape
    flat_logits = logits.reshape(bsz, txt_count, token_count * proto_count)
    flat_valid = valid_mask.reshape(valid_mask.shape[0], txt_count, token_count * proto_count)
    if flat_valid.shape[0] == 1:
        flat_valid = flat_valid.expand(bsz, -1, -1)
    normalizer = getattr(model, "route_normalizer", "sparsemax")
    if normalizer == "softmax":
        weights = F.softmax(flat_logits, dim=-1) * flat_valid.to(flat_logits.dtype)
    elif normalizer in {"positive", "evidence_positive"}:
        weights = F.relu(flat_logits) * flat_valid.to(flat_logits.dtype)
        fallback = flat_valid.to(flat_logits.dtype) / flat_valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        weights = torch.where(weights.sum(dim=-1, keepdim=True) > 1e-8, weights, fallback)
    else:
        weights = sparsemax(flat_logits, dim=-1) * flat_valid.to(flat_logits.dtype)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return weights.reshape(bsz, txt_count, token_count, proto_count)


def token_family_score_chunk(
    model,
    evidence,
    beta,
    text_tokens,
    text_token_mask,
    allowed_mask,
    family_mask_mode: str = "hard",
    soft_family_mask_penalty: float = 2.0,
):
    tokens = F.normalize(text_tokens, dim=-1)
    token_mask = text_token_mask.bool()
    if allowed_mask is None:
        allowed = torch.ones(tokens.shape[0], evidence.shape[1], device=tokens.device, dtype=torch.bool)
    else:
        allowed = allowed_mask.to(device=tokens.device).bool()
    cos = torch.einsum("bmd,tld->btlm", evidence, tokens)
    logits = cos * model.logit_scale.exp().clamp(max=100)
    valid = token_mask[:, :, None] & allowed[:, None, :]
    valid = valid.unsqueeze(0)
    if family_mask_mode == "soft":
        logits = logits - (~valid).to(logits.dtype) * float(soft_family_mask_penalty)
        valid = token_mask[:, :, None].unsqueeze(0).expand_as(logits)
    weights = normalize_token_proto_route(model, logits, valid)
    scores = (weights * cos).sum(dim=(2, 3))
    proto_weights = weights.sum(dim=2)
    reasoning_maps = torch.einsum("btm,bmn->btn", proto_weights, beta)
    reasoning_maps = reasoning_maps / reasoning_maps.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return scores, proto_weights, reasoning_maps


def apply_allowed_mask(q, allowed_mask, mode: str = "hard", penalty: float = 2.0):
    if allowed_mask is None:
        return q
    if allowed_mask.dim() == 2 and q.dim() == 3:
        allowed_mask = allowed_mask.unsqueeze(0)
    disallowed = ~allowed_mask.bool()
    if mode == "soft":
        return q - disallowed.to(dtype=q.dtype) * float(penalty)
    return q.masked_fill(disallowed, -1e4)


def family_allowed_mask_for_queries(queries, compiled_patterns, specs, residual_spec, num_prototypes, device):
    concept_hits = concept_multihot_for_queries(queries, compiled_patterns)
    concept_to_spec = {int(spec["concept_id"]): spec for spec in specs}
    rows = []
    for hits in concept_hits:
        mask = torch.zeros(num_prototypes, dtype=torch.bool, device=device)
        matched = False
        for hit in hits:
            spec = concept_to_spec.get(int(hit))
            if spec is None:
                continue
            mask[int(spec["start"]) : int(spec["end"])] = True
            matched = True
        if residual_spec is not None:
            mask[int(residual_spec["start"]) : int(residual_spec["end"])] = True
        elif not matched:
            mask[:] = True
        rows.append(mask)
    return torch.stack(rows, dim=0), concept_hits


def prototype_forward_scores_with_positive(
    model,
    patch_features,
    text_features,
    score_chunk_size: int,
    allowed_mask=None,
    family_mask_mode: str = "hard",
    soft_family_mask_penalty: float = 2.0,
    text_token_features=None,
    text_token_mask=None,
    text_score_mode: str = "pooled",
    object_cross_attn_mode: str = "query_attn",
    object_cross_attn_topk: int = 0,
    object_cross_attn_gamma: float = 0.5,
    spatial_map_mode: str = "routing",
):
    if isinstance(model, PIPStylePrototypeMatcher):
        return model(patch_features, text_features)
    if isinstance(model, TextConditionedPrototypeAdapterMatcher):
        patches = F.normalize(patch_features, dim=-1)
        texts = F.normalize(text_features, dim=-1)
        protos_pos = model.adapted_prototypes_for_text(texts)
        sim_pos = torch.einsum("bnd,bmd->bnm", patches, protos_pos)
        beta_pos = F.softmax(sim_pos.transpose(1, 2) / model.proto_temperature, dim=-1)
        evidence_pos = torch.einsum("bmn,bnd->bmd", beta_pos, patches)
        evidence_pos = F.normalize(evidence_pos, dim=-1)
        q_raw_pos = sim_pos.max(dim=1).values
        pos_q = torch.einsum("bmd,bd->bm", evidence_pos, texts) * model.logit_scale.exp().clamp(max=100)
        pos_allowed = allowed_mask if allowed_mask is None else allowed_mask.to(pos_q.device)
        pos_q = apply_allowed_mask(pos_q, pos_allowed, family_mask_mode, soft_family_mask_penalty)
        pos_q = apply_route_constraints(model, pos_q[:, None, :], q_raw_pos).squeeze(1)
        pos_q = apply_allowed_mask(pos_q, pos_allowed, family_mask_mode, soft_family_mask_penalty)
        pos_weights = normalize_route_logits(model, pos_q)
        pos_reasoning = torch.einsum("bm,bmn->bn", pos_weights, beta_pos)
        pos_reasoning = pos_reasoning / pos_reasoning.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        def score_one_text(text_one):
            protos = model.adapted_prototypes_for_text(text_one[None, :])[0]
            sim = torch.einsum("bnd,md->bnm", patches, protos)
            beta = F.softmax(sim.transpose(1, 2) / model.proto_temperature, dim=-1)
            evidence = torch.einsum("bmn,bnd->bmd", beta, patches)
            evidence = F.normalize(evidence, dim=-1)
            q_raw = sim.max(dim=1).values
            q = torch.einsum("bmd,d->bm", evidence, text_one) * model.logit_scale.exp().clamp(max=100)
            q = apply_route_constraints(model, q[:, None, :], q_raw).squeeze(1)
            weights = normalize_route_logits(model, q)
            composed = torch.einsum("bm,bmd->bd", weights, evidence)
            return (F.normalize(composed, dim=-1) * text_one).sum(-1)

        score_cols = []
        for start in range(0, texts.shape[0], max(1, score_chunk_size if score_chunk_size > 0 else 1)):
            cols = []
            for text_one in texts[start : start + max(1, score_chunk_size if score_chunk_size > 0 else 1)]:
                if bool(getattr(model, "use_gradient_checkpointing", False)) and model.training:
                    cols.append(gradient_checkpoint(score_one_text, text_one, use_reentrant=False))
                else:
                    cols.append(score_one_text(text_one))
            score_cols.append(torch.stack(cols, dim=1))
        scores = torch.cat(score_cols, dim=1)
        return scores, pos_weights, pos_reasoning, beta_pos, sim_pos

    patches = F.normalize(patch_features, dim=-1)
    protos = model.adapted_prototypes() if isinstance(model, StaticPrototypeAdapterMatcher) else F.normalize(model.prototypes, dim=-1)
    texts = F.normalize(text_features, dim=-1)

    sim = torch.einsum("bnd,md->bnm", patches, protos)
    beta = F.softmax(sim.transpose(1, 2) / model.proto_temperature, dim=-1)
    evidence = torch.einsum("bmn,bnd->bmd", beta, patches)
    evidence = F.normalize(evidence, dim=-1)
    if hasattr(model, "enhance_evidence"):
        evidence = model.enhance_evidence(patches, protos, evidence)
    q_raw = sim.max(dim=1).values

    if text_score_mode == "token_family":
        if text_token_features is None or text_token_mask is None:
            raise RuntimeError("text_score_mode=token_family requires text_token_features and text_token_mask.")
        pos_scores, pos_weights_full, pos_reasoning_full = token_family_score_chunk(
            model,
            evidence,
            beta,
            text_token_features,
            text_token_mask,
            allowed_mask,
            family_mask_mode,
            soft_family_mask_penalty,
        )
        diag = torch.arange(patch_features.shape[0], device=patch_features.device)
        pos_weights = pos_weights_full[diag, diag]
        pos_reasoning = pos_reasoning_full[diag, diag]
        chunks = []
        chunk_size = score_chunk_size if score_chunk_size > 0 else text_token_features.shape[0]
        for start in range(0, text_token_features.shape[0], chunk_size):
            token_chunk = text_token_features[start : start + chunk_size]
            mask_chunk = text_token_mask[start : start + chunk_size]
            allowed_chunk = None if allowed_mask is None else allowed_mask[start : start + chunk_size].to(text_token_features.device)

            def score_token_chunk(evidence_tensor, beta_tensor, token_tensor, token_mask_tensor, allowed_chunk_tensor):
                scores_chunk, _weights_chunk, _maps_chunk = token_family_score_chunk(
                    model,
                    evidence_tensor,
                    beta_tensor,
                    token_tensor,
                    token_mask_tensor,
                    allowed_chunk_tensor,
                    family_mask_mode,
                    soft_family_mask_penalty,
                )
                return scores_chunk

            if bool(getattr(model, "use_gradient_checkpointing", False)) and model.training:
                chunks.append(
                    gradient_checkpoint(
                        score_token_chunk,
                        evidence,
                        beta,
                        token_chunk,
                        mask_chunk,
                        allowed_chunk,
                        use_reentrant=False,
                    )
                )
            else:
                chunks.append(score_token_chunk(evidence, beta, token_chunk, mask_chunk, allowed_chunk))
        scores = torch.cat(chunks, dim=1)
        return scores, pos_weights, pos_reasoning, beta, sim

    if hasattr(model, "positive_route_logits_from_evidence"):
        pos_q = model.positive_route_logits_from_evidence(evidence, texts)
    else:
        pos_q = torch.einsum("bmd,bd->bm", evidence, texts) * model.logit_scale.exp().clamp(max=100)
    pos_allowed = allowed_mask if allowed_mask is None else allowed_mask.to(pos_q.device)
    pos_q = apply_allowed_mask(pos_q, pos_allowed, family_mask_mode, soft_family_mask_penalty)
    pos_q = apply_route_constraints(model, pos_q[:, None, :], q_raw).squeeze(1)
    pos_q = apply_allowed_mask(pos_q, pos_allowed, family_mask_mode, soft_family_mask_penalty)
    pos_weights = normalize_route_logits(model, pos_q)
    if spatial_map_mode == "additive_positive":
        pos_reasoning = positive_contribution_maps(model, evidence, texts, beta, pos_allowed)
    else:
        pos_reasoning = torch.einsum("bm,bmn->bn", pos_weights, beta)
        pos_reasoning = pos_reasoning / pos_reasoning.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def object_cross_attention_scores(evidence_tensor, beta_tensor, text_chunk_tensor, q_raw_tensor, allowed_chunk_tensor):
        if hasattr(model, "route_logits_from_evidence"):
            q = model.route_logits_from_evidence(evidence_tensor, text_chunk_tensor)
        else:
            q = torch.einsum("bmd,td->btm", evidence_tensor, text_chunk_tensor) * model.logit_scale.exp().clamp(max=100)
        q = apply_allowed_mask(q, allowed_chunk_tensor, family_mask_mode, soft_family_mask_penalty)
        q = apply_route_constraints(model, q, q_raw_tensor)
        q = apply_allowed_mask(q, allowed_chunk_tensor, family_mask_mode, soft_family_mask_penalty)
        if object_cross_attn_topk > 0 and object_cross_attn_topk < q.shape[-1]:
            top_idx = torch.topk(q, k=object_cross_attn_topk, dim=-1).indices
            top_mask = torch.zeros_like(q, dtype=torch.bool).scatter(-1, top_idx, True)
            q = q.masked_fill(~top_mask, -1e4)
        base_weights = normalize_route_logits(model, q)
        mode = object_cross_attn_mode
        if mode == "query_attn":
            cross_weights = F.softmax(q, dim=-1)
            composed = torch.einsum("btm,bmd->btd", cross_weights, evidence_tensor)
        elif mode == "query_attn_positive":
            cross_weights = F.softplus(q)
            if allowed_chunk_tensor is not None:
                cross_weights = cross_weights * allowed_chunk_tensor.bool().to(cross_weights.dtype)[None, :, :]
            cross_weights = cross_weights / cross_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            composed = torch.einsum("btm,bmd->btd", cross_weights, evidence_tensor)
        elif mode == "self_attn":
            proto_context = torch.einsum("bmd,bkd->bmk", evidence_tensor, evidence_tensor) / np.sqrt(evidence_tensor.shape[-1])
            proto_context = F.softmax(proto_context, dim=-1)
            refined = torch.einsum("bmk,bkd->bmd", proto_context, evidence_tensor)
            refined = F.normalize(evidence_tensor + object_cross_attn_gamma * refined, dim=-1)
            composed = torch.einsum("btm,bmd->btd", base_weights, refined)
        elif mode == "gated_residual":
            query_comp = torch.einsum("btm,bmd->btd", F.softmax(q, dim=-1), evidence_tensor)
            base_comp = torch.einsum("btm,bmd->btd", base_weights, evidence_tensor)
            gate = torch.sigmoid((base_comp * text_chunk_tensor[None, :, :]).sum(-1, keepdim=True) * object_cross_attn_gamma)
            composed = gate * query_comp + (1.0 - gate) * base_comp
        elif mode == "beta_cross":
            cross_weights = F.softmax(q, dim=-1)
            cross_map = torch.einsum("btm,bmn->btn", cross_weights, beta_tensor)
            composed = torch.einsum("btn,bnd->btd", cross_map, patches)
        else:
            raise ValueError(f"Unknown object_cross_attn_mode: {mode}")
        composed = F.normalize(composed, dim=-1)
        return torch.einsum("btd,td->bt", composed, text_chunk_tensor)

    def score_text_chunk(evidence_tensor, beta_tensor, text_chunk_tensor, q_raw_tensor, allowed_chunk_tensor):
        if text_score_mode == "object_crossattn":
            return object_cross_attention_scores(
                evidence_tensor,
                beta_tensor,
                text_chunk_tensor,
                q_raw_tensor,
                allowed_chunk_tensor,
            )
        if getattr(model, "route_normalizer", "sparsemax") == "positive":
            return positive_evidence_scores(model, evidence_tensor, text_chunk_tensor, allowed_chunk_tensor)
        if hasattr(model, "route_logits_from_evidence"):
            q = model.route_logits_from_evidence(evidence_tensor, text_chunk_tensor)
        else:
            q = torch.einsum("bmd,td->btm", evidence_tensor, text_chunk_tensor) * model.logit_scale.exp().clamp(max=100)
        q = apply_allowed_mask(q, allowed_chunk_tensor, family_mask_mode, soft_family_mask_penalty)
        q = apply_route_constraints(model, q, q_raw_tensor)
        q = apply_allowed_mask(q, allowed_chunk_tensor, family_mask_mode, soft_family_mask_penalty)
        weights = normalize_route_logits(model, q)
        composed = torch.einsum("btm,bmd->btd", weights, evidence_tensor)
        composed = F.normalize(composed, dim=-1)
        return torch.einsum("btd,td->bt", composed, text_chunk_tensor)

    chunks = []
    chunk_size = score_chunk_size if score_chunk_size > 0 else texts.shape[0]
    for start in range(0, texts.shape[0], chunk_size):
        text_chunk = texts[start : start + chunk_size]
        allowed_chunk = None if allowed_mask is None else allowed_mask[start : start + chunk_size].to(texts.device)
        if bool(getattr(model, "use_gradient_checkpointing", False)) and model.training:
            chunks.append(
                gradient_checkpoint(
                    score_text_chunk,
                    evidence,
                    beta,
                    text_chunk,
                    q_raw,
                    allowed_chunk,
                    use_reentrant=False,
                )
            )
        else:
            chunks.append(score_text_chunk(evidence, beta, text_chunk, q_raw, allowed_chunk))
    scores = torch.cat(chunks, dim=1)
    return scores, pos_weights, pos_reasoning, beta, sim


def positive_composed_features(model, patch_features, beta, pos_weights):
    """Reconstruct the positive-pair ProtoLIP feature used by the additive scorer."""
    patches = F.normalize(patch_features, dim=-1)
    evidence = torch.einsum("bmn,bnd->bmd", beta, patches)
    evidence = F.normalize(evidence, dim=-1)
    if hasattr(model, "enhance_evidence"):
        if isinstance(model, StaticPrototypeAdapterMatcher):
            prototypes = model.adapted_prototypes()
        else:
            prototypes = F.normalize(model.prototypes, dim=-1)
        evidence = model.enhance_evidence(patches, prototypes, evidence)
    composed = torch.einsum("bm,bmd->bd", pos_weights, evidence)
    return F.normalize(composed, dim=-1)


def evidence_losses_from_positive(pos_weights, beta, sim, teacher, args):
    teacher = teacher / teacher.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    overlap = torch.einsum("bmn,bn->bm", beta, teacher).clamp_min(1e-8)
    active_overlap = -(pos_weights * overlap.log()).sum(-1).mean()

    low_k = max(1, int(round(teacher.shape[-1] * args.low_attention_frac)))
    low_idx = torch.topk(teacher, k=low_k, dim=-1, largest=False).indices
    low_mask = torch.zeros_like(teacher).scatter(1, low_idx, 1.0)
    low_mask = low_mask / low_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    low_excess = F.relu(sim - args.low_sim_margin).pow(2)
    low_penalty = (pos_weights * torch.einsum("bnm,bn->bm", low_excess, low_mask)).sum(-1).mean()

    high_k = max(1, int(round(teacher.shape[-1] * args.high_attention_frac)))
    high_idx = torch.topk(teacher, k=high_k, dim=-1, largest=True).indices
    high_mask = torch.zeros_like(teacher).scatter(1, high_idx, 1.0)
    high_mask = high_mask / high_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    high_sim = torch.einsum("bnm,bn->bm", sim, high_mask)
    high_pull = (pos_weights * (1.0 - high_sim).clamp_min(0.0)).sum(-1).mean()

    active_count = (pos_weights > 1e-3).sum(-1).float().mean()
    active_overlap_mean = (pos_weights * overlap).sum(-1).mean()
    low_sim_mean = (pos_weights * torch.einsum("bnm,bn->bm", sim, low_mask)).sum(-1).mean()
    return {
        "active_overlap": active_overlap,
        "low_suppression": low_penalty,
        "high_pull": high_pull,
        "active_count": active_count,
        "active_overlap_mean": active_overlap_mean,
        "low_sim_mean": low_sim_mean,
    }


class RandomShardBatchLoader:
    def __init__(self, shards, batch_size, region_size, device, batches_per_shard, require_text_tokens=False):
        self.shards = shards
        self.batch_size = batch_size
        self.region_size = region_size
        self.device = device
        self.batches_per_shard = max(1, batches_per_shard)
        self.require_text_tokens = require_text_tokens
        self.data = None
        self.remaining = 0

    def next(self):
        if self.data is None or self.remaining <= 0:
            # Training samples random rows repeatedly from the active shard.
            # Materializing it once avoids random page faults against the shared
            # filesystem on every batch; evaluation keeps the mmap path.
            self.data = load_feature_shard(random.choice(self.shards), mmap=False)
            self.remaining = self.batches_per_shard
        self.remaining -= 1
        n = len(self.data["queries"])
        idx = torch.randperm(n)[: min(self.batch_size, n)]
        patch = region_pool_features(query_patch_features(self.data, idx).to(self.device), self.region_size)
        text = self.data["text_features"][idx].to(self.device)
        text_tokens = None
        text_token_mask = None
        if "text_token_features" in self.data:
            text_tokens = self.data["text_token_features"][idx].to(device=self.device, dtype=torch.float32)
            text_token_mask = self.data["text_token_mask"][idx].to(self.device).bool()
        elif self.require_text_tokens:
            raise RuntimeError("text_score_mode=token_family requires feature shards with text_token_features.")
        teacher = region_pool_maps(self.data["teacher_attn"][idx].to(self.device), self.region_size)
        queries = [self.data["queries"][int(i)] for i in idx.tolist()]
        image_ids = self.data.get("image_ids")
        if image_ids is not None:
            image_ids = image_ids[idx].to(self.device)
        teacher_image = query_teacher_image_features(self.data, idx)
        if teacher_image is not None:
            teacher_image = teacher_image.to(self.device)
        return patch, text, text_tokens, text_token_mask, teacher, queries, image_ids, teacher_image


@torch.inference_mode()
def eval_shards(model, shards, args, device, max_pairs=0):
    compiled_concept_patterns = compile_concept_patterns(args.concept_patterns)
    concept_bank = concept_bank_specs(args.num_prototypes, compiled_concept_patterns, args.concept_bank_size)
    residual_bank = residual_bank_spec(args.num_prototypes, concept_bank, args.concept_residual_bank_size)
    ground_cos = []
    ground_l1 = []
    active_count = []
    effective_k = []
    active_q = []
    low_q_active = []
    used = torch.zeros(model.prototypes.shape[0])
    seen = 0
    for path in tqdm(shards, desc="eval shards"):
        data = load_feature_shard(path)
        n = len(data["queries"])
        if max_pairs and seen >= max_pairs:
            break
        if max_pairs:
            n = min(n, max_pairs - seen)
        for start in range(0, n, args.eval_batch_size):
            end = min(start + args.eval_batch_size, n)
            idx = torch.arange(start, end)
            patch = region_pool_features(query_patch_features(data, idx).to(device), args.region_size)
            text = data["text_features"][idx].to(device)
            text_tokens = None
            text_token_mask = None
            if args.text_score_mode == "token_family":
                if "text_token_features" not in data:
                    raise RuntimeError("text_score_mode=token_family requires feature shards with text_token_features.")
                text_tokens = data["text_token_features"][idx].to(device=device, dtype=torch.float32)
                text_token_mask = data["text_token_mask"][idx].to(device).bool()
            teacher = region_pool_maps(data["teacher_attn"][idx].to(device), args.region_size)
            queries = [data["queries"][int(i)] for i in idx.tolist()]
            if args.family_mask_mode in {"hard", "soft"}:
                allowed_mask, _concept_hits = family_allowed_mask_for_queries(
                    queries,
                    compiled_concept_patterns,
                    concept_bank,
                    residual_bank,
                    args.num_prototypes,
                    device,
                )
            else:
                allowed_mask = None
            _scores, pos, maps, _beta, sim = prototype_forward_scores_with_positive(
                model,
                patch,
                text,
                args.score_chunk_size,
                allowed_mask,
                args.family_mask_mode,
                args.soft_family_mask_penalty,
                text_tokens,
                text_token_mask,
                args.text_score_mode,
                args.object_cross_attn_mode,
                args.object_cross_attn_topk,
                args.object_cross_attn_gamma,
                args.spatial_map_mode,
            )
            raw_q = sim.max(dim=1).values
            active = pos > 1e-3
            ground_cos.append(F.cosine_similarity(maps, teacher, dim=-1).detach().cpu())
            ground_l1.append((maps - teacher).abs().sum(-1).detach().cpu())
            active_count.append(active.sum(-1).float().detach().cpu())
            effective_k.append(torch.exp(-(pos * pos.clamp_min(1e-8).log()).sum(-1)).detach().cpu())
            active_q.append((pos * raw_q).sum(-1).detach().cpu())
            low_q_active.append(
                (((active & (raw_q < args.q_margin)).float().sum(-1)
                  / active.float().sum(-1).clamp_min(1.0))).detach().cpu()
            )
            used += pos.detach().cpu().sum(0)
            seen += end - start
    return {
        "num_pairs_eval": int(seen),
        "ground_cos": float(torch.cat(ground_cos).mean().item()),
        "ground_l1": float(torch.cat(ground_l1).mean().item()),
        "active_count": float(torch.cat(active_count).mean().item()),
        "effective_k": float(torch.cat(effective_k).mean().item()),
        "active_q_mean": float(torch.cat(active_q).mean().item()),
        "low_q_active_rate": float(torch.cat(low_q_active).mean().item()),
        "used_prototypes": int((used > 0.01).sum().item()),
    }


def train(args, device):
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if args.family_mask_mode in {"hard", "soft"} and args.score_chunk_size <= 0:
        raise ValueError("Family masking requires --score-chunk-size > 0 so text-specific family masks can be applied.")
    train_shards = shard_paths(args.feature_dir, "train")
    test_shards = shard_paths(args.feature_dir, "test")
    if not train_shards or not test_shards:
        raise RuntimeError(f"No sharded features found under {args.feature_dir}")

    probe = load_feature_shard(train_shards[0])
    dim = probe["text_features"].shape[-1]
    common = {
        "proto_temperature": args.proto_temperature,
        "route_topk": args.route_topk,
        "q_gate_scale": args.q_gate_scale,
        "q_gate_margin": args.q_gate_margin,
        "q_gate_mode": args.q_gate_mode,
    }
    enhanced_common = {**common, "route_normalizer": args.route_normalizer}
    if args.model_type == "pip":
        model = PIPStylePrototypeMatcher(
            dim,
            args.num_prototypes,
            **common,
            presence_margin=args.presence_margin,
        ).to(device)
    elif args.model_type == "enhanced":
        enhanced_kwargs = {
            **enhanced_common,
            "evidence_enhance": args.evidence_enhance,
            "enhance_gamma": args.enhance_gamma,
            "enhance_hidden_mult": args.enhance_hidden_mult,
            "compact_evidence_modules": args.compact_evidence_modules,
            "anchored_residual_gate": args.anchored_residual_gate,
            "anchored_gate_hidden_mult": args.anchored_gate_hidden_mult,
        }
        supported = inspect.signature(EnhancedPrototypeMatcher.__init__).parameters
        enhanced_kwargs = {k: v for k, v in enhanced_kwargs.items() if k in supported}
        model = EnhancedPrototypeMatcher(dim, args.num_prototypes, **enhanced_kwargs).to(device)
    elif args.model_type == "static_proto_adapter":
        model = StaticPrototypeAdapterMatcher(
            dim,
            args.num_prototypes,
            **common,
            adapter_gamma=args.adapter_gamma,
            adapter_hidden_mult=args.adapter_hidden_mult,
        ).to(device)
    elif args.model_type == "text_proto_adapter":
        model = TextConditionedPrototypeAdapterMatcher(
            dim,
            args.num_prototypes,
            **common,
            adapter_gamma=args.adapter_gamma,
            adapter_hidden_mult=args.adapter_hidden_mult,
        ).to(device)
    else:
        model = PrototypeMatcher(dim, args.num_prototypes, **common).to(device)
    model.region_size = args.region_size
    model.use_gradient_checkpointing = bool(args.use_checkpoint)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    compiled_concept_patterns = compile_concept_patterns(args.concept_patterns)
    concept_bank = concept_bank_specs(args.num_prototypes, compiled_concept_patterns, args.concept_bank_size)
    residual_bank = residual_bank_spec(args.num_prototypes, concept_bank, args.concept_residual_bank_size)
    atomic_reference_model = None
    if args.atomic_preservation_weight > 0:
        if args.atomic_preservation_reference_checkpoint is None:
            raise ValueError("--atomic-preservation-reference-checkpoint is required when atomic preservation is enabled")
        from audit_natural_prototype_sae import load_prototype_model

        atomic_reference_model, atomic_reference_ckpt = load_prototype_model(
            args.atomic_preservation_reference_checkpoint,
            device,
        )
        if int(atomic_reference_ckpt["dim"]) != int(dim):
            raise ValueError(
                f"Atomic reference dimension {atomic_reference_ckpt['dim']} does not match training dimension {dim}"
            )
        atomic_reference_model.region_size = args.region_size
        atomic_reference_model.eval()
        for parameter in atomic_reference_model.parameters():
            parameter.requires_grad_(False)

    history = []
    start_step = 0
    checkpoint_path = args.output_dir / "strong_checkpoint.pt"
    history_path = args.output_dir / "history.json"
    summary_path = args.output_dir / "summary.json"
    can_extend_completed_run = False
    if checkpoint_path.exists() and history_path.exists() and summary_path.exists():
        saved_history = json.loads(history_path.read_text(encoding="utf-8"))
        can_extend_completed_run = bool(saved_history) and int(saved_history[-1]["step"]) + 1 < args.steps
        if can_extend_completed_run:
            completed_steps = int(saved_history[-1]["step"]) + 1
            archived_summary = args.output_dir / f"summary_step{completed_steps}.json"
            if not archived_summary.exists():
                summary_path.replace(archived_summary)
    if checkpoint_path.exists() and history_path.exists() and (not summary_path.exists() or can_extend_completed_run):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if checkpoint.get("num_prototypes") == args.num_prototypes and checkpoint.get("dim") == dim:
            model.load_state_dict(checkpoint["model_state"])
            if "optimizer_state" in checkpoint:
                opt.load_state_dict(checkpoint["optimizer_state"])
            history = json.loads(history_path.read_text(encoding="utf-8"))
            if history:
                start_step = int(history[-1]["step"]) + 1
                print(f"resuming from {checkpoint_path} at step {start_step}/{args.steps}", flush=True)
        else:
            print(f"ignoring incompatible checkpoint at {checkpoint_path}", flush=True)

    if args.project_init and start_step == 0:
        patch_proj, teacher_proj = sample_projection(train_shards, args, device)
        if args.evidence_projection:
            project_prototypes_to_teacher_evidence(model, patch_proj, teacher_proj, args, device)
        else:
            from validate_intrinsic_prototype_skeleton import project_prototypes_to_data

            project_prototypes_to_data(model, patch_proj.to(device), args.projection_topk)
        del patch_proj, teacher_proj
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    barrier()
    set_seed(args.seed + 10000 * rank)

    batch_loader = RandomShardBatchLoader(
        train_shards,
        args.batch_size,
        args.region_size,
        device,
        args.batches_per_shard,
        require_text_tokens=args.text_score_mode == "token_family",
    )
    for step in tqdm(
        range(start_step, args.steps),
        desc="train full sharded prototypes",
        disable=not is_main_process(),
    ):
        opt.zero_grad(set_to_none=True)
        grad_accum_steps = max(1, int(args.grad_accum_steps))
        metric_accum = defaultdict(float)
        for accum_idx in range(grad_accum_steps):
            patch, text, text_tokens, text_token_mask, teacher, queries, image_ids, teacher_image = batch_loader.next()
            concept_hits = None
            allowed_mask = None
            if args.family_mask_mode in {"hard", "soft"}:
                allowed_mask, concept_hits = family_allowed_mask_for_queries(
                    queries,
                    compiled_concept_patterns,
                    concept_bank,
                    residual_bank,
                    args.num_prototypes,
                    device,
                )
            if args.score_chunk_size > 0:
                scores, pos_weights, pos_reasoning, beta, sim = prototype_forward_scores_with_positive(
                    model,
                    patch,
                    text,
                    args.score_chunk_size,
                    allowed_mask,
                    args.family_mask_mode,
                    args.soft_family_mask_penalty,
                    text_tokens,
                    text_token_mask,
                    args.text_score_mode,
                    args.object_cross_attn_mode,
                    args.object_cross_attn_topk,
                    args.object_cross_attn_gamma,
                    args.spatial_map_mode,
                )
            else:
                scores, weights, reasoning, beta, sim = model(patch, text)
                pos = torch.arange(patch.shape[0], device=device)
                pos_weights = weights[pos, pos]
                pos_reasoning = reasoning[pos, pos]
            proto_scores = scores
            teacher_scores = None
            if (
                args.anchored_residual_gate
                or args.kd_weight > 0
                or args.score_blend_kd_weight > 0
                or args.caption_listwise_kd_weight > 0
                or args.caption_topk_listwise_kd_weight > 0
                or args.caption_pairwise_gap_kd_weight > 0
                or args.caption_teacher_hard_negative_weight > 0
                or args.progressive_soft_alignment_weight > 0
                or args.hycd_weight > 0
            ):
                if args.kd_score_source == "cached_global":
                    teacher_scores = teacher_scores_cached_global(teacher_image, text)
                else:
                    teacher_scores = teacher_scores_batch_fast_chunked(
                        args.itemizedclip_model, patch, text, args.teacher_score_chunk_size
                    )
            gate_diagnostics = None
            if args.anchored_residual_gate:
                scores, gate_diagnostics = model.anchored_final_scores(proto_scores, teacher_scores, text)
            loss_match = contrastive_loss(scores / args.score_temperature)
            if args.anchored_residual_gate and args.anchored_proto_aux_weight > 0:
                loss_proto_aux = contrastive_loss(proto_scores / args.score_temperature)
            else:
                loss_proto_aux = torch.zeros((), device=device)
            if args.clip_kd_feature_weight > 0:
                student_positive_features = positive_composed_features(model, patch, beta, pos_weights)
                teacher_positive_features = teacher_positive_features_batch_fast(
                    args.itemizedclip_model,
                    patch,
                    text,
                )
                loss_clip_kd_feature = clip_kd_feature_loss(
                    student_positive_features,
                    teacher_positive_features,
                )
            else:
                loss_clip_kd_feature = torch.zeros((), device=device)
            if args.progressive_soft_alignment_weight > 0:
                loss_progressive_soft_alignment, progressive_soft_fraction = progressive_soft_alignment_loss(
                    proto_scores / args.score_temperature,
                    teacher_scores / args.score_temperature,
                    args.progressive_soft_alignment_temperature,
                    step,
                    args.progressive_soft_alignment_start_step,
                    args.progressive_soft_alignment_end_step,
                )
            else:
                loss_progressive_soft_alignment = torch.zeros((), device=device)
                progressive_soft_fraction = 0.0
            if args.hycd_weight > 0:
                loss_hycd = bidirectional_soft_alignment_loss(
                    proto_scores / args.score_temperature,
                    teacher_scores / args.score_temperature,
                    args.hycd_temperature,
                    args.hycd_hard_label_alpha,
                )
            else:
                loss_hycd = torch.zeros((), device=device)
            loss_ground = F.kl_div(pos_reasoning.clamp_min(1e-8).log(), teacher, reduction="batchmean")
            ev = evidence_losses_from_positive(pos_weights, beta, sim, teacher, args)
            raw_q = sim.max(dim=1).values
            active_q = (pos_weights * raw_q).sum(-1)
            loss_q_margin = (pos_weights * F.relu(args.q_margin - raw_q).pow(2)).sum(-1).mean()
            loss_q_reward = -active_q.mean()
            entropy = -(pos_weights * pos_weights.clamp_min(1e-8).log()).sum(-1).mean()
            effective_k_batch = torch.exp(
                -(pos_weights * pos_weights.clamp_min(1e-8).log()).sum(-1)
            )
            loss_active_target = (effective_k_batch - args.active_target).pow(2).mean()
            loss_active_floor = F.relu(args.active_floor - effective_k_batch).pow(2).mean()
            mean_usage = pos_weights.mean(dim=0)
            balance = (mean_usage * mean_usage.clamp_min(1e-8).log()).sum() + np.log(mean_usage.numel())
            route_decorrelation = route_decorrelation_loss(pos_weights, text, args.route_decorrelation_threshold)
            if (
                args.concept_bank_weight > 0
                or args.concept_bank_balance_weight > 0
                or args.concept_residual_cap_weight > 0
                or args.concept_bank_coverage_weight > 0
                or args.concept_bank_count_weight > 0
                or args.family_separation_weight > 0
                or args.family_extent_weight > 0
                or args.family_nonhit_weight > 0
                or args.family_profile_weight > 0
                or args.family_shared_bg_item_weight > 0
                or args.family_cross_context_recurrence_weight > 0
                or args.family_area_cap_weight > 0
                or args.family_pair_overlap_weight > 0
            ):
                if concept_hits is None:
                    concept_hits = concept_multihot_for_queries(queries, compiled_concept_patterns)
                if any(
                    weight > 0
                    for weight in (
                        args.concept_bank_weight,
                        args.concept_bank_balance_weight,
                        args.concept_residual_cap_weight,
                        args.concept_bank_coverage_weight,
                        args.concept_bank_count_weight,
                    )
                ):
                    (
                        loss_concept_bank,
                        loss_concept_bank_balance,
                        loss_concept_residual_cap,
                        loss_concept_bank_coverage,
                        loss_concept_bank_count,
                        concept_bank_used,
                        concept_bank_allowed_mass,
                        concept_bank_min_hit_mass,
                        concept_bank_hit_count,
                        concept_bank_active_hit_count,
                    ) = concept_multi_allowed_bank_loss(
                        pos_weights,
                        concept_hits,
                        concept_bank,
                        residual_bank,
                        args.concept_family_min_count,
                        args.concept_residual_cap,
                        args.concept_bank_coverage_target,
                        args.concept_bank_count_target,
                        args.concept_bank_count_temperature,
                    )
                else:
                    loss_concept_bank = torch.zeros((), device=device)
                    loss_concept_bank_balance = torch.zeros((), device=device)
                    loss_concept_residual_cap = torch.zeros((), device=device)
                    loss_concept_bank_coverage = torch.zeros((), device=device)
                    loss_concept_bank_count = torch.zeros((), device=device)
                    concept_bank_used = torch.zeros((), device=device)
                    concept_bank_allowed_mass = torch.zeros((), device=device)
                    concept_bank_min_hit_mass = torch.zeros((), device=device)
                    concept_bank_hit_count = torch.zeros((), device=device)
                    concept_bank_active_hit_count = torch.zeros((), device=device)
                family_losses = concept_family_spatial_losses(
                    pos_weights,
                    beta,
                    concept_hits,
                    concept_bank,
                    args.family_separation_margin,
                    args.family_extent_target,
                    args.family_nonhit_margin,
                    args.concept_family_min_count,
                    args.family_shared_bg_item_threshold,
                    args.family_recurrence_core_fraction,
                    args.family_recurrence_target,
                    args.family_recurrence_min_contexts,
                    args.family_area_cap_target,
                    args.family_pair_overlap_mode,
                    args.family_pair_overlap_margin,
                    enabled_losses={
                        name
                        for name, weight in (
                            ("separation", args.family_separation_weight),
                            ("extent", args.family_extent_weight),
                            ("nonhit", args.family_nonhit_weight),
                            ("profile", args.family_profile_weight),
                            ("shared_bg_item", args.family_shared_bg_item_weight),
                            ("recurrence", args.family_cross_context_recurrence_weight),
                            ("area_cap", args.family_area_cap_weight),
                            ("pair_overlap", args.family_pair_overlap_weight),
                        )
                        if weight > 0
                    },
                )
            else:
                loss_concept_bank = torch.zeros((), device=device)
                loss_concept_bank_balance = torch.zeros((), device=device)
                loss_concept_residual_cap = torch.zeros((), device=device)
                loss_concept_bank_coverage = torch.zeros((), device=device)
                loss_concept_bank_count = torch.zeros((), device=device)
                concept_bank_used = torch.zeros((), device=device)
                concept_bank_allowed_mass = torch.zeros((), device=device)
                concept_bank_min_hit_mass = torch.zeros((), device=device)
                concept_bank_hit_count = torch.zeros((), device=device)
                concept_bank_active_hit_count = torch.zeros((), device=device)
                family_losses = {
                    "family_separation": torch.zeros((), device=device),
                    "family_extent": torch.zeros((), device=device),
                    "family_nonhit": torch.zeros((), device=device),
                    "family_profile": torch.zeros((), device=device),
                    "family_shared_bg_item": torch.zeros((), device=device),
                    "family_cross_context_recurrence": torch.zeros((), device=device),
                    "family_cross_context_score": torch.zeros((), device=device),
                    "family_area_cap": torch.zeros((), device=device),
                    "family_pair_overlap": torch.zeros((), device=device),
                }
            proto = F.normalize(model.prototypes, dim=-1)
            gram = proto @ proto.t()
            diversity = (gram - torch.eye(gram.shape[0], device=device)).pow(2).mean()
            top_vals = torch.topk(
                sim.reshape(-1, sim.shape[-1]),
                k=min(args.compactness_topk, sim.shape[0] * sim.shape[1]),
                dim=0,
            ).values
            compactness = (1.0 - top_vals).mean()
            if args.kd_weight > 0:
                loss_kd = kd_loss(scores, teacher_scores, args.kd_temperature)
            else:
                loss_kd = torch.zeros((), device=device)
            if args.score_blend_kd_weight > 0:
                if teacher_scores is None:
                    if args.kd_score_source == "cached_global":
                        teacher_scores = teacher_scores_cached_global(teacher_image, text)
                    else:
                        teacher_scores = teacher_scores_batch_fast_chunked(
                            args.itemizedclip_model, patch, text, args.teacher_score_chunk_size
                        )
                loss_score_blend_kd = score_blend_kd_loss(
                    scores,
                    teacher_scores,
                    args.score_blend_alpha,
                    args.score_blend_temperature,
                )
            else:
                loss_score_blend_kd = torch.zeros((), device=device)
            if args.caption_listwise_kd_weight > 0:
                if concept_hits is None:
                    concept_hits = concept_multihot_for_queries(queries, compiled_concept_patterns)
                if teacher_scores is None:
                    if args.kd_score_source == "cached_global":
                        teacher_scores = teacher_scores_cached_global(teacher_image, text)
                    else:
                        teacher_scores = teacher_scores_batch_fast_chunked(
                            args.itemizedclip_model, patch, text, args.teacher_score_chunk_size
                        )
                loss_caption_listwise_kd, caption_kd_count = caption_listwise_kd_loss(
                    proto_scores,
                    teacher_scores,
                    concept_hits,
                    args.caption_listwise_min_concepts,
                    args.caption_listwise_kd_temperature,
                )
            else:
                loss_caption_listwise_kd = torch.zeros((), device=device)
                caption_kd_count = 0
            caption_aux_enabled = (
                args.caption_topk_listwise_kd_weight > 0
                or args.caption_pairwise_gap_kd_weight > 0
                or args.caption_teacher_hard_negative_weight > 0
                or args.atomic_preservation_weight > 0
            )
            if caption_aux_enabled and concept_hits is None:
                concept_hits = concept_multihot_for_queries(queries, compiled_concept_patterns)
            if (
                args.caption_topk_listwise_kd_weight > 0
                or args.caption_pairwise_gap_kd_weight > 0
                or args.caption_teacher_hard_negative_weight > 0
            ) and teacher_scores is None:
                if args.kd_score_source == "cached_global":
                    teacher_scores = teacher_scores_cached_global(teacher_image, text)
                else:
                    teacher_scores = teacher_scores_batch_fast_chunked(
                        args.itemizedclip_model, patch, text, args.teacher_score_chunk_size
                    )
            if args.caption_topk_listwise_kd_weight > 0:
                loss_caption_topk_listwise_kd, caption_topk_count = caption_topk_listwise_kd_loss(
                    proto_scores,
                    teacher_scores,
                    concept_hits,
                    args.caption_listwise_min_concepts,
                    args.caption_topk_kd_topk,
                    args.caption_topk_kd_temperature,
                )
            else:
                loss_caption_topk_listwise_kd = torch.zeros((), device=device)
                caption_topk_count = 0
            if args.caption_pairwise_gap_kd_weight > 0:
                loss_caption_pairwise_gap_kd, caption_pairwise_count = caption_pairwise_gap_kd_loss(
                    proto_scores,
                    teacher_scores,
                    concept_hits,
                    args.caption_listwise_min_concepts,
                    args.caption_pairwise_gap_topk,
                    args.caption_pairwise_gap_temperature,
                )
            else:
                loss_caption_pairwise_gap_kd = torch.zeros((), device=device)
                caption_pairwise_count = 0
            if args.caption_teacher_hard_negative_weight > 0:
                loss_caption_teacher_hard_negative, caption_teacher_hn_count = caption_teacher_hard_negative_loss(
                    proto_scores,
                    teacher_scores,
                    concept_hits,
                    args.caption_listwise_min_concepts,
                    args.caption_teacher_hard_negative_topk,
                    args.caption_teacher_hard_negative_temperature,
                )
            else:
                loss_caption_teacher_hard_negative = torch.zeros((), device=device)
                caption_teacher_hn_count = 0
            if args.atomic_preservation_weight > 0:
                with torch.no_grad():
                    reference_scores, *_ = prototype_forward_scores_with_positive(
                        atomic_reference_model,
                        patch,
                        text,
                        args.score_chunk_size,
                        allowed_mask,
                        args.family_mask_mode,
                        args.soft_family_mask_penalty,
                        text_tokens,
                        text_token_mask,
                        args.text_score_mode,
                        args.object_cross_attn_mode,
                        args.object_cross_attn_topk,
                        args.object_cross_attn_gamma,
                        args.spatial_map_mode,
                    )
                loss_atomic_preservation, atomic_preservation_count = atomic_score_preservation_loss(
                    proto_scores,
                    reference_scores,
                    concept_hits,
                    args.atomic_preservation_temperature,
                )
            else:
                loss_atomic_preservation = torch.zeros((), device=device)
                atomic_preservation_count = 0
            if args.multi_caption_consistency_weight > 0:
                loss_multi_caption_consistency = same_image_score_consistency_loss(scores, image_ids)
            else:
                loss_multi_caption_consistency = torch.zeros((), device=device)
            if args.hard_negative_weight > 0:
                loss_hard_negative = hard_negative_contrastive_loss(
                    scores / args.hard_negative_temperature,
                    args.hard_negative_topk,
                    args.hard_negative_margin,
                )
            else:
                loss_hard_negative = torch.zeros((), device=device)
            loss = (
                args.match_weight * loss_match
                + args.anchored_proto_aux_weight * loss_proto_aux
                + args.ground_weight * loss_ground
                + args.active_overlap_weight * ev["active_overlap"]
                + args.low_suppression_weight * ev["low_suppression"]
                + args.high_pull_weight * ev["high_pull"]
                + args.q_margin_weight * loss_q_margin
                + args.q_reward_weight * loss_q_reward
                + args.kd_weight * loss_kd
                + args.score_blend_kd_weight * loss_score_blend_kd
                + args.caption_listwise_kd_weight * loss_caption_listwise_kd
                + args.caption_topk_listwise_kd_weight * loss_caption_topk_listwise_kd
                + args.caption_pairwise_gap_kd_weight * loss_caption_pairwise_gap_kd
                + args.caption_teacher_hard_negative_weight * loss_caption_teacher_hard_negative
                + args.atomic_preservation_weight * loss_atomic_preservation
                + args.clip_kd_feature_weight * loss_clip_kd_feature
                + args.progressive_soft_alignment_weight * loss_progressive_soft_alignment
                + args.hycd_weight * loss_hycd
                + args.multi_caption_consistency_weight * loss_multi_caption_consistency
                + args.hard_negative_weight * loss_hard_negative
                + args.sparse_weight * entropy
                + args.active_target_weight * loss_active_target
                + args.active_floor_weight * loss_active_floor
                + args.balance_weight * balance
                + args.route_decorrelation_weight * route_decorrelation
                + args.diversity_weight * diversity
                + args.compactness_weight * compactness
                + args.concept_bank_weight * loss_concept_bank
                + args.concept_bank_balance_weight * loss_concept_bank_balance
                + args.concept_residual_cap_weight * loss_concept_residual_cap
                + args.concept_bank_coverage_weight * loss_concept_bank_coverage
                + args.concept_bank_count_weight * loss_concept_bank_count
                + args.family_separation_weight * family_losses["family_separation"]
                + args.family_extent_weight * family_losses["family_extent"]
                + args.family_nonhit_weight * family_losses["family_nonhit"]
                + args.family_profile_weight * family_losses["family_profile"]
                + args.family_shared_bg_item_weight * family_losses["family_shared_bg_item"]
                + args.family_cross_context_recurrence_weight * family_losses["family_cross_context_recurrence"]
                + args.family_area_cap_weight * family_losses["family_area_cap"]
                + args.family_pair_overlap_weight * family_losses["family_pair_overlap"]
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at step {step}, accumulation {accum_idx}")
            (loss / grad_accum_steps).backward()
            with torch.no_grad():
                metric_accum["loss"] += float(loss.detach().cpu())
                metric_accum["match"] += float(loss_match.detach().cpu())
                metric_accum["proto_match_aux"] += float(loss_proto_aux.detach().cpu())
                if gate_diagnostics is not None:
                    for key, value in gate_diagnostics.items():
                        metric_accum[f"anchored_{key}"] += float(value.detach().cpu())
                metric_accum["ground"] += float(loss_ground.detach().cpu())
                metric_accum["active_overlap"] += float(ev["active_overlap"].detach().cpu())
                metric_accum["low_suppression"] += float(ev["low_suppression"].detach().cpu())
                metric_accum["high_pull"] += float(ev["high_pull"].detach().cpu())
                metric_accum["q_margin"] += float(loss_q_margin.detach().cpu())
                metric_accum["q_reward"] += float(loss_q_reward.detach().cpu())
                metric_accum["kd"] += float(loss_kd.detach().cpu())
                metric_accum["score_blend_kd"] += float(loss_score_blend_kd.detach().cpu())
                metric_accum["caption_listwise_kd"] += float(loss_caption_listwise_kd.detach().cpu())
                metric_accum["caption_listwise_count"] += float(caption_kd_count)
                metric_accum["caption_topk_listwise_kd"] += float(loss_caption_topk_listwise_kd.detach().cpu())
                metric_accum["caption_topk_count"] += float(caption_topk_count)
                metric_accum["caption_pairwise_gap_kd"] += float(loss_caption_pairwise_gap_kd.detach().cpu())
                metric_accum["caption_pairwise_count"] += float(caption_pairwise_count)
                metric_accum["caption_teacher_hard_negative"] += float(
                    loss_caption_teacher_hard_negative.detach().cpu()
                )
                metric_accum["caption_teacher_hn_count"] += float(caption_teacher_hn_count)
                metric_accum["atomic_preservation"] += float(loss_atomic_preservation.detach().cpu())
                metric_accum["atomic_preservation_count"] += float(atomic_preservation_count)
                metric_accum["clip_kd_feature"] += float(loss_clip_kd_feature.detach().cpu())
                metric_accum["progressive_soft_alignment"] += float(
                    loss_progressive_soft_alignment.detach().cpu()
                )
                metric_accum["progressive_soft_fraction"] += float(progressive_soft_fraction)
                metric_accum["hycd"] += float(loss_hycd.detach().cpu())
                metric_accum["multi_caption_consistency"] += float(loss_multi_caption_consistency.detach().cpu())
                metric_accum["hard_negative"] += float(loss_hard_negative.detach().cpu())
                metric_accum["entropy"] += float(entropy.detach().cpu())
                metric_accum["effective_k_batch"] += float(effective_k_batch.detach().mean().cpu())
                metric_accum["active_target"] += float(loss_active_target.detach().cpu())
                metric_accum["active_floor"] += float(loss_active_floor.detach().cpu())
                metric_accum["balance"] += float(balance.detach().cpu())
                metric_accum["route_decorrelation"] += float(route_decorrelation.detach().cpu())
                metric_accum["diversity"] += float(diversity.detach().cpu())
                metric_accum["compactness"] += float(compactness.detach().cpu())
                metric_accum["concept_bank"] += float(loss_concept_bank.detach().cpu())
                metric_accum["concept_bank_balance"] += float(loss_concept_bank_balance.detach().cpu())
                metric_accum["concept_residual_cap"] += float(loss_concept_residual_cap.detach().cpu())
                metric_accum["concept_bank_coverage"] += float(loss_concept_bank_coverage.detach().cpu())
                metric_accum["concept_bank_count"] += float(loss_concept_bank_count.detach().cpu())
                metric_accum["concept_bank_used_batch"] += float(concept_bank_used.detach().cpu())
                metric_accum["concept_bank_allowed_mass_batch"] += float(concept_bank_allowed_mass.detach().cpu())
                metric_accum["concept_bank_min_hit_mass_batch"] += float(concept_bank_min_hit_mass.detach().cpu())
                metric_accum["concept_bank_hit_count_batch"] += float(concept_bank_hit_count.detach().cpu())
                metric_accum["concept_bank_active_hit_count_batch"] += float(concept_bank_active_hit_count.detach().cpu())
                metric_accum["family_separation"] += float(family_losses["family_separation"].detach().cpu())
                metric_accum["family_extent"] += float(family_losses["family_extent"].detach().cpu())
                metric_accum["family_nonhit"] += float(family_losses["family_nonhit"].detach().cpu())
                metric_accum["family_profile"] += float(family_losses["family_profile"].detach().cpu())
                metric_accum["family_shared_bg_item"] += float(family_losses["family_shared_bg_item"].detach().cpu())
                metric_accum["family_cross_context_recurrence"] += float(
                    family_losses["family_cross_context_recurrence"].detach().cpu()
                )
                metric_accum["family_cross_context_score"] += float(
                    family_losses["family_cross_context_score"].detach().cpu()
                )
                metric_accum["family_area_cap"] += float(family_losses["family_area_cap"].detach().cpu())
                metric_accum["family_pair_overlap"] += float(family_losses["family_pair_overlap"].detach().cpu())
                metric_accum["active_count_batch"] += float(ev["active_count"].detach().cpu())
                metric_accum["active_q_mean_batch"] += float(active_q.detach().mean().cpu())
        grad_norm_sq = torch.zeros((), device=device)
        for parameter in model.parameters():
            if parameter.grad is not None:
                grad_norm_sq += parameter.grad.detach().float().pow(2).sum()
        grad_norm = grad_norm_sq.sqrt()
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient norm at step {step}")
        average_gradients(model)
        opt.step()
        with torch.no_grad():
            model.prototypes.copy_(F.normalize(model.prototypes, dim=-1))
        if step % args.log_every == 0 or step == args.steps - 1:
            row = {"step": step, "grad_accum_steps": grad_accum_steps}
            row.update({key: value / grad_accum_steps for key, value in metric_accum.items()})
            row["grad_norm"] = float(grad_norm.detach().cpu())
            if is_main_process():
                history.append(row)
                (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "num_prototypes": args.num_prototypes,
                        "dim": dim,
                        "region_size": args.region_size,
                        "model_type": args.model_type,
                        "step": step,
                        "config": {
                            k: str(v) if isinstance(v, Path) else v
                            for k, v in vars(args).items()
                            if k != "itemizedclip_model"
                        },
                        "optimizer_state": opt.state_dict(),
                    },
                    args.output_dir / "strong_checkpoint.pt",
                )

    barrier()
    if not is_main_process():
        return model, history, {}, {}
    train_metrics = eval_shards(model, train_shards, args, device, args.eval_max_pairs)
    test_metrics = eval_shards(model, test_shards, args, device, args.eval_max_pairs)
    return model, history, train_metrics, test_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "query_manifest_itemized_cc03m_full_all.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "itemizedclip_natural.pt")
    parser.add_argument("--feature-dir", type=Path, default=ROOT / "outputs" / "natural_full_sharded_features")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "natural_full_sharded_qhardgate05_decor_m512_topk8")
    parser.add_argument("--max-images", type=int, default=300000)
    parser.add_argument("--train-frac", type=float, default=0.85)
    parser.add_argument("--extract-shard-images", type=int, default=2000)
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--include-text-tokens", action="store_true")
    parser.add_argument("--region-size", type=int, default=2)
    parser.add_argument("--text-score-mode", choices=["pooled", "token_family", "object_crossattn"], default="pooled")
    parser.add_argument(
        "--object-cross-attn-mode",
        choices=["query_attn", "query_attn_positive", "self_attn", "gated_residual", "beta_cross"],
        default="query_attn",
    )
    parser.add_argument("--object-cross-attn-topk", type=int, default=0)
    parser.add_argument("--object-cross-attn-gamma", type=float, default=0.5)
    parser.add_argument("--spatial-map-mode", choices=["routing", "additive_positive"], default="routing")
    parser.add_argument(
        "--model-type",
        choices=["composed", "pip", "enhanced", "static_proto_adapter", "text_proto_adapter"],
        default="composed",
    )
    parser.add_argument("--num-prototypes", type=int, default=512)
    parser.add_argument("--proto-temperature", type=float, default=0.025)
    parser.add_argument("--route-topk", type=int, default=8)
    parser.add_argument("--route-normalizer", choices=["sparsemax", "softmax", "positive", "evidence_positive"], default="sparsemax")
    parser.add_argument("--evidence-enhance", choices=["none", "mlp", "gated", "attn_refine", "query_gated"], default="mlp")
    parser.add_argument("--compact-evidence-modules", action="store_true")
    parser.add_argument("--enhance-gamma", type=float, default=0.25)
    parser.add_argument("--enhance-hidden-mult", type=float, default=0.5)
    parser.add_argument("--adapter-gamma", type=float, default=0.25)
    parser.add_argument("--adapter-hidden-mult", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--score-chunk-size", type=int, default=0)
    parser.add_argument("--teacher-score-chunk-size", type=int, default=0)
    parser.add_argument("--use-checkpoint", action="store_true")
    parser.add_argument("--batches-per-shard", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--eval-max-pairs", type=int, default=50000)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--match-weight", type=float, default=1.0)
    parser.add_argument("--anchored-residual-gate", action="store_true")
    parser.add_argument("--anchored-gate-hidden-mult", type=float, default=0.25)
    parser.add_argument("--anchored-proto-aux-weight", type=float, default=0.0)
    parser.add_argument("--ground-weight", type=float, default=0.8)
    parser.add_argument("--active-overlap-weight", type=float, default=0.0)
    parser.add_argument("--low-suppression-weight", type=float, default=0.35)
    parser.add_argument("--high-pull-weight", type=float, default=0.0)
    parser.add_argument("--q-margin", type=float, default=0.05)
    parser.add_argument("--q-margin-weight", type=float, default=30.0)
    parser.add_argument("--q-reward-weight", type=float, default=0.0)
    parser.add_argument("--q-gate-scale", type=float, default=1.0)
    parser.add_argument("--q-gate-margin", type=float, default=0.05)
    parser.add_argument("--q-gate-mode", choices=["add", "soft", "hard"], default="soft")
    parser.add_argument("--presence-margin", type=float, default=0.0)
    parser.add_argument("--kd-weight", type=float, default=0.0)
    parser.add_argument("--kd-temperature", type=float, default=0.07)
    parser.add_argument("--kd-score-source", choices=["itemized_head", "cached_global"], default="itemized_head")
    parser.add_argument("--score-blend-kd-weight", type=float, default=0.0)
    parser.add_argument("--score-blend-alpha", type=float, default=0.15)
    parser.add_argument("--score-blend-temperature", type=float, default=0.07)
    parser.add_argument("--caption-listwise-kd-weight", type=float, default=0.0)
    parser.add_argument("--caption-listwise-kd-temperature", type=float, default=0.07)
    parser.add_argument("--caption-listwise-min-concepts", type=int, default=2)
    parser.add_argument("--caption-topk-listwise-kd-weight", type=float, default=0.0)
    parser.add_argument("--caption-topk-kd-topk", type=int, default=32)
    parser.add_argument("--caption-topk-kd-temperature", type=float, default=0.07)
    parser.add_argument("--caption-pairwise-gap-kd-weight", type=float, default=0.0)
    parser.add_argument("--caption-pairwise-gap-topk", type=int, default=32)
    parser.add_argument("--caption-pairwise-gap-temperature", type=float, default=0.07)
    parser.add_argument("--caption-teacher-hard-negative-weight", type=float, default=0.0)
    parser.add_argument("--caption-teacher-hard-negative-topk", type=int, default=32)
    parser.add_argument("--caption-teacher-hard-negative-temperature", type=float, default=0.07)
    parser.add_argument("--atomic-preservation-weight", type=float, default=0.0)
    parser.add_argument("--atomic-preservation-temperature", type=float, default=0.07)
    parser.add_argument("--atomic-preservation-reference-checkpoint", type=Path, default=None)
    parser.add_argument("--clip-kd-feature-weight", type=float, default=0.0)
    parser.add_argument("--progressive-soft-alignment-weight", type=float, default=0.0)
    parser.add_argument("--progressive-soft-alignment-temperature", type=float, default=1.0)
    parser.add_argument("--progressive-soft-alignment-start-step", type=int, default=0)
    parser.add_argument("--progressive-soft-alignment-end-step", type=int, default=6000)
    parser.add_argument("--hycd-weight", type=float, default=0.0)
    parser.add_argument("--hycd-temperature", type=float, default=1.0)
    parser.add_argument("--hycd-hard-label-alpha", type=float, default=0.5)
    parser.add_argument("--multi-caption-consistency-weight", type=float, default=0.0)
    parser.add_argument("--hard-negative-weight", type=float, default=0.0)
    parser.add_argument("--hard-negative-topk", type=int, default=16)
    parser.add_argument("--hard-negative-margin", type=float, default=0.0)
    parser.add_argument("--hard-negative-temperature", type=float, default=1.0)
    parser.add_argument("--sparse-weight", type=float, default=0.08)
    parser.add_argument("--active-target", type=float, default=0.0)
    parser.add_argument("--active-target-weight", type=float, default=0.0)
    parser.add_argument("--active-floor", type=float, default=0.0)
    parser.add_argument("--active-floor-weight", type=float, default=0.0)
    parser.add_argument("--balance-weight", type=float, default=0.08)
    parser.add_argument("--route-decorrelation-weight", type=float, default=0.15)
    parser.add_argument("--route-decorrelation-threshold", type=float, default=0.18)
    parser.add_argument("--diversity-weight", type=float, default=0.08)
    parser.add_argument("--compactness-weight", type=float, default=0.035)
    parser.add_argument("--compactness-topk", type=int, default=96)
    parser.add_argument("--concept-patterns", type=str, default="")
    parser.add_argument("--concept-family-min-count", type=int, default=2)
    parser.add_argument("--concept-bank-weight", type=float, default=0.0)
    parser.add_argument("--concept-bank-balance-weight", type=float, default=0.0)
    parser.add_argument("--concept-bank-size", type=int, default=32)
    parser.add_argument("--concept-residual-bank-size", type=int, default=0)
    parser.add_argument("--hard-family-mask", action="store_true")
    parser.add_argument("--family-mask-mode", choices=["none", "soft", "hard"], default="none")
    parser.add_argument("--soft-family-mask-penalty", type=float, default=2.0)
    parser.add_argument("--concept-residual-cap", type=float, default=0.25)
    parser.add_argument("--concept-residual-cap-weight", type=float, default=0.0)
    parser.add_argument("--concept-bank-coverage-target", type=float, default=0.0)
    parser.add_argument("--concept-bank-coverage-weight", type=float, default=0.0)
    parser.add_argument("--concept-bank-count-target", type=float, default=0.0)
    parser.add_argument("--concept-bank-count-weight", type=float, default=0.0)
    parser.add_argument("--concept-bank-count-temperature", type=float, default=0.03)
    parser.add_argument("--family-separation-weight", type=float, default=0.0)
    parser.add_argument("--family-separation-margin", type=float, default=0.08)
    parser.add_argument("--family-extent-weight", type=float, default=0.0)
    parser.add_argument("--family-extent-target", type=float, default=1.8)
    parser.add_argument("--family-nonhit-weight", type=float, default=0.0)
    parser.add_argument("--family-nonhit-margin", type=float, default=0.03)
    parser.add_argument("--family-profile-weight", type=float, default=0.0)
    parser.add_argument("--family-shared-bg-item-weight", type=float, default=0.0)
    parser.add_argument("--family-shared-bg-item-threshold", type=float, default=0.35)
    parser.add_argument("--family-cross-context-recurrence-weight", type=float, default=0.0)
    parser.add_argument("--family-recurrence-core-fraction", type=float, default=0.5)
    parser.add_argument("--family-recurrence-target", type=float, default=0.02)
    parser.add_argument("--family-recurrence-min-contexts", type=int, default=2)
    parser.add_argument("--family-area-cap-weight", type=float, default=0.0)
    parser.add_argument("--family-area-cap-target", type=float, default=0.20)
    parser.add_argument("--family-pair-overlap-weight", type=float, default=0.0)
    parser.add_argument("--family-pair-overlap-mode", choices=["dot", "cosine", "min"], default="dot")
    parser.add_argument("--family-pair-overlap-margin", type=float, default=0.0)
    parser.add_argument("--low-attention-frac", type=float, default=0.45)
    parser.add_argument("--high-attention-frac", type=float, default=0.20)
    parser.add_argument("--low-sim-margin", type=float, default=0.10)
    parser.add_argument("--project-init", action="store_true")
    parser.add_argument("--evidence-projection", action="store_true")
    parser.add_argument("--projection-topk", type=int, default=128)
    parser.add_argument("--projection-sample", type=int, default=12000)
    parser.add_argument("--projection-high-frac", type=float, default=0.20)
    parser.add_argument("--score-temperature", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if args.hard_family_mask:
        args.family_mask_mode = "hard"
    args.hard_family_mask = args.family_mask_mode == "hard"

    rank, local_rank, world_size = distributed_context()
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    set_seed(args.seed)
    if is_main_process():
        args.output_dir.mkdir(parents=True, exist_ok=True)
        extract_sharded_features(args, device)
    barrier()
    set_seed(args.seed)
    args.itemizedclip_model = None
    score_teacher_needed = (
        args.anchored_residual_gate
        or args.kd_weight > 0
        or args.score_blend_kd_weight > 0
        or args.caption_listwise_kd_weight > 0
        or args.caption_topk_listwise_kd_weight > 0
        or args.caption_pairwise_gap_kd_weight > 0
        or args.caption_teacher_hard_negative_weight > 0
        or args.progressive_soft_alignment_weight > 0
        or args.hycd_weight > 0
    )
    if args.clip_kd_feature_weight > 0 or (score_teacher_needed and args.kd_score_source == "itemized_head"):
        itemizedclip, _, _ = load_itemizedclip(args.checkpoint, device)
        args.itemizedclip_model = itemizedclip
    _, history, train_metrics, test_metrics = train(args, device)
    if not is_main_process():
        barrier()
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        return
    summary = {
        "note": "Full natural-image sharded prototype training.",
        "device": str(device),
        "distributed": {"rank": rank, "local_rank": local_rank, "world_size": world_size},
        "config": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "itemizedclip_model"
        },
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "final_history": history[-1],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    barrier()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
