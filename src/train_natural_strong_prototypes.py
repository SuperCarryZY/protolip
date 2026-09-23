import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("PROTOLIP_ROOT", PACKAGE_ROOT)).resolve()
OFFICIAL_SRC = Path(
    os.environ.get(
        "ITEMIZEDCLIP_SRC",
        ROOT / "official" / "ItemizedCLIP" / "2D_images_Tasks" / "src",
    )
).resolve()
sys.path.insert(0, str(OFFICIAL_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from validate_intrinsic_prototype_skeleton import (  # noqa: E402
    PIPStylePrototypeMatcher,
    PrototypeMatcher,
    contrastive_loss,
    evaluate,
    extract_features,
    load_itemizedclip,
    load_manifest,
    project_prototypes_to_data,
    region_pool_features,
    region_pool_maps,
    save_prototype_contact_sheets,
    save_query_explanations,
    save_weight_grid,
    set_seed,
    sparsemax,
)


def load_or_extract_features(args, device):
    if args.feature_cache and args.feature_cache.exists():
        return torch.load(args.feature_cache, map_location="cpu", weights_only=False)
    rows = load_manifest(args.manifest, args.max_images)
    itemizedclip, preprocess, tokenizer = load_itemizedclip(args.checkpoint, device)
    data = extract_features(itemizedclip, preprocess, tokenizer, rows, device)
    if args.feature_cache:
        args.feature_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, args.feature_cache)
    return data


def split_indices(data, args):
    n = len(data["queries"])
    if args.split == "image":
        unique_images = torch.unique(data["image_ids"])
        image_perm = unique_images[torch.randperm(len(unique_images))]
        train_image_n = max(1, int(len(image_perm) * args.train_frac))
        train_images = set(int(v) for v in image_perm[:train_image_n].tolist())
        train_idx = torch.tensor(
            [i for i, image_id in enumerate(data["image_ids"].tolist()) if int(image_id) in train_images],
            dtype=torch.long,
        )
        test_idx = torch.tensor(
            [i for i, image_id in enumerate(data["image_ids"].tolist()) if int(image_id) not in train_images],
            dtype=torch.long,
        )
    else:
        perm = torch.randperm(n)
        train_n = max(8, int(n * args.train_frac))
        train_idx = perm[:train_n]
        test_idx = perm[train_n:]
    if len(test_idx) < 4:
        test_idx = train_idx[-min(16, len(train_idx)) :]
    return train_idx, test_idx


def kd_loss(student_scores, teacher_scores, temperature):
    ps = F.log_softmax(student_scores / temperature, dim=1)
    pt = F.softmax(teacher_scores / temperature, dim=1)
    qs = F.log_softmax(student_scores.t() / temperature, dim=1)
    qt = F.softmax(teacher_scores.t() / temperature, dim=1)
    return 0.5 * (F.kl_div(ps, pt, reduction="batchmean") + F.kl_div(qs, qt, reduction="batchmean")) * (temperature**2)


@torch.inference_mode()
def teacher_scores_batch(itemizedclip, patch_batch, text_batch):
    text_batch = F.normalize(text_batch, dim=-1)
    rows = []
    for i in range(patch_batch.shape[0]):
        visual, _ = itemizedclip.visual_proj(
            text_batch.unsqueeze(0),
            patch_batch[i : i + 1],
            patch_batch[i : i + 1],
            output_attn_weights=True,
            average_attn_weights=True,
        )
        visual = F.normalize(visual.squeeze(0), dim=-1)
        rows.append(torch.einsum("td,td->t", visual, text_batch))
    return torch.stack(rows, dim=0)


@torch.inference_mode()
def teacher_positive_features(itemizedclip, patch_batch, text_batch):
    text_batch = F.normalize(text_batch, dim=-1)
    batch = patch_batch.shape[0]
    out = itemizedclip.visual_proj(
        text_batch.unsqueeze(0).expand(batch, -1, -1),
        patch_batch,
        patch_batch,
        output_attn_weights=False,
    )
    visual = out[0] if isinstance(out, tuple) else out
    visual = F.normalize(visual, dim=-1)
    return visual[torch.arange(batch, device=patch_batch.device), torch.arange(batch, device=patch_batch.device)]


def positive_composed_features(patch_batch, beta, pos_weights):
    patch_batch = F.normalize(patch_batch, dim=-1)
    evidence = torch.einsum("bmn,bnd->bmd", beta, patch_batch)
    evidence = F.normalize(evidence, dim=-1)
    return F.normalize(torch.einsum("bm,bmd->bd", pos_weights, evidence), dim=-1)


def composed_features_all(patch_batch, beta, weights):
    patch_batch = F.normalize(patch_batch, dim=-1)
    evidence = torch.einsum("bmn,bnd->bmd", beta, patch_batch)
    evidence = F.normalize(evidence, dim=-1)
    return F.normalize(torch.einsum("btm,bmd->btd", weights, evidence), dim=-1)


def feature_residual_features(patch_batch, text_batch, mode: str, temperature: float, proto_features=None):
    patches = F.normalize(patch_batch, dim=-1)
    texts = F.normalize(text_batch, dim=-1)
    sim = torch.einsum("bnd,td->btn", patches, texts) / temperature
    attn = F.softmax(sim, dim=-1)
    residual = torch.einsum("btn,bnd->btd", attn, patches)
    residual = F.normalize(residual, dim=-1)
    if mode == "feature_attn_orth":
        if proto_features is None:
            raise ValueError("feature_attn_orth requires proto_features")
        proto_features = F.normalize(proto_features, dim=-1)
        residual = residual - (residual * proto_features).sum(dim=-1, keepdim=True) * proto_features
        residual = F.normalize(residual, dim=-1)
    elif mode != "feature_attn":
        raise ValueError(f"Unknown feature residual mode: {mode}")
    return residual


def feature_residual_final_scores(patch_batch, text_batch, beta, weights, mode: str, alpha: float, temperature: float):
    proto_features = composed_features_all(patch_batch, beta, weights)
    residual = feature_residual_features(patch_batch, text_batch, mode, temperature, proto_features)
    texts = F.normalize(text_batch, dim=-1)
    final_features = F.normalize(proto_features + alpha * residual, dim=-1)
    return torch.einsum("btd,td->bt", final_features, texts)


class EnhancedPrototypeMatcher(nn.Module):
    def __init__(
        self,
        dim: int,
        num_prototypes: int,
        proto_temperature: float = 0.07,
        route_topk: int = 0,
        q_gate_scale: float = 0.0,
        q_gate_margin: float = 0.0,
        q_gate_mode: str = "add",
        route_normalizer: str = "sparsemax",
        evidence_enhance: str = "mlp",
        enhance_gamma: float = 0.25,
        enhance_hidden_mult: float = 0.5,
        compact_evidence_modules: bool = False,
        anchored_residual_gate: bool = False,
        anchored_gate_hidden_mult: float = 0.25,
    ):
        super().__init__()
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_prototypes, dim), dim=-1))
        self.logit_scale = nn.Parameter(torch.tensor(4.0))
        self.proto_temperature = proto_temperature
        self.route_topk = route_topk
        self.q_gate_scale = q_gate_scale
        self.q_gate_margin = q_gate_margin
        self.q_gate_mode = q_gate_mode
        self.route_normalizer = route_normalizer
        self.evidence_enhance = evidence_enhance
        self.enhance_gamma = enhance_gamma
        self.compact_evidence_modules = bool(compact_evidence_modules)
        self.anchored_residual_gate = bool(anchored_residual_gate)
        self.proto_positive_weight_logits = nn.Parameter(torch.zeros(num_prototypes))

        hidden = max(16, int(dim * enhance_hidden_mult))
        if not self.compact_evidence_modules or evidence_enhance in {"mlp", "gated"}:
            self.enhance_mlp = nn.Sequential(
                nn.Linear(dim * 2, hidden),
                nn.GELU(),
                nn.Linear(hidden, dim),
            )
        if not self.compact_evidence_modules or evidence_enhance == "gated":
            self.gate = nn.Linear(dim * 2, dim)
        if not self.compact_evidence_modules or evidence_enhance == "attn_refine":
            self.attn_query = nn.Linear(dim * 2, dim, bias=False)
            self.attn_key = nn.Linear(dim, dim, bias=False)
            self.attn_value = nn.Linear(dim, dim, bias=False)
        if evidence_enhance == "query_gated":
            self.query_gate_evidence = nn.Linear(dim, 1)
            self.query_gate_text = nn.Linear(dim, 1)
        if self.anchored_residual_gate:
            gate_hidden = max(16, int(dim * anchored_gate_hidden_mult))
            self.anchored_query_gate = nn.Sequential(
                nn.Linear(dim, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, 1),
            )
            nn.init.zeros_(self.anchored_query_gate[-1].weight)
            nn.init.zeros_(self.anchored_query_gate[-1].bias)
            self.anchored_proto_log_scale = nn.Parameter(torch.zeros(()))
            self.anchored_proto_bias = nn.Parameter(torch.zeros(()))

    def anchored_final_scores(self, proto_scores, backbone_scores, text_features):
        """Anchor matching to the frozen backbone and learn a query-conditioned residual."""
        if not self.anchored_residual_gate:
            return proto_scores, None
        texts = F.normalize(text_features, dim=-1)
        raw_query_gate = self.anchored_query_gate(texts).squeeze(-1)
        projected_gate = raw_query_gate.clamp(0.0, 1.0)
        # Keep boundary gradients so an initially closed query gate can reopen later.
        query_gate = raw_query_gate + (projected_gate - raw_query_gate).detach()
        proto_scale = self.anchored_proto_log_scale.clamp(-4.0, 4.0).exp()
        calibrated_proto = proto_scale * proto_scores + self.anchored_proto_bias
        residual = calibrated_proto - backbone_scores.detach()
        final_scores = backbone_scores.detach() + query_gate.unsqueeze(0) * residual
        diagnostics = {
            "query_gate_mean": query_gate.mean(),
            "query_gate_min": query_gate.min(),
            "query_gate_max": query_gate.max(),
            "query_gate_raw_mean": raw_query_gate.mean(),
            "proto_scale": proto_scale,
        }
        return final_scores, diagnostics

    def enhance_evidence(self, patches, protos, evidence):
        proto_expand = protos.unsqueeze(0).expand(evidence.shape[0], -1, -1)
        pair = torch.cat([evidence, proto_expand], dim=-1)
        mode = getattr(self, "evidence_enhance", "mlp")
        gamma = float(getattr(self, "enhance_gamma", 0.25) or 0.0)
        if mode == "none":
            return evidence
        if mode == "mlp":
            delta = self.enhance_mlp(pair)
            return F.normalize(evidence + gamma * delta, dim=-1)
        if mode == "gated":
            delta = self.enhance_mlp(pair)
            gate = torch.sigmoid(self.gate(pair))
            return F.normalize(evidence + gamma * gate * delta, dim=-1)
        if mode == "attn_refine":
            query = self.attn_query(pair)
            key = self.attn_key(patches)
            value = self.attn_value(patches)
            logits = torch.einsum("bmd,bnd->bmn", query, key) / np.sqrt(patches.shape[-1])
            local = torch.einsum("bmn,bnd->bmd", F.softmax(logits, dim=-1), value)
            return F.normalize(evidence + gamma * local, dim=-1)
        if mode == "query_gated":
            return evidence
        raise ValueError(f"Unknown evidence_enhance: {mode}")

    def route_logits_from_evidence(self, evidence: torch.Tensor, texts: torch.Tensor) -> torch.Tensor:
        base = torch.einsum("bmd,td->btm", evidence, texts)
        if getattr(self, "evidence_enhance", "mlp") != "query_gated":
            return base * self.logit_scale.exp().clamp(max=100)
        gamma = float(getattr(self, "enhance_gamma", 0.25) or 0.0)
        e_gate = self.query_gate_evidence(evidence).squeeze(-1)
        t_gate = self.query_gate_text(texts).squeeze(-1)
        gate = torch.sigmoid(e_gate[:, None, :] + t_gate[None, :, None])
        denom = (1.0 + gamma * gamma * gate * gate + 2.0 * gamma * gate * base).clamp_min(1e-6).sqrt()
        return ((base + gamma * gate) / denom) * self.logit_scale.exp().clamp(max=100)

    def positive_route_logits_from_evidence(self, evidence: torch.Tensor, texts: torch.Tensor) -> torch.Tensor:
        base = torch.einsum("bmd,bd->bm", evidence, texts)
        if getattr(self, "evidence_enhance", "mlp") != "query_gated":
            return base * self.logit_scale.exp().clamp(max=100)
        gamma = float(getattr(self, "enhance_gamma", 0.25) or 0.0)
        gate = torch.sigmoid(
            self.query_gate_evidence(evidence).squeeze(-1)
            + self.query_gate_text(texts).squeeze(-1)[:, None]
        )
        denom = (1.0 + gamma * gamma * gate * gate + 2.0 * gamma * gate * base).clamp_min(1e-6).sqrt()
        return ((base + gamma * gate) / denom) * self.logit_scale.exp().clamp(max=100)

    def forward(self, patch_features: torch.Tensor, text_features: torch.Tensor):
        patches = F.normalize(patch_features, dim=-1)
        protos = F.normalize(self.prototypes, dim=-1)
        texts = F.normalize(text_features, dim=-1)

        sim = torch.einsum("bnd,md->bnm", patches, protos)
        beta = F.softmax(sim.transpose(1, 2) / self.proto_temperature, dim=-1)
        evidence = torch.einsum("bmn,bnd->bmd", beta, patches)
        evidence = F.normalize(evidence, dim=-1)
        evidence = self.enhance_evidence(patches, protos, evidence)

        q = self.route_logits_from_evidence(evidence, texts)
        q_raw = sim.max(dim=1).values
        q_gate_scale = float(getattr(self, "q_gate_scale", 0.0) or 0.0)
        q_gate_margin = float(getattr(self, "q_gate_margin", 0.0) or 0.0)
        q_gate_mode = getattr(self, "q_gate_mode", "add")
        if q_gate_scale > 0:
            if q_gate_mode == "hard":
                q = q.masked_fill(q_raw[:, None, :] < q_gate_margin, -1e4)
            elif q_gate_mode == "soft":
                q = q + q_gate_scale * F.logsigmoid((q_raw[:, None, :] - q_gate_margin) / 0.01)
            else:
                q = q + q_gate_scale * (q_raw[:, None, :] - q_gate_margin)
        route_topk = int(getattr(self, "route_topk", 0) or 0)
        if 0 < route_topk < q.shape[-1]:
            top_idx = torch.topk(q, k=route_topk, dim=-1).indices
            sparse_q = torch.full_like(q, -1e4)
            q = sparse_q.scatter(-1, top_idx, q.gather(-1, top_idx))
        if getattr(self, "route_normalizer", "sparsemax") == "softmax":
            weights = F.softmax(q, dim=-1)
        elif getattr(self, "route_normalizer", "sparsemax") == "positive":
            pos = F.softplus(self.proto_positive_weight_logits).view(1, 1, -1)
            weights = pos * (q > -1e3).to(q.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        else:
            weights = sparsemax(q, dim=-1)
        composed = torch.einsum("btm,bmd->btd", weights, evidence)
        composed = F.normalize(composed, dim=-1)
        scores = torch.einsum("btd,td->bt", composed, texts)
        reasoning_maps = torch.einsum("btm,bmn->btn", weights, beta)
        reasoning_maps = reasoning_maps / reasoning_maps.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return scores, weights, reasoning_maps, beta, sim


def token_residual_scores(patch_batch, text_batch, mode: str, temperature: float):
    if mode in ("none", "teacher_score", "feature_attn", "feature_attn_orth"):
        return None
    patches = F.normalize(patch_batch, dim=-1)
    texts = F.normalize(text_batch, dim=-1)
    sim = torch.einsum("bnd,td->bnt", patches, texts)
    if mode == "token_max":
        return sim.max(dim=1).values
    if mode == "token_lse":
        return torch.logsumexp(sim / temperature, dim=1) * temperature
    if mode == "token_mean":
        return sim.mean(dim=1)
    raise ValueError(f"Unknown residual mode: {mode}")


def route_decorrelation_loss(pos_weights, text, threshold: float):
    if pos_weights.shape[0] < 2:
        return torch.zeros((), device=pos_weights.device)
    route = F.normalize(pos_weights, dim=-1)
    text = F.normalize(text, dim=-1)
    route_sim = route @ route.t()
    text_sim = text @ text.t()
    mask = text_sim < threshold
    mask.fill_diagonal_(False)
    if not bool(mask.any()):
        return torch.zeros((), device=pos_weights.device)
    return route_sim[mask].pow(2).mean()


def evidence_losses(weights, beta, sim, teacher, args):
    bsz = teacher.shape[0]
    pos = torch.arange(bsz, device=teacher.device)
    pos_weights = weights[pos, pos]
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


DEFAULT_CONCEPT_PATTERNS = [
    (
        "human",
        [
            r"\bperson\b",
            r"\bpeople\b",
            r"\bman\b",
            r"\bmen\b",
            r"\bwoman\b",
            r"\bwomen\b",
            r"\bchild\b",
            r"\bchildren\b",
            r"\bboy\b",
            r"\bgirl\b",
            r"\bbaby\b",
            r"\bcrowd\b",
            r"\baudience\b",
            r"\bplayer\b",
            r"\bplayers\b",
            r"\bperformer\b",
            r"\bperformers\b",
            r"\bcouple\b",
            r"\bfamily\b",
            r"\bface\b",
            r"\bhair\b",
            r"\bhand\b",
            r"\barm\b",
            r"\bleg\b",
            r"\bbody\b",
        ],
    ),
    (
        "clothing_accessory",
        [
            r"\bshirt\b",
            r"\bdress\b",
            r"\bjacket\b",
            r"\bcoat\b",
            r"\bpants\b",
            r"\bjeans\b",
            r"\bshorts\b",
            r"\bskirt\b",
            r"\bsuit\b",
            r"\btie\b",
            r"\bhat\b",
            r"\bcap\b",
            r"\bhelmet\b",
            r"\bshoe\b",
            r"\bshoes\b",
            r"\bbag\b",
            r"\bhandbag\b",
            r"\bbackpack\b",
            r"\bpurse\b",
            r"\bwallet\b",
            r"\bbriefcase\b",
            r"\bsuitcase\b",
            r"\bluggage\b",
            r"\bscarf\b",
            r"\bbelt\b",
            r"\bwatch\b",
            r"\bnecklace\b",
            r"\bearrings\b",
            r"\bglove\b",
            r"\bgloves\b",
            r"\buniform\b",
            r"\brobe\b",
            r"\bgown\b",
            r"\bbikini\b",
            r"\bleggings\b",
            r"\btank\s+top\b",
            r"\bglasses\b",
            r"\bsunglasses\b",
        ],
    ),
    (
        "vehicle",
        [
            r"\bcar\b",
            r"\bcars\b",
            r"\bbus\b",
            r"\btruck\b",
            r"\btrain\b",
            r"\bbicycle\b",
            r"\bbike\b",
            r"\bmotorcycle\b",
            r"\bboat\b",
            r"\bairplane\b",
            r"\bplane\b",
            r"\bship\b",
            r"\bvehicle\b",
            r"\bcart\b",
            r"\bvan\b",
            r"\btaxi\b",
            r"\bsubway\b",
            r"\btractor\b",
            r"\bscooter\b",
        ],
    ),
    (
        "animal",
        [
            r"\bdog\b",
            r"\bdogs\b",
            r"\bcat\b",
            r"\bcats\b",
            r"\bbird\b",
            r"\bbirds\b",
            r"\bhorse\b",
            r"\bhorses\b",
            r"\bcow\b",
            r"\bsheep\b",
            r"\bfish\b",
            r"\banimal\b",
            r"\banimals\b",
            r"\bbear\b",
            r"\bduck\b",
            r"\bdeer\b",
            r"\belephant\b",
            r"\blion\b",
            r"\btiger\b",
            r"\bbutterfly\b",
            r"\binsect\b",
            r"\bpet\b",
            r"\bpuppy\b",
            r"\bkitten\b",
        ],
    ),
    (
        "scene_place",
        [
            r"\bstreet\b",
            r"\broad\b",
            r"\bsidewalk\b",
            r"\broom\b",
            r"\bkitchen\b",
            r"\bbathroom\b",
            r"\bbedroom\b",
            r"\boffice\b",
            r"\bairport\b",
            r"\bbeach\b",
            r"\bfield\b",
            r"\bforest\b",
            r"\bpark\b",
            r"\bcity\b",
            r"\bbuilding\b",
            r"\bhouse\b",
            r"\bcabin\b",
            r"\bchurch\b",
            r"\bstage\b",
            r"\bwall\b",
            r"\bfloor\b",
            r"\bstation\b",
            r"\bterminal\b",
            r"\bhallway\b",
            r"\brestaurant\b",
            r"\bstore\b",
            r"\bshop\b",
            r"\bmarket\b",
            r"\bschool\b",
            r"\bclassroom\b",
            r"\bbridge\b",
            r"\bpath\b",
            r"\btrail\b",
            r"\byard\b",
            r"\bgarden\b",
            r"\blandscape\b",
            r"\bbackground\b",
            r"\bceiling\b",
            r"\bcolumn\b",
            r"\bcolumns\b",
        ],
    ),
    (
        "nature",
        [
            r"\btree\b",
            r"\btrees\b",
            r"\bgrass\b",
            r"\bflower\b",
            r"\bflowers\b",
            r"\bplant\b",
            r"\bplants\b",
            r"\bmountain\b",
            r"\bmountains\b",
            r"\bsky\b",
            r"\bcloud\b",
            r"\bclouds\b",
            r"\bwater\b",
            r"\briver\b",
            r"\blake\b",
            r"\bocean\b",
            r"\bsea\b",
            r"\bsand\b",
            r"\bsnow\b",
            r"\bleaf\b",
            r"\bleaves\b",
            r"\brock\b",
            r"\brocks\b",
            r"\bstone\b",
            r"\bsun\b",
            r"\bsunset\b",
            r"\bmoon\b",
            r"\bfire\b",
            r"\bdesert\b",
            r"\bdune\b",
            r"\bisland\b",
            r"\bwave\b",
            r"\bwaves\b",
        ],
    ),
    (
        "food_drink",
        [
            r"\bfood\b",
            r"\bfruit\b",
            r"\bapple\b",
            r"\borange\b",
            r"\bbanana\b",
            r"\blemon\b",
            r"\bcake\b",
            r"\bbread\b",
            r"\bpizza\b",
            r"\bdrink\b",
            r"\bbottle\b",
            r"\bcup\b",
            r"\bglass\b",
            r"\bplate\b",
            r"\bbowl\b",
            r"\bwine\b",
            r"\bcoffee\b",
            r"\btea\b",
            r"\bbeer\b",
            r"\bsandwich\b",
            r"\bburger\b",
            r"\bmeal\b",
            r"\bvegetable\b",
            r"\bvegetables\b",
            r"\bmeat\b",
            r"\begg\b",
            r"\beggs\b",
            r"\bcheese\b",
            r"\bchocolate\b",
            r"\bdessert\b",
            r"\bice\s+cream\b",
        ],
    ),
    (
        "furniture_object",
        [
            r"\btable\b",
            r"\bchair\b",
            r"\bcouch\b",
            r"\bsofa\b",
            r"\bbed\b",
            r"\bdesk\b",
            r"\bdoor\b",
            r"\bwindow\b",
            r"\blamp\b",
            r"\bphone\b",
            r"\bcomputer\b",
            r"\blaptop\b",
            r"\bbook\b",
            r"\bcamera\b",
            r"\bmicrophone\b",
            r"\btoothbrush\b",
            r"\bladder\b",
            r"\bclock\b",
            r"\bmirror\b",
            r"\bshelf\b",
            r"\bcabinet\b",
            r"\bcounter\b",
            r"\bbasket\b",
            r"\bbox\b",
            r"\bballoon\b",
            r"\btoy\b",
            r"\bteddy\s+bear\b",
            r"\bguitar\b",
            r"\bpiano\b",
            r"\binstrument\b",
            r"\brose\b",
            r"\bcandle\b",
            r"\bfountain\b",
            r"\bchandelier\b",
        ],
    ),
    (
        "text_sign_symbol",
        [
            r"\btext\b",
            r"\bword\b",
            r"\bwords\b",
            r"\bletter\b",
            r"\bletters\b",
            r"\bsign\b",
            r"\blogo\b",
            r"\bposter\b",
            r"\bbanner\b",
            r"\bnumber\b",
            r"\bmap\b",
            r"\bflag\b",
            r"\bsymbol\b",
            r"\blabel\b",
            r"\bscreen\b",
            r"\bgraph\b",
            r"\bearth\b",
            r"\bglobe\b",
        ],
    ),
    (
        "sports_activity",
        [
            r"\bsport\b",
            r"\bsports\b",
            r"\bgame\b",
            r"\bball\b",
            r"\bsoccer\b",
            r"\bfootball\b",
            r"\bbasketball\b",
            r"\bbaseball\b",
            r"\btennis\b",
            r"\bgolf\b",
            r"\bskateboard\b",
            r"\bsurfboard\b",
            r"\bski\b",
            r"\byoga\b",
            r"\brunning\b",
            r"\bdance\b",
            r"\bdancing\b",
            r"\bstage\b",
            r"\bmicrophone\b",
            r"\bperformance\b",
            r"\bperforming\b",
        ],
    ),
    (
        "tool_material",
        [
            r"\btool\b",
            r"\btools\b",
            r"\bhammer\b",
            r"\bpaint\b",
            r"\bpainting\b",
            r"\bbrush\b",
            r"\bwood\b",
            r"\bmaterial\b",
            r"\bmaterials\b",
            r"\bconstruction\b",
            r"\bladder\b",
            r"\brope\b",
            r"\bwire\b",
            r"\bpipe\b",
            r"\bmetal\b",
        ],
    ),
]


def compile_concept_patterns(spec: str):
    if not spec:
        entries = DEFAULT_CONCEPT_PATTERNS
    else:
        maybe_path = Path(spec)
        if maybe_path.exists():
            spec = maybe_path.read_text(encoding="utf-8")
        elif "itemlized_prototype/code/" in spec:
            local_repo_path = ROOT / spec.split("itemlized_prototype/code/", 1)[1]
            if local_repo_path.exists():
                spec = local_repo_path.read_text(encoding="utf-8")
        elif maybe_path.name:
            local_pattern_path = ROOT / "outputs" / "item_background_families_30k" / maybe_path.name
            if local_pattern_path.exists():
                spec = local_pattern_path.read_text(encoding="utf-8")
            else:
                local_taxonomy_v2_path = ROOT / "outputs" / "taxonomy_v2_30k" / maybe_path.name
                if local_taxonomy_v2_path.exists():
                    spec = local_taxonomy_v2_path.read_text(encoding="utf-8")
        raw = json.loads(spec)
        if isinstance(raw, dict):
            entries = list(raw.items())
        else:
            entries = [(row["name"], row["patterns"]) for row in raw]
    return [(name, [re.compile(pattern, re.IGNORECASE) for pattern in patterns]) for name, patterns in entries]


def clean_concept_query(query: str) -> str:
    """Ignore synthetic manifest prefixes such as item.foo: or background.foo:."""
    text = str(query)
    if re.match(r"^[A-Za-z0-9_.-]+:\s+", text):
        return text.split(":", 1)[1].strip()
    return text


def concept_ids_for_queries(queries, compiled_patterns):
    ids = []
    for query in queries:
        query = clean_concept_query(query)
        match_id = -1
        for concept_id, (_name, patterns) in enumerate(compiled_patterns):
            if any(pattern.search(query) for pattern in patterns):
                match_id = concept_id
                break
        ids.append(match_id)
    return torch.tensor(ids, dtype=torch.long)


def concept_multihot_for_queries(queries, compiled_patterns):
    rows = []
    for query in queries:
        query = clean_concept_query(query)
        hits = []
        for concept_id, (_name, patterns) in enumerate(compiled_patterns):
            if any(pattern.search(query) for pattern in patterns):
                hits.append(concept_id)
        rows.append(hits)
    return rows


def concept_family_consistency_loss(pos_weights, concept_ids, min_count: int):
    valid = concept_ids >= 0
    if not bool(valid.any()):
        return torch.zeros((), device=pos_weights.device), torch.zeros((), device=pos_weights.device)
    route = F.normalize(pos_weights, dim=-1)
    losses = []
    used = 0
    for concept_id in torch.unique(concept_ids[valid]).tolist():
        mask = concept_ids == int(concept_id)
        if int(mask.sum().item()) < min_count:
            continue
        group = route[mask]
        center = F.normalize(group.mean(dim=0, keepdim=True), dim=-1)
        losses.append(1.0 - (group * center).sum(dim=-1).mean())
        used += int(mask.sum().item())
    if not losses:
        return torch.zeros((), device=pos_weights.device), torch.zeros((), device=pos_weights.device)
    return torch.stack(losses).mean(), torch.tensor(float(used), device=pos_weights.device)


def concept_bank_specs(num_prototypes: int, compiled_patterns, bank_size: int):
    specs = []
    start = 0
    num_families = len(compiled_patterns)
    if bank_size < 0:
        # A negative value reserves that many prototypes outside the family
        # banks. This keeps the family budget explicit while allowing a
        # residual bank to occupy the reserved tail of the prototype tensor.
        family_budget = max(num_prototypes + bank_size, 0)
        base_size, remainder = divmod(family_budget, max(num_families, 1))
        bank_sizes = [base_size + int(i < remainder) for i in range(num_families)]
    elif bank_size == 0:
        base_size, remainder = divmod(num_prototypes, max(num_families, 1))
        bank_sizes = [base_size + int(i < remainder) for i in range(num_families)]
    else:
        bank_sizes = [bank_size] * num_families
    for concept_id, ((name, _patterns), current_size) in enumerate(zip(compiled_patterns, bank_sizes)):
        if start >= num_prototypes:
            break
        end = min(start + current_size, num_prototypes)
        specs.append({"concept_id": concept_id, "name": name, "start": start, "end": end})
        start = end
    return specs


def residual_bank_spec(num_prototypes: int, specs, residual_size: int):
    if residual_size <= 0:
        return None
    start = max((int(spec["end"]) for spec in specs), default=0)
    end = min(start + residual_size, num_prototypes)
    if end <= start:
        return None
    return {"name": "residual", "start": start, "end": end}


def concept_subbank_loss(pos_weights, concept_ids, specs, min_count: int):
    if not specs or not bool((concept_ids >= 0).any()):
        zero = torch.zeros((), device=pos_weights.device)
        return zero, zero, zero

    bank_penalties = []
    balance_penalties = []
    used = 0
    for spec in specs:
        concept_id = int(spec["concept_id"])
        mask = concept_ids == concept_id
        if int(mask.sum().item()) < min_count:
            continue
        group = pos_weights[mask]
        bank = group[:, spec["start"] : spec["end"]]
        bank_mass = bank.sum(dim=-1)
        bank_penalties.append((1.0 - bank_mass).mean())

        # Encourage the concept family to use the whole sub-bank across samples,
        # while per-sample routes remain sparse from sparsemax/top-k.
        usage = bank.mean(dim=0)
        usage = usage / usage.sum().clamp_min(1e-8)
        balance_penalties.append((usage * usage.clamp_min(1e-8).log()).sum() + np.log(usage.numel()))
        used += int(mask.sum().item())

    if not bank_penalties:
        zero = torch.zeros((), device=pos_weights.device)
        return zero, zero, zero
    return (
        torch.stack(bank_penalties).mean(),
        torch.stack(balance_penalties).mean(),
        torch.tensor(float(used), device=pos_weights.device),
    )


def concept_multi_allowed_bank_loss(
    pos_weights,
    concept_hits,
    specs,
    residual_spec,
    min_count: int,
    residual_cap: float,
    coverage_target: float = 0.0,
    count_target: float = 0.0,
    count_temperature: float = 0.03,
):
    if not specs:
        zero = torch.zeros((), device=pos_weights.device)
        return zero, zero, zero, zero, zero, zero, zero, zero

    concept_to_spec = {int(spec["concept_id"]): spec for spec in specs}
    allowed_penalties = []
    balance_groups = defaultdict(list)
    allowed_mass_values = []
    coverage_penalties = []
    count_penalties = []
    min_hit_mass_values = []
    hit_count_values = []
    active_hit_count_values = []
    residual_cap_penalties = []
    used = 0

    for row_idx, hits in enumerate(concept_hits):
        matched = [concept_to_spec[int(hit)] for hit in hits if int(hit) in concept_to_spec]
        if not matched and residual_spec is None:
            continue
        allowed = torch.zeros_like(pos_weights[row_idx])
        hit_masses = []
        for spec in matched:
            allowed[int(spec["start"]) : int(spec["end"])] = 1.0
            balance_groups[int(spec["concept_id"])].append(row_idx)
            hit_mass = pos_weights[row_idx, int(spec["start"]) : int(spec["end"])].sum()
            hit_masses.append(hit_mass)
        if residual_spec is not None:
            allowed[int(residual_spec["start"]) : int(residual_spec["end"])] = 1.0
            residual_mass = pos_weights[row_idx, int(residual_spec["start"]) : int(residual_spec["end"])].sum()
            if matched:
                residual_cap_penalties.append(F.relu(residual_mass - residual_cap).pow(2))
        allowed_mass = (pos_weights[row_idx] * allowed).sum()
        allowed_penalties.append(1.0 - allowed_mass)
        allowed_mass_values.append(allowed_mass.detach())
        if hit_masses:
            hit_mass_tensor = torch.stack(hit_masses)
            min_hit_mass_values.append(hit_mass_tensor.min().detach())
            hit_count_values.append(torch.tensor(float(len(hit_masses)), device=pos_weights.device))
            if count_target > 0:
                soft_active = torch.sigmoid((hit_mass_tensor - count_target) / max(count_temperature, 1e-6))
                active_hit_count_values.append(soft_active.sum().detach())
                count_penalties.append((len(hit_masses) - soft_active.sum()).pow(2) / max(len(hit_masses), 1))
            else:
                active_hit_count_values.append((hit_mass_tensor >= coverage_target).float().sum().detach())
            if coverage_target > 0:
                coverage_penalties.append(F.relu(coverage_target - hit_mass_tensor).pow(2).mean())
        used += 1

    balance_penalties = []
    for concept_id, row_indices in balance_groups.items():
        if len(row_indices) < min_count:
            continue
        spec = concept_to_spec[concept_id]
        rows = torch.tensor(row_indices, dtype=torch.long, device=pos_weights.device)
        bank = pos_weights[rows, int(spec["start"]) : int(spec["end"])]
        usage = bank.mean(dim=0)
        usage = usage / usage.sum().clamp_min(1e-8)
        balance_penalties.append((usage * usage.clamp_min(1e-8).log()).sum() + np.log(usage.numel()))

    if not allowed_penalties:
        zero = torch.zeros((), device=pos_weights.device)
        return zero, zero, zero, zero
    loss_allowed = torch.stack(allowed_penalties).mean()
    loss_balance = torch.stack(balance_penalties).mean() if balance_penalties else torch.zeros((), device=pos_weights.device)
    loss_residual_cap = (
        torch.stack(residual_cap_penalties).mean()
        if residual_cap_penalties
        else torch.zeros((), device=pos_weights.device)
    )
    loss_coverage = (
        torch.stack(coverage_penalties).mean()
        if coverage_penalties
        else torch.zeros((), device=pos_weights.device)
    )
    loss_count = (
        torch.stack(count_penalties).mean()
        if count_penalties
        else torch.zeros((), device=pos_weights.device)
    )
    mean_allowed_mass = torch.stack(allowed_mass_values).mean() if allowed_mass_values else torch.zeros((), device=pos_weights.device)
    mean_min_hit_mass = (
        torch.stack(min_hit_mass_values).mean()
        if min_hit_mass_values
        else torch.zeros((), device=pos_weights.device)
    )
    mean_hit_count = (
        torch.stack(hit_count_values).mean()
        if hit_count_values
        else torch.zeros((), device=pos_weights.device)
    )
    mean_active_hit_count = (
        torch.stack(active_hit_count_values).mean()
        if active_hit_count_values
        else torch.zeros((), device=pos_weights.device)
    )
    return (
        loss_allowed,
        loss_balance,
        loss_residual_cap,
        loss_coverage,
        loss_count,
        torch.tensor(float(used), device=pos_weights.device),
        mean_allowed_mass,
        mean_min_hit_mass,
        mean_hit_count,
        mean_active_hit_count,
    )


def concept_family_spatial_losses(
    pos_weights,
    beta,
    concept_hits,
    specs,
    separation_margin: float = 0.08,
    extent_target: float = 1.8,
    nonhit_margin: float = 0.03,
    profile_min_count: int = 2,
    item_cos_threshold: float = 0.35,
    recurrence_core_fraction: float = 0.5,
    recurrence_target: float = 0.02,
    recurrence_min_contexts: int = 2,
    area_cap_target: float = 0.20,
    pair_overlap_mode: str = "dot",
    pair_overlap_margin: float = 0.0,
    enabled_losses=None,
):
    enabled = (
        {
            "separation",
            "extent",
            "nonhit",
            "profile",
            "shared_bg_item",
            "recurrence",
            "area_cap",
            "pair_overlap",
        }
        if enabled_losses is None
        else set(enabled_losses)
    )
    zero = torch.zeros((), device=pos_weights.device)
    if not specs:
        return {
            "family_separation": zero,
            "family_extent": zero,
            "family_nonhit": zero,
            "family_profile": zero,
            "family_shared_bg_item": zero,
            "family_cross_context_recurrence": zero,
            "family_cross_context_score": zero,
            "family_area_cap": zero,
            "family_pair_overlap": zero,
        }

    concept_to_spec = {int(spec["concept_id"]): spec for spec in specs}
    need_shared_bg_item = "shared_bg_item" in enabled
    if need_shared_bg_item:
        spec_names = [str(spec["name"]) for spec in specs]
        item_spec_indices = [i for i, name in enumerate(spec_names) if name.startswith("item.")]
        background_spec_indices = [i for i, name in enumerate(spec_names) if name.startswith("background.")]
    else:
        item_spec_indices = []
        background_spec_indices = []

    separation_terms = []
    extent_terms = []
    nonhit_terms = []
    profile_groups = defaultdict(list)
    context_groups = defaultdict(lambda: defaultdict(list))
    item_vectors = []
    item_hit_sets = []
    background_hit_sets = []
    area_cap_terms = []
    pair_overlap_terms = []

    for row_idx, hits in enumerate(concept_hits):
        hit_ids = {int(hit) for hit in hits if int(hit) in concept_to_spec}
        if not hit_ids:
            continue

        family_maps = []
        for cid in hit_ids:
            spec = concept_to_spec[cid]
            start, end = int(spec["start"]), int(spec["end"])
            bank_weights = pos_weights[row_idx, start:end]
            mass = bank_weights.sum()
            bank_map = torch.einsum("m,mn->n", bank_weights, beta[row_idx, start:end])
            norm_map = bank_map / mass.clamp_min(1e-8)
            family_maps.append(norm_map)

            if "profile" in enabled:
                sub_profile = bank_weights / mass.clamp_min(1e-8)
                profile_groups[cid].append(sub_profile)

            if "extent" in enabled or "area_cap" in enabled:
                entropy = -(norm_map * norm_map.clamp_min(1e-8).log()).sum()
                effective_patches = torch.exp(entropy)
                if "extent" in enabled:
                    extent_terms.append(F.relu(extent_target - effective_patches).pow(2))
                if "area_cap" in enabled:
                    effective_fraction = effective_patches / max(1, int(norm_map.numel()))
                    area_cap_terms.append(F.relu(effective_fraction - area_cap_target).pow(2))

            if "recurrence" in enabled:
                for context_id in hit_ids:
                    if int(context_id) != int(cid):
                        context_groups[cid][int(context_id)].append(bank_weights)

        if "separation" in enabled or "pair_overlap" in enabled:
            for i in range(len(family_maps)):
                for j in range(i + 1, len(family_maps)):
                    overlap = torch.minimum(family_maps[i], family_maps[j]).sum()
                    if "separation" in enabled:
                        separation_terms.append(F.relu(overlap - separation_margin).pow(2))
                    if "pair_overlap" in enabled:
                        if pair_overlap_mode == "cosine":
                            pair_overlap = F.cosine_similarity(
                                family_maps[i].unsqueeze(0),
                                family_maps[j].unsqueeze(0),
                                dim=-1,
                            )[0]
                        elif pair_overlap_mode == "min":
                            pair_overlap = overlap
                        else:
                            pair_overlap = (family_maps[i] * family_maps[j]).sum()
                        if pair_overlap_margin > 0:
                            pair_overlap = F.relu(pair_overlap - pair_overlap_margin).pow(2)
                        pair_overlap_terms.append(pair_overlap)

        if "nonhit" in enabled:
            for spec in specs:
                cid = int(spec["concept_id"])
                if cid in hit_ids:
                    continue
                start, end = int(spec["start"]), int(spec["end"])
                nonhit_mass = pos_weights[row_idx, start:end].sum()
                nonhit_terms.append(F.relu(nonhit_mass - nonhit_margin).pow(2))

        if need_shared_bg_item:
            item_vec = []
            for spec_i in item_spec_indices:
                spec = specs[spec_i]
                start, end = int(spec["start"]), int(spec["end"])
                item_vec.append(pos_weights[row_idx, start:end].sum())
            if item_vec:
                item_vectors.append(torch.stack(item_vec))
                item_hit_sets.append({spec_i for spec_i in item_spec_indices if int(specs[spec_i]["concept_id"]) in hit_ids})
                background_hit_sets.append(
                    {spec_i for spec_i in background_spec_indices if int(specs[spec_i]["concept_id"]) in hit_ids}
                )

    profile_terms = []
    for rows in profile_groups.values() if "profile" in enabled else []:
        if len(rows) < profile_min_count:
            continue
        group = torch.stack(rows)
        center = F.normalize(group.mean(dim=0, keepdim=True), dim=-1)
        profile_terms.append(1.0 - (F.normalize(group, dim=-1) * center).sum(dim=-1).mean())

    shared_bg_item_terms = []
    for i in range(len(item_vectors)) if need_shared_bg_item else []:
        if not background_hit_sets[i]:
            continue
        for j in range(i + 1, len(item_vectors)):
            if not background_hit_sets[i].intersection(background_hit_sets[j]):
                continue
            if item_hit_sets[i] == item_hit_sets[j] or not item_hit_sets[i] or not item_hit_sets[j]:
                continue
            cos = F.cosine_similarity(item_vectors[i].unsqueeze(0), item_vectors[j].unsqueeze(0), dim=-1)[0]
            shared_bg_item_terms.append(F.relu(cos - item_cos_threshold).pow(2))

    recurrence_terms = []
    recurrence_scores = []
    for cid, by_context in context_groups.items() if "recurrence" in enabled else []:
        context_profiles = []
        for rows in by_context.values():
            if len(rows) < profile_min_count:
                continue
            profile = torch.stack(rows).mean(dim=0)
            context_profiles.append(profile)
        if len(context_profiles) < recurrence_min_contexts:
            continue
        profiles = torch.stack(context_profiles)
        core_width = max(1, int(round(profiles.shape[-1] * recurrence_core_fraction)))
        core_profiles = profiles[:, :core_width]
        shared_per_proto = core_profiles.min(dim=0).values
        shared_score = shared_per_proto.max()
        recurrence_scores.append(shared_score.detach())
        recurrence_terms.append(F.relu(recurrence_target - shared_score).pow(2))

    return {
        "family_separation": torch.stack(separation_terms).mean() if separation_terms else zero,
        "family_extent": torch.stack(extent_terms).mean() if extent_terms else zero,
        "family_nonhit": torch.stack(nonhit_terms).mean() if nonhit_terms else zero,
        "family_profile": torch.stack(profile_terms).mean() if profile_terms else zero,
        "family_shared_bg_item": torch.stack(shared_bg_item_terms).mean() if shared_bg_item_terms else zero,
        "family_cross_context_recurrence": torch.stack(recurrence_terms).mean() if recurrence_terms else zero,
        "family_cross_context_score": torch.stack(recurrence_scores).mean() if recurrence_scores else zero,
        "family_area_cap": torch.stack(area_cap_terms).mean() if area_cap_terms else zero,
        "family_pair_overlap": torch.stack(pair_overlap_terms).mean() if pair_overlap_terms else zero,
    }


def train_strong(data, train_idx, args, device):
    if args.model_type == "pip":
        matcher_cls = PIPStylePrototypeMatcher
    elif args.model_type == "enhanced":
        matcher_cls = EnhancedPrototypeMatcher
    else:
        matcher_cls = PrototypeMatcher
    dim = data["text_features"].shape[-1]
    model = matcher_cls(
        dim,
        args.num_prototypes,
        proto_temperature=args.proto_temperature,
        route_topk=args.route_topk,
        q_gate_scale=args.q_gate_scale,
        q_gate_margin=args.q_gate_margin,
        q_gate_mode=args.q_gate_mode,
        **(
            {"presence_margin": args.presence_margin}
            if args.model_type == "pip"
            else {
                "route_normalizer": args.route_normalizer,
                "evidence_enhance": args.evidence_enhance,
                "enhance_gamma": args.enhance_gamma,
                "enhance_hidden_mult": args.enhance_hidden_mult,
                "compact_evidence_modules": args.compact_evidence_modules,
            }
            if args.model_type == "enhanced"
            else {}
        ),
    ).to(device)
    model.region_size = args.region_size
    residual_adapter = None
    params = list(model.parameters())
    if args.residual_mode == "feature_attn_learned":
        residual_adapter = nn.Linear(dim, dim, bias=False).to(device)
        nn.init.zeros_(residual_adapter.weight)
        params += list(residual_adapter.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    patch_all = data["patch_features"]
    text_all = data["text_features"]
    teacher_all = data["teacher_attn"]
    queries_all = data.get("queries", None)
    compiled_concept_patterns = compile_concept_patterns(args.concept_patterns)
    concept_bank = concept_bank_specs(args.num_prototypes, compiled_concept_patterns, args.concept_bank_size)
    residual_bank = residual_bank_spec(args.num_prototypes, concept_bank, args.concept_residual_bank_size)

    def pooled_subset(indices, max_count=None):
        if max_count is not None and len(indices) > max_count:
            pos = torch.randperm(len(indices))[:max_count]
            indices = indices[pos]
        patch_chunks = []
        teacher_chunks = []
        chunk = max(1, args.projection_batch_size)
        for start in range(0, len(indices), chunk):
            end = min(start + chunk, len(indices))
            idx = indices[start:end]
            patch_chunks.append(region_pool_features(patch_all[idx], args.region_size))
            teacher_chunks.append(region_pool_maps(teacher_all[idx], args.region_size))
        return torch.cat(patch_chunks, dim=0), torch.cat(teacher_chunks, dim=0)

    if args.project_init and args.evidence_projection:
        patch_proj, teacher_proj = pooled_subset(train_idx, args.projection_sample)
        project_prototypes_to_teacher_evidence(model, patch_proj, teacher_proj, args, device)
    elif args.project_init:
        patch_proj, _ = pooled_subset(train_idx, args.projection_sample)
        project_prototypes_to_data(model, patch_proj.to(device), args.projection_topk)

    history = []
    for step in tqdm(range(args.steps), desc="train strong prototypes"):
        batch_pos = torch.randperm(len(train_idx))[: min(args.batch_size, len(train_idx))]
        batch_idx = train_idx[batch_pos]
        patch = region_pool_features(patch_all[batch_idx].to(device), args.region_size)
        text = text_all[batch_idx].to(device)
        teacher = region_pool_maps(teacher_all[batch_idx].to(device), args.region_size)
        scores, weights, reasoning, beta, sim = model(patch, text)
        proto_scores = scores
        if args.residual_mode == "feature_attn_learned":
            proto_features = composed_features_all(patch, beta, weights)
            residual_features = feature_residual_features(patch, text, "feature_attn", args.residual_temperature, proto_features)
            residual_features = residual_adapter(residual_features)
            final_features = F.normalize(proto_features + args.residual_alpha * residual_features, dim=-1)
            final_scores = torch.einsum("btd,td->bt", final_features, F.normalize(text, dim=-1))
            residual_term = final_scores - proto_scores
        elif args.residual_mode in ("feature_attn", "feature_attn_orth"):
            final_scores = feature_residual_final_scores(
                patch, text, beta, weights, args.residual_mode, args.residual_alpha, args.residual_temperature
            )
            residual_term = final_scores - proto_scores
        elif args.residual_mode == "teacher_score":
            residual_scores = teacher_scores_batch(args.itemizedclip_model, patch, text)
            residual_term = args.residual_alpha * residual_scores
            final_scores = proto_scores + residual_term
        else:
            residual_scores = token_residual_scores(patch, text, args.residual_mode, args.residual_temperature)
            if residual_scores is None:
                final_scores = proto_scores
                residual_term = torch.zeros_like(proto_scores)
            else:
                residual_term = args.residual_alpha * residual_scores
                final_scores = proto_scores + residual_term

        pos = torch.arange(patch.shape[0], device=device)
        pos_weights = weights[pos, pos]
        pos_reasoning = reasoning[pos, pos]
        if args.concept_family_weight > 0 and queries_all is not None:
            batch_queries = [queries_all[int(i)] for i in batch_idx.detach().cpu().tolist()]
            concept_ids = concept_ids_for_queries(batch_queries, compiled_concept_patterns).to(device)
            loss_concept_family, concept_family_used = concept_family_consistency_loss(
                pos_weights,
                concept_ids,
                args.concept_family_min_count,
            )
        else:
            loss_concept_family = torch.zeros((), device=device)
            concept_family_used = torch.zeros((), device=device)
            concept_ids = None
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
        ) and queries_all is not None:
            if concept_ids is None:
                batch_queries = [queries_all[int(i)] for i in batch_idx.detach().cpu().tolist()]
                concept_ids = concept_ids_for_queries(batch_queries, compiled_concept_patterns).to(device)
            batch_queries = [queries_all[int(i)] for i in batch_idx.detach().cpu().tolist()]
            concept_hits = concept_multihot_for_queries(batch_queries, compiled_concept_patterns)
            if args.concept_bank_mode == "multi_allowed":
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
                loss_concept_bank, loss_concept_bank_balance, concept_bank_used = concept_subbank_loss(
                    pos_weights,
                    concept_ids,
                    concept_bank,
                    args.concept_family_min_count,
                )
                concept_bank_allowed_mass = 1.0 - loss_concept_bank.detach()
                loss_concept_residual_cap = torch.zeros((), device=device)
                loss_concept_bank_coverage = torch.zeros((), device=device)
                loss_concept_bank_count = torch.zeros((), device=device)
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
            }

        loss_match = contrastive_loss(final_scores / args.score_temperature)
        loss_proto_aux = contrastive_loss(proto_scores / args.score_temperature)
        loss_residual_penalty = residual_term.abs().mean()
        loss_ground = F.kl_div(pos_reasoning.clamp_min(1e-8).log(), teacher, reduction="batchmean")
        ev = evidence_losses(weights, beta, sim, teacher, args)
        raw_q = sim.max(dim=1).values
        active_q = (pos_weights * raw_q).sum(-1)
        loss_q_margin = (pos_weights * F.relu(args.q_margin - raw_q).pow(2)).sum(-1).mean()
        loss_q_reward = -active_q.mean()
        entropy = -(pos_weights * pos_weights.clamp_min(1e-8).log()).sum(-1).mean()
        mean_usage = pos_weights.mean(dim=0)
        balance = (mean_usage * mean_usage.clamp_min(1e-8).log()).sum() + np.log(mean_usage.numel())
        route_decorrelation = route_decorrelation_loss(pos_weights, text, args.route_decorrelation_threshold)
        proto = F.normalize(model.prototypes, dim=-1)
        gram = proto @ proto.t()
        diversity = (gram - torch.eye(gram.shape[0], device=device)).pow(2).mean()
        top_vals = torch.topk(
            sim.reshape(-1, sim.shape[-1]),
            k=min(args.compactness_topk, sim.shape[0] * sim.shape[1]),
            dim=0,
        ).values
        compactness = (1.0 - top_vals).mean()

        loss = (
            args.match_weight * loss_match
            + args.proto_match_aux_weight * loss_proto_aux
            + args.ground_weight * loss_ground
            + args.active_overlap_weight * ev["active_overlap"]
            + args.low_suppression_weight * ev["low_suppression"]
            + args.high_pull_weight * ev["high_pull"]
            + args.q_margin_weight * loss_q_margin
            + args.q_reward_weight * loss_q_reward
            + args.sparse_weight * entropy
            + args.balance_weight * balance
            + args.route_decorrelation_weight * route_decorrelation
            + args.diversity_weight * diversity
            + args.compactness_weight * compactness
            + args.residual_penalty_weight * loss_residual_penalty
            + args.concept_family_weight * loss_concept_family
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
        )

        if args.kd_weight > 0:
            teacher_scores = teacher_scores_batch(args.itemizedclip_model, patch, text)
            loss_kd = kd_loss(final_scores, teacher_scores, args.kd_temperature)
            loss = loss + args.kd_weight * loss_kd
        else:
            loss_kd = torch.zeros((), device=device)

        if args.feature_kd_weight > 0:
            teacher_feat = teacher_positive_features(args.itemizedclip_model, patch, text)
            proto_feat = positive_composed_features(patch, beta, pos_weights)
            loss_feature_kd = (1.0 - F.cosine_similarity(proto_feat, teacher_feat, dim=-1)).mean()
            loss = loss + args.feature_kd_weight * loss_feature_kd
        else:
            loss_feature_kd = torch.zeros((), device=device)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            model.prototypes.copy_(F.normalize(model.prototypes, dim=-1))

        if args.projection_every and step > 0 and step % args.projection_every == 0 and args.evidence_projection:
            patch_proj, teacher_proj = pooled_subset(train_idx, args.projection_sample)
            project_prototypes_to_teacher_evidence(model, patch_proj, teacher_proj, args, device)
        elif args.projection_every and step > 0 and step % args.projection_every == 0:
            patch_proj, _ = pooled_subset(train_idx, args.projection_sample)
            project_prototypes_to_data(model, patch_proj.to(device), args.projection_topk)

        if step % args.log_every == 0 or step == args.steps - 1:
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "match": float(loss_match.detach().cpu()),
                    "proto_aux": float(loss_proto_aux.detach().cpu()),
                    "residual_penalty": float(loss_residual_penalty.detach().cpu()),
                    "residual_abs_mean": float(residual_term.detach().abs().mean().cpu()),
                    "proto_abs_mean": float(proto_scores.detach().abs().mean().cpu()),
                    "ground": float(loss_ground.detach().cpu()),
                    "active_overlap": float(ev["active_overlap"].detach().cpu()),
                    "low_suppression": float(ev["low_suppression"].detach().cpu()),
                    "high_pull": float(ev["high_pull"].detach().cpu()),
                    "q_margin": float(loss_q_margin.detach().cpu()),
                    "q_reward": float(loss_q_reward.detach().cpu()),
                    "kd": float(loss_kd.detach().cpu()),
                    "feature_kd": float(loss_feature_kd.detach().cpu()),
                    "entropy": float(entropy.detach().cpu()),
                    "balance": float(balance.detach().cpu()),
                    "route_decorrelation": float(route_decorrelation.detach().cpu()),
                    "diversity": float(diversity.detach().cpu()),
                    "compactness": float(compactness.detach().cpu()),
                    "concept_family": float(loss_concept_family.detach().cpu()),
                    "concept_family_used_batch": float(concept_family_used.detach().cpu()),
                    "concept_bank": float(loss_concept_bank.detach().cpu()),
                    "concept_bank_balance": float(loss_concept_bank_balance.detach().cpu()),
                    "concept_residual_cap": float(loss_concept_residual_cap.detach().cpu()),
                    "concept_bank_coverage": float(loss_concept_bank_coverage.detach().cpu()),
                    "concept_bank_count": float(loss_concept_bank_count.detach().cpu()),
                    "concept_bank_used_batch": float(concept_bank_used.detach().cpu()),
                    "concept_bank_allowed_mass_batch": float(concept_bank_allowed_mass.detach().cpu()),
                    "concept_bank_min_hit_mass_batch": float(concept_bank_min_hit_mass.detach().cpu()),
                    "concept_bank_hit_count_batch": float(concept_bank_hit_count.detach().cpu()),
                    "concept_bank_active_hit_count_batch": float(concept_bank_active_hit_count.detach().cpu()),
                    "family_separation": float(family_losses["family_separation"].detach().cpu()),
                    "family_extent": float(family_losses["family_extent"].detach().cpu()),
                    "family_nonhit": float(family_losses["family_nonhit"].detach().cpu()),
                    "family_profile": float(family_losses["family_profile"].detach().cpu()),
                    "family_shared_bg_item": float(family_losses["family_shared_bg_item"].detach().cpu()),
                    "active_count_batch": float(ev["active_count"].detach().cpu()),
                    "active_q_mean_batch": float(active_q.detach().mean().cpu()),
                    "low_q_active_rate_batch": float(
                        (((pos_weights > 1e-3) & (raw_q < args.q_margin)).float().sum()
                         / (pos_weights > 1e-3).float().sum().clamp_min(1.0)).detach().cpu()
                    ),
                    "active_overlap_mean_batch": float(ev["active_overlap_mean"].detach().cpu()),
                    "low_sim_mean_batch": float(ev["low_sim_mean"].detach().cpu()),
                }
            )
    return model, history, residual_adapter


@torch.inference_mode()
def project_prototypes_to_teacher_evidence(model, patch_cpu, teacher_cpu, args, device):
    sample_idx = torch.randperm(patch_cpu.shape[0])[: min(args.projection_sample, patch_cpu.shape[0])]
    patch = F.normalize(patch_cpu[sample_idx].to(device), dim=-1)
    teacher = teacher_cpu[sample_idx].to(device)
    high_k = max(1, int(round(patch.shape[1] * args.projection_high_frac)))
    high_idx = torch.topk(teacher, k=high_k, dim=-1, largest=True).indices
    gather_idx = high_idx.unsqueeze(-1).expand(-1, -1, patch.shape[-1])
    evidence_patches = patch.gather(1, gather_idx).reshape(-1, patch.shape[-1])
    evidence_patches = F.normalize(evidence_patches, dim=-1)

    protos = F.normalize(model.prototypes, dim=-1)
    sim = evidence_patches @ protos.t()
    new_protos = []
    for proto_id in range(protos.shape[0]):
        k = min(args.projection_topk, sim.shape[0])
        idx = torch.topk(sim[:, proto_id], k=k).indices
        new_protos.append(F.normalize(evidence_patches[idx].mean(dim=0), dim=0))
    model.prototypes.copy_(torch.stack(new_protos, dim=0))


@torch.inference_mode()
def extra_eval(model, data, indices, args, device):
    overlaps = []
    lows = []
    active_counts = []
    for start in range(0, len(indices), args.eval_batch_size):
        end = min(start + args.eval_batch_size, len(indices))
        idx = indices[start:end]
        p = region_pool_features(data["patch_features"][idx].to(device), args.region_size)
        t = data["text_features"][idx].to(device)
        teach = region_pool_maps(data["teacher_attn"][idx].to(device), args.region_size)
        _, weights, _, beta, sim = model(p, t)
        ev = evidence_losses(weights, beta, sim, teach, args)
        overlaps.append(ev["active_overlap_mean"].detach().cpu())
        lows.append(ev["low_sim_mean"].detach().cpu())
        active_counts.append(ev["active_count"].detach().cpu())
    return {
        "active_overlap_mean": float(torch.stack(overlaps).mean().item()),
        "low_sim_mean": float(torch.stack(lows).mean().item()),
        "active_count": float(torch.stack(active_counts).mean().item()),
    }


@torch.inference_mode()
def chunked_local_eval(model, data, indices, args, device):
    ground_cos = []
    ground_l1 = []
    active_count = []
    effective_k = []
    active_q = []
    low_q_active = []
    used = torch.zeros(model.prototypes.shape[0])
    for start in range(0, len(indices), args.eval_batch_size):
        end = min(start + args.eval_batch_size, len(indices))
        idx = indices[start:end]
        patch = region_pool_features(data["patch_features"][idx].to(device), args.region_size)
        text = data["text_features"][idx].to(device)
        teacher = region_pool_maps(data["teacher_attn"][idx].to(device), args.region_size)
        _, weights, reasoning, _, sim = model(patch, text)
        local = torch.arange(end - start, device=device)
        pos = weights[local, local]
        maps = reasoning[local, local]
        raw_q = sim.max(dim=1).values
        active = pos > 1e-3
        ground_cos.append(F.cosine_similarity(maps, teacher, dim=-1).detach().cpu())
        ground_l1.append((maps - teacher).abs().sum(-1).detach().cpu())
        active_count.append(active.sum(-1).float().detach().cpu())
        effective_k.append(torch.exp(-(pos * pos.clamp_min(1e-8).log()).sum(-1)).detach().cpu())
        active_q.append((pos * raw_q).sum(-1).detach().cpu())
        low_q_active.append(
            (((active & (raw_q < args.q_margin)).float().sum(-1) / active.float().sum(-1).clamp_min(1.0))).detach().cpu()
        )
        used += pos.detach().cpu().sum(0)
    return {
        "ground_cos": float(torch.cat(ground_cos).mean().item()),
        "ground_l1": float(torch.cat(ground_l1).mean().item()),
        "active_count": float(torch.cat(active_count).mean().item()),
        "effective_k": float(torch.cat(effective_k).mean().item()),
        "active_q_mean": float(torch.cat(active_q).mean().item()),
        "low_q_active_rate": float(torch.cat(low_q_active).mean().item()),
        "used_prototypes": int((used > 0.01).sum().item()),
    }


def save_loss_plot(history, path):
    keys = ["match", "ground", "active_overlap", "low_suppression", "high_pull", "entropy", "route_decorrelation"]
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = [row["step"] for row in history]
    for key in keys:
        ax.plot(xs, [row[key] for row in history], label=key)
    ax.legend(fontsize=8)
    ax.set_xlabel("step")
    ax.set_title("Strong prototype training losses")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "query_manifest_itemized_cc03m_all_available.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "itemizedclip_natural.pt")
    parser.add_argument("--feature-cache", type=Path, default=ROOT / "outputs" / "natural_strong_proto_m256_all" / "features.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "natural_strong_proto_m256_all")
    parser.add_argument("--max-images", type=int, default=10000)
    parser.add_argument("--train-frac", type=float, default=0.85)
    parser.add_argument("--split", choices=["image", "pair"], default="image")
    parser.add_argument("--region-size", type=int, default=2)
    parser.add_argument("--model-type", choices=["composed", "pip", "enhanced"], default="composed")
    parser.add_argument("--num-prototypes", type=int, default=256)
    parser.add_argument("--proto-temperature", type=float, default=0.07)
    parser.add_argument("--route-topk", type=int, default=0)
    parser.add_argument("--route-normalizer", choices=["sparsemax", "softmax", "positive"], default="sparsemax")
    parser.add_argument("--evidence-enhance", choices=["none", "mlp", "gated", "attn_refine", "query_gated"], default="mlp")
    parser.add_argument("--compact-evidence-modules", action="store_true")
    parser.add_argument("--enhance-gamma", type=float, default=0.25)
    parser.add_argument("--enhance-hidden-mult", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--match-weight", type=float, default=1.0)
    parser.add_argument("--proto-match-aux-weight", type=float, default=0.0)
    parser.add_argument("--ground-weight", type=float, default=0.8)
    parser.add_argument("--active-overlap-weight", type=float, default=0.45)
    parser.add_argument("--low-suppression-weight", type=float, default=0.25)
    parser.add_argument("--high-pull-weight", type=float, default=0.15)
    parser.add_argument("--q-margin", type=float, default=0.08)
    parser.add_argument("--q-margin-weight", type=float, default=0.0)
    parser.add_argument("--q-reward-weight", type=float, default=0.0)
    parser.add_argument("--q-gate-scale", type=float, default=0.0)
    parser.add_argument("--q-gate-margin", type=float, default=0.0)
    parser.add_argument("--q-gate-mode", choices=["add", "soft", "hard"], default="add")
    parser.add_argument("--presence-margin", type=float, default=0.0)
    parser.add_argument("--kd-weight", type=float, default=0.0)
    parser.add_argument("--kd-temperature", type=float, default=0.07)
    parser.add_argument("--feature-kd-weight", type=float, default=0.0)
    parser.add_argument(
        "--residual-mode",
        choices=[
            "none",
            "token_max",
            "token_lse",
            "token_mean",
            "teacher_score",
            "feature_attn",
            "feature_attn_orth",
            "feature_attn_learned",
        ],
        default="none",
    )
    parser.add_argument("--residual-alpha", type=float, default=0.0)
    parser.add_argument("--residual-temperature", type=float, default=0.07)
    parser.add_argument("--residual-penalty-weight", type=float, default=0.0)
    parser.add_argument("--sparse-weight", type=float, default=0.012)
    parser.add_argument("--balance-weight", type=float, default=0.0)
    parser.add_argument("--route-decorrelation-weight", type=float, default=0.0)
    parser.add_argument("--route-decorrelation-threshold", type=float, default=0.18)
    parser.add_argument("--diversity-weight", type=float, default=0.04)
    parser.add_argument("--compactness-weight", type=float, default=0.02)
    parser.add_argument("--compactness-topk", type=int, default=96)
    parser.add_argument("--concept-family-weight", type=float, default=0.0)
    parser.add_argument("--concept-family-min-count", type=int, default=2)
    parser.add_argument("--concept-patterns", type=str, default="")
    parser.add_argument("--concept-bank-weight", type=float, default=0.0)
    parser.add_argument("--concept-bank-balance-weight", type=float, default=0.0)
    parser.add_argument("--concept-bank-size", type=int, default=32)
    parser.add_argument("--concept-bank-mode", choices=["first_match", "multi_allowed"], default="first_match")
    parser.add_argument("--concept-residual-bank-size", type=int, default=0)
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
    parser.add_argument("--low-attention-frac", type=float, default=0.45)
    parser.add_argument("--high-attention-frac", type=float, default=0.20)
    parser.add_argument("--low-sim-margin", type=float, default=0.10)
    parser.add_argument("--project-init", action="store_true")
    parser.add_argument("--evidence-projection", action="store_true")
    parser.add_argument("--projection-every", type=int, default=800)
    parser.add_argument("--projection-topk", type=int, default=96)
    parser.add_argument("--projection-sample", type=int, default=4096)
    parser.add_argument("--projection-batch-size", type=int, default=512)
    parser.add_argument("--projection-high-frac", type=float, default=0.20)
    parser.add_argument("--score-temperature", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--save-heavy-visuals", action="store_true")
    parser.add_argument("--chunked-final-eval", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_or_extract_features(args, device)
    train_idx, test_idx = split_indices(data, args)
    args.itemizedclip_model = None
    if args.kd_weight > 0 or args.feature_kd_weight > 0 or args.residual_mode == "teacher_score":
        itemizedclip, _, _ = load_itemizedclip(args.checkpoint, device)
        args.itemizedclip_model = itemizedclip

    model, history, residual_adapter = train_strong(data, train_idx, args, device)
    ckpt = {
        "model_state": model.state_dict(),
        "residual_adapter_state": residual_adapter.state_dict() if residual_adapter is not None else None,
        "num_prototypes": args.num_prototypes,
        "dim": data["text_features"].shape[-1],
        "region_size": args.region_size,
        "model_type": args.model_type,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "itemizedclip_model"},
    }
    torch.save(ckpt, args.output_dir / "strong_checkpoint.pt")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    if args.chunked_final_eval:
        train_metrics = chunked_local_eval(model, data, train_idx, args, device)
        test_metrics = chunked_local_eval(model, data, test_idx, args, device)
        train_weights = None
        test_weights = None
    else:
        train_metrics, train_weights, _ = evaluate(model, data, train_idx, device)
        test_metrics, test_weights, _ = evaluate(model, data, test_idx, device)
    train_metrics.update(extra_eval(model, data, train_idx, args, device))
    test_metrics.update(extra_eval(model, data, test_idx, args, device))

    if args.save_heavy_visuals and test_weights is not None:
        save_prototype_contact_sheets(model, data, train_idx, args.output_dir / "prototype_contact_sheets", device, max_prototypes=48)
        save_query_explanations(model, data, test_idx, train_idx, args.output_dir / "query_explanations", device)
        save_weight_grid(data, test_idx, {"strong": test_weights}, args.output_dir / "test_sparse_weights.png")

    save_loss_plot(history, args.output_dir / "losses.png")
    summary = {
        "note": "Strong natural-image prototype model with aggregate grounding, active prototype attention overlap, low-attention suppression, high-attention pull, compactness, diversity, and sparse routing.",
        "num_images": len(data["images"]),
        "num_pairs": len(data["queries"]),
        "num_train": int(len(train_idx)),
        "num_test": int(len(test_idx)),
        "device": str(device),
        "checkpoint": str(args.output_dir / "strong_checkpoint.pt"),
        "config": ckpt["config"],
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "final_history": history[-1],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
