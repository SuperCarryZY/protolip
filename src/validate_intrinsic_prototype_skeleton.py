import argparse
import json
import os
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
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

from flair.factory import create_model_and_transforms, get_tokenizer, load_checkpoint  # noqa: E402


class ArgsShim:
    use_flair_loss = True


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_manifest(path: Path, max_images: int):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if len(rows) >= max_images:
                break
            row = json.loads(line)
            image_path = Path(row["image"])
            if not image_path.is_absolute():
                image_path = path.parent / image_path
            queries = [q for q in row["queries"] if isinstance(q, str) and q.strip()]
            if image_path.exists() and queries:
                rows.append(
                    {
                        "image": str(image_path.resolve()),
                        "queries": queries,
                        "source_key": row.get("source_key", image_path.stem),
                    }
                )
    return rows


def load_itemizedclip(checkpoint: Path, device: torch.device):
    model, _, preprocess = create_model_and_transforms(
        "ViT-B-16-ItemizedCLIP",
        pretrained=None,
        precision="fp32",
        device=device,
        output_dict=True,
        args=ArgsShim(),
    )
    incompatible = load_checkpoint(model, str(checkpoint), strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(f"checkpoint incompatible keys: {incompatible}")
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    tokenizer = get_tokenizer("ViT-B-16-ItemizedCLIP")
    return model, preprocess, tokenizer


@torch.inference_mode()
def extract_features(model, preprocess, tokenizer, rows, device: torch.device, include_text_tokens: bool = False):
    images = []
    queries = []
    image_ids = []
    text_features = []
    text_token_features = []
    text_token_masks = []
    patch_features = []
    teacher_attn = []

    for row in tqdm(rows, desc="extract ItemizedCLIP features"):
        image = Image.open(row["image"]).convert("RGB")
        image_tensor = preprocess(image).unsqueeze(0).to(device)
        text = tokenizer(row["queries"]).to(device)
        if include_text_tokens:
            global_image_token, local_image_tokens = model.encode_image(image_tensor, normalize=False)
            _global_image_token, img_tokens = model.image_post(global_image_token), model.image_post(local_image_tokens)
            global_text_token, local_text_tokens = model.encode_text(text, normalize=False)
            global_text_token = model.text_post(global_text_token)
            local_text_tokens = model.text_post(local_text_tokens)
            out = {
                "image_tokens": img_tokens,
                "text_features": global_text_token,
                "local_text_tokens": local_text_tokens,
            }
        else:
            out = model(image_tensor, text)
        img_tokens = F.normalize(out["image_tokens"][0], dim=-1).cpu()
        txt = F.normalize(out["text_features"], dim=-1)
        local_txt = None
        token_mask = None
        if include_text_tokens:
            local_txt = F.normalize(out["local_text_tokens"], dim=-1).cpu()
            token_mask = text.ne(0).cpu()
        _, attn = model.visual_proj(
            txt.unsqueeze(0),
            out["image_tokens"],
            out["image_tokens"],
            output_attn_weights=True,
            average_attn_weights=True,
        )
        attn = attn.squeeze(0)
        attn = attn[:, : img_tokens.shape[0]]
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        image_index = len(images)
        images.append(row["image"])
        patch_features.append(img_tokens)
        for query_idx, query in enumerate(row["queries"]):
            queries.append(query)
            image_ids.append(image_index)
            text_features.append(txt[query_idx].cpu())
            if include_text_tokens:
                text_token_features.append(local_txt[query_idx])
                text_token_masks.append(token_mask[query_idx])
            teacher_attn.append(attn[query_idx].cpu())

    result = {
        "images": images,
        "queries": queries,
        "image_ids": torch.tensor(image_ids, dtype=torch.long),
        "text_features": torch.stack(text_features),
        "patch_features": torch.stack(patch_features),
        "teacher_attn": torch.stack(teacher_attn),
    }
    if include_text_tokens:
        result["text_token_features"] = torch.stack(text_token_features)
        result["text_token_mask"] = torch.stack(text_token_masks)
    return result


def sparsemax(logits: torch.Tensor, dim: int = -1):
    z = logits - logits.max(dim=dim, keepdim=True).values
    zs = torch.sort(z, descending=True, dim=dim).values
    range_shape = [1] * z.ndim
    range_shape[dim] = z.shape[dim]
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype).view(range_shape)
    bound = 1 + k * zs
    cumulative = torch.cumsum(zs, dim=dim)
    is_gt = bound > cumulative
    k_z = is_gt.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = (cumulative.gather(dim, k_z - 1) - 1) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0)


def region_pool_features(patch_features: torch.Tensor, region_size: int):
    if region_size <= 1:
        return patch_features
    bsz, num_patches, dim = patch_features.shape
    side = int(round(num_patches**0.5))
    if side * side != num_patches:
        return patch_features
    grid = patch_features.reshape(bsz, side, side, dim)
    regions = []
    for y in range(side - region_size + 1):
        for x in range(side - region_size + 1):
            region = grid[:, y : y + region_size, x : x + region_size].reshape(bsz, -1, dim).mean(dim=1)
            regions.append(region)
    return F.normalize(torch.stack(regions, dim=1), dim=-1)


def region_pool_maps(patch_maps: torch.Tensor, region_size: int):
    if region_size <= 1:
        return patch_maps
    bsz, num_patches = patch_maps.shape
    side = int(round(num_patches**0.5))
    if side * side != num_patches:
        return patch_maps
    grid = patch_maps.reshape(bsz, side, side)
    regions = []
    for y in range(side - region_size + 1):
        for x in range(side - region_size + 1):
            region = grid[:, y : y + region_size, x : x + region_size].reshape(bsz, -1).mean(dim=1)
            regions.append(region)
    pooled = torch.stack(regions, dim=1)
    return pooled / pooled.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def heat_to_224(heat: np.ndarray):
    heat = heat.astype("float32")
    heat = heat / max(float(heat.max()), 1e-8)
    image = Image.fromarray((heat * 255).astype("uint8")).resize((224, 224), Image.BILINEAR)
    return np.asarray(image).astype("float32") / 255.0


class PrototypeMatcher(nn.Module):
    def __init__(
        self,
        dim: int,
        num_prototypes: int,
        proto_temperature: float = 0.07,
        route_topk: int = 0,
        q_gate_scale: float = 0.0,
        q_gate_margin: float = 0.0,
        q_gate_mode: str = "add",
    ):
        super().__init__()
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_prototypes, dim), dim=-1))
        self.logit_scale = nn.Parameter(torch.tensor(4.0))
        self.proto_temperature = proto_temperature
        self.route_topk = route_topk
        self.q_gate_scale = q_gate_scale
        self.q_gate_margin = q_gate_margin
        self.q_gate_mode = q_gate_mode

    def forward(self, patch_features: torch.Tensor, text_features: torch.Tensor):
        patches = F.normalize(patch_features, dim=-1)
        protos = F.normalize(self.prototypes, dim=-1)
        texts = F.normalize(text_features, dim=-1)

        sim = torch.einsum("bnd,md->bnm", patches, protos)
        beta = F.softmax(sim.transpose(1, 2) / self.proto_temperature, dim=-1)
        evidence = torch.einsum("bmn,bnd->bmd", beta, patches)
        evidence = F.normalize(evidence, dim=-1)

        q = torch.einsum("bmd,td->btm", evidence, texts) * self.logit_scale.exp().clamp(max=100)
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
        weights = sparsemax(q, dim=-1)
        composed = torch.einsum("btm,bmd->btd", weights, evidence)
        composed = F.normalize(composed, dim=-1)
        scores = torch.einsum("btd,td->bt", composed, texts)
        reasoning_maps = torch.einsum("btm,bmn->btn", weights, beta)
        reasoning_maps = reasoning_maps / reasoning_maps.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return scores, weights, reasoning_maps, beta, sim


class PIPStylePrototypeMatcher(nn.Module):
    def __init__(
        self,
        dim: int,
        num_prototypes: int,
        proto_temperature: float = 0.07,
        route_topk: int = 0,
        q_gate_scale: float = 0.0,
        q_gate_margin: float = 0.0,
        q_gate_mode: str = "add",
        presence_margin: float = 0.0,
    ):
        super().__init__()
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_prototypes, dim), dim=-1))
        self.logit_scale = nn.Parameter(torch.tensor(4.0))
        self.proto_temperature = proto_temperature
        self.route_topk = route_topk
        self.q_gate_scale = q_gate_scale
        self.q_gate_margin = q_gate_margin
        self.q_gate_mode = q_gate_mode
        self.presence_margin = presence_margin

    def forward(self, patch_features: torch.Tensor, text_features: torch.Tensor):
        patches = F.normalize(patch_features, dim=-1)
        protos = F.normalize(self.prototypes, dim=-1)
        texts = F.normalize(text_features, dim=-1)

        sim = torch.einsum("bnd,md->bnm", patches, protos)
        beta = F.softmax(sim.transpose(1, 2) / self.proto_temperature, dim=-1)
        evidence = torch.einsum("bmn,bnd->bmd", beta, patches)
        evidence = F.normalize(evidence, dim=-1)

        q_raw = sim.max(dim=1).values
        presence = F.relu(q_raw - float(getattr(self, "presence_margin", 0.0) or 0.0))
        align = torch.einsum("bmd,td->btm", evidence, texts)
        route_logits = align * self.logit_scale.exp().clamp(max=100)
        q_gate_scale = float(getattr(self, "q_gate_scale", 0.0) or 0.0)
        q_gate_margin = float(getattr(self, "q_gate_margin", 0.0) or 0.0)
        q_gate_mode = getattr(self, "q_gate_mode", "add")
        if q_gate_scale > 0:
            if q_gate_mode == "hard":
                route_logits = route_logits.masked_fill(q_raw[:, None, :] < q_gate_margin, -1e4)
            elif q_gate_mode == "soft":
                route_logits = route_logits + q_gate_scale * F.logsigmoid((q_raw[:, None, :] - q_gate_margin) / 0.01)
            else:
                route_logits = route_logits + q_gate_scale * (q_raw[:, None, :] - q_gate_margin)
        route_topk = int(getattr(self, "route_topk", 0) or 0)
        if 0 < route_topk < route_logits.shape[-1]:
            top_idx = torch.topk(route_logits, k=route_topk, dim=-1).indices
            sparse_logits = torch.full_like(route_logits, -1e4)
            route_logits = sparse_logits.scatter(-1, top_idx, route_logits.gather(-1, top_idx))
        routing = sparsemax(route_logits, dim=-1)

        signed_contribution = routing * presence[:, None, :] * align
        scores = signed_contribution.sum(dim=-1)

        weights = routing
        reasoning_maps = torch.einsum("btm,bmn->btn", weights, beta)
        reasoning_maps = reasoning_maps / reasoning_maps.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return scores, weights, reasoning_maps, beta, sim


@torch.inference_mode()
def project_prototypes_to_data(model: PrototypeMatcher, patch_features: torch.Tensor, topk: int = 64):
    patches = F.normalize(patch_features, dim=-1)
    flat = patches.reshape(-1, patches.shape[-1])
    protos = F.normalize(model.prototypes, dim=-1)
    k = min(topk, flat.shape[0])
    best_values = None
    best_indices = None
    # Preserve the global top-k projection while bounding the similarity matrix.
    for start in range(0, flat.shape[0], 8192):
        chunk_sim = flat[start : start + 8192] @ protos.t()
        chunk_k = min(k, chunk_sim.shape[0])
        chunk_values, chunk_indices = torch.topk(chunk_sim, k=chunk_k, dim=0)
        chunk_indices = chunk_indices + start
        if best_values is None:
            best_values = chunk_values
            best_indices = chunk_indices
            continue
        candidate_values = torch.cat((best_values, chunk_values), dim=0)
        candidate_indices = torch.cat((best_indices, chunk_indices), dim=0)
        keep = min(k, candidate_values.shape[0])
        best_values, selected = torch.topk(candidate_values, k=keep, dim=0)
        best_indices = candidate_indices.gather(0, selected)
    new_protos = []
    for proto_id in range(protos.shape[0]):
        idx = best_indices[:, proto_id]
        center = F.normalize(flat[idx].mean(dim=0), dim=0)
        new_protos.append(center)
    model.prototypes.copy_(torch.stack(new_protos, dim=0))


def contrastive_loss(scores: torch.Tensor):
    target = torch.arange(scores.shape[0], device=scores.device)
    return (F.cross_entropy(scores, target) + F.cross_entropy(scores.t(), target)) * 0.5


def train_one(data, indices, cfg, ground_weight: float, device: torch.device):
    dim = data["text_features"].shape[-1]
    model = PrototypeMatcher(dim, cfg.num_prototypes).to(device)
    model.region_size = cfg.region_size
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    patch = region_pool_features(data["patch_features"][indices].to(device), cfg.region_size)
    text = data["text_features"][indices].to(device)
    teacher = region_pool_maps(data["teacher_attn"][indices].to(device), cfg.region_size)

    if cfg.project_init:
        project_prototypes_to_data(model, patch, cfg.projection_topk)

    history = []
    for step in range(cfg.steps):
        batch_ids = torch.randperm(len(indices), device=device)[: cfg.batch_size]
        p = patch[batch_ids]
        t = text[batch_ids]
        ct = teacher[batch_ids]

        scores, weights, reasoning_maps, _, sim = model(p, t)
        loss_match = contrastive_loss(scores / cfg.score_temperature)
        cp = reasoning_maps.diagonal(dim1=0, dim2=1).t()
        loss_ground = F.kl_div(cp.clamp_min(1e-8).log(), ct, reduction="batchmean")
        entropy = -(weights.diagonal(dim1=0, dim2=1).t() * weights.diagonal(dim1=0, dim2=1).t().clamp_min(1e-8).log()).sum(-1).mean()
        proto = F.normalize(model.prototypes, dim=-1)
        gram = proto @ proto.t()
        diversity = (gram - torch.eye(gram.shape[0], device=device)).pow(2).mean()
        top_vals = torch.topk(sim.reshape(-1, sim.shape[-1]), k=min(cfg.compactness_topk, sim.shape[0] * sim.shape[1]), dim=0).values
        compactness = (1.0 - top_vals).mean()
        loss = (
            loss_match
            + ground_weight * loss_ground
            + cfg.sparse_weight * entropy
            + cfg.diversity_weight * diversity
            + cfg.compactness_weight * compactness
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if cfg.projection_every > 0 and step > 0 and step % cfg.projection_every == 0:
            project_prototypes_to_data(model, patch, cfg.projection_topk)

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "match": float(loss_match.detach().cpu()),
                    "ground": float(loss_ground.detach().cpu()),
                    "entropy": float(entropy.detach().cpu()),
                    "diversity": float(diversity.detach().cpu()),
                    "compactness": float(compactness.detach().cpu()),
                }
            )
    return model, history


@torch.inference_mode()
def evaluate(model, data, indices, device: torch.device):
    patch = region_pool_features(data["patch_features"][indices].to(device), getattr(model, "region_size", 1))
    text = data["text_features"][indices].to(device)
    teacher = region_pool_maps(data["teacher_attn"][indices].to(device), getattr(model, "region_size", 1))
    image_ids = data["image_ids"][indices]

    chunk = 64
    score_chunks = []
    pos_weights_chunks = []
    cp_chunks = []
    for start in range(0, len(indices), chunk):
        end = min(start + chunk, len(indices))
        scores_chunk, weights_chunk, reasoning_chunk, _, _ = model(patch[start:end], text)
        score_chunks.append(scores_chunk.cpu())
        local = torch.arange(end - start, device=device)
        global_pos = torch.arange(start, end, device=device)
        pos_weights_chunks.append(weights_chunk[local, global_pos].cpu())
        cp_chunks.append(reasoning_chunk[local, global_pos].cpu())
    scores = torch.cat(score_chunks, dim=0)
    pos_weights = torch.cat(pos_weights_chunks, dim=0)
    cp = torch.cat(cp_chunks, dim=0)

    labels = torch.arange(len(indices))
    i2t_top1 = (scores.argmax(dim=1) == labels).float().mean().item()
    t2i_top1 = (scores.argmax(dim=0) == labels).float().mean().item()
    ground_cos = F.cosine_similarity(cp, teacher.cpu(), dim=-1).mean().item()
    ground_l1 = (cp - teacher.cpu()).abs().sum(-1).mean().item()
    active_count = (pos_weights > 1e-3).sum(-1).float().mean().item()
    effective_k = torch.exp(-(pos_weights * pos_weights.clamp_min(1e-8).log()).sum(-1)).mean().item()
    usage = pos_weights.sum(0)
    used = int((usage > 0.01).sum().item())

    same_image_pairs = []
    for i in range(len(indices)):
        for j in range(i + 1, len(indices)):
            if int(image_ids[i]) != int(image_ids[j]):
                continue
            wi = pos_weights[i]
            wj = pos_weights[j]
            same_image_pairs.append(
                {
                    "i": int(indices[i]),
                    "j": int(indices[j]),
                    "weight_l1": float((wi - wj).abs().sum().item()),
                    "weight_cos": float(F.cosine_similarity(wi, wj, dim=0).item()),
                    "teacher_l1": float((teacher[i].cpu() - teacher[j].cpu()).abs().sum().item()),
                    "teacher_cos": float(F.cosine_similarity(teacher[i].cpu(), teacher[j].cpu(), dim=0).item()),
                }
            )
    pair_summary = {}
    if same_image_pairs:
        pair_summary = {
            "same_image_weight_l1": float(np.mean([p["weight_l1"] for p in same_image_pairs])),
            "same_image_weight_cos": float(np.mean([p["weight_cos"] for p in same_image_pairs])),
            "same_image_teacher_l1": float(np.mean([p["teacher_l1"] for p in same_image_pairs])),
            "same_image_teacher_cos": float(np.mean([p["teacher_cos"] for p in same_image_pairs])),
        }

    return {
        "i2t_top1": i2t_top1,
        "t2i_top1": t2i_top1,
        "ground_cos": ground_cos,
        "ground_l1": ground_l1,
        "active_count": active_count,
        "effective_k": effective_k,
        "used_prototypes": used,
        **pair_summary,
    }, pos_weights, cp


@torch.inference_mode()
def save_prototype_contact_sheets(model, data, indices, output_dir: Path, device: torch.device, max_prototypes: int = 24, examples_per_proto: int = 8):
    output_dir.mkdir(parents=True, exist_ok=True)
    region_size = getattr(model, "region_size", 1)
    patch = region_pool_features(data["patch_features"][indices].to(device), region_size)
    protos = F.normalize(model.prototypes, dim=-1)
    sim = torch.einsum("bnd,md->bnm", F.normalize(patch, dim=-1), protos).cpu()

    records = []
    num_prototypes = min(max_prototypes, sim.shape[-1])
    for proto_id in range(num_prototypes):
        flat_scores = sim[:, :, proto_id].reshape(-1)
        order = torch.argsort(flat_scores, descending=True)
        chosen = []
        seen_images = set()
        for flat_idx in order.tolist():
            pair_pos = flat_idx // sim.shape[1]
            patch_id = flat_idx % sim.shape[1]
            global_idx = int(indices[pair_pos])
            image_id = int(data["image_ids"][global_idx])
            if image_id in seen_images:
                continue
            seen_images.add(image_id)
            chosen.append((global_idx, image_id, patch_id, float(flat_scores[flat_idx].item())))
            if len(chosen) >= examples_per_proto:
                break

        records.append(
            {
                "prototype": proto_id,
                "examples": [
                    {
                        "pair_index": global_idx,
                        "image_id": image_id,
                    "patch_id": patch_id,
                    "patch_xy": [int(patch_id % int(round(sim.shape[1] ** 0.5))), int(patch_id // int(round(sim.shape[1] ** 0.5)))],
                        "similarity": score,
                        "query": data["queries"][global_idx],
                        "image": data["images"][image_id],
                    }
                    for global_idx, image_id, patch_id, score in chosen
                ],
            }
        )

        cols = 4
        rows = int(np.ceil(examples_per_proto / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.8 * rows), squeeze=False)
        for ax, (global_idx, image_id, patch_id, score) in zip(axes.reshape(-1), chosen):
            image = Image.open(data["images"][image_id]).convert("RGB").resize((224, 224))
            ax.imshow(image)
            side = int(round(patch.shape[1] ** 0.5))
            x = (patch_id % side) * 16
            y = (patch_id // side) * 16
            rect = plt.Rectangle((x, y), 16 * region_size, 16 * region_size, fill=False, edgecolor="red", linewidth=2.2)
            ax.add_patch(rect)
            title = f"s={score:.2f} idx={global_idx}\n{data['queries'][global_idx][:58]}"
            ax.set_title(title, fontsize=7)
            ax.axis("off")
        for ax in axes.reshape(-1)[len(chosen) :]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(output_dir / f"prototype_{proto_id:03d}.png", dpi=145)
        plt.close(fig)

    (output_dir / "prototype_examples.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


@torch.inference_mode()
def save_query_explanations(
    model,
    data,
    query_indices,
    train_indices,
    output_dir: Path,
    device: torch.device,
    top_prototypes: int = 4,
    max_queries: int = 12,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    train_patch = data["patch_features"][train_indices].to(device)
    region_size = getattr(model, "region_size", 1)
    train_patch = region_pool_features(train_patch, region_size)
    protos = F.normalize(model.prototypes, dim=-1)
    train_sim = torch.einsum("bnd,md->bnm", F.normalize(train_patch, dim=-1), protos).cpu()

    saved = []
    for out_i, global_idx in enumerate(query_indices[:max_queries]):
        global_idx = int(global_idx)
        patch = region_pool_features(data["patch_features"][global_idx : global_idx + 1].to(device), region_size)
        text = data["text_features"][global_idx : global_idx + 1].to(device)
        scores, weights, reasoning_maps, beta, _ = model(patch, text)
        w = weights[0, 0].cpu()
        beta = beta[0].cpu()
        cp = reasoning_maps[0, 0].cpu()

        active = torch.nonzero(w > 1e-3, as_tuple=False).flatten()
        if len(active) == 0:
            active = torch.topk(w, k=1).indices
        active = active[torch.argsort(w[active], descending=True)][:top_prototypes]

        image_id = int(data["image_ids"][global_idx])
        image = Image.open(data["images"][image_id]).convert("RGB").resize((224, 224))

        cols = 2 + len(active)
        fig, axes = plt.subplots(2, cols, figsize=(3.4 * cols, 6.3), squeeze=False)
        for ax in axes.reshape(-1):
            ax.axis("off")

        axes[0][0].imshow(image)
        axes[0][0].set_title(f"query\n{data['queries'][global_idx][:72]}", fontsize=8)

        side = int(round(cp.numel() ** 0.5))
        heat = heat_to_224(cp.reshape(side, side).numpy())
        axes[0][1].imshow(image)
        axes[0][1].imshow(heat, cmap="Reds", alpha=0.62, extent=(0, 224, 224, 0), vmin=0, vmax=1)
        axes[0][1].set_title("weighted prototype reasoning map", fontsize=8)

        axes[1][0].bar(np.arange(len(w)), w.numpy(), color="#3b6fb6")
        axes[1][0].set_title("sparse prototype weights", fontsize=8)
        axes[1][0].set_xticks([])

        explanation = {
            "query_index": global_idx,
            "query": data["queries"][global_idx],
            "image": data["images"][image_id],
            "score": float(scores[0, 0].cpu().item()),
            "active_prototypes": [],
        }

        for col_offset, proto_id_tensor in enumerate(active.tolist()):
            proto_id = int(proto_id_tensor)
            proto_heat = heat_to_224((w[proto_id] * beta[proto_id]).reshape(side, side).numpy())

            ax = axes[0][2 + col_offset]
            ax.imshow(image)
            ax.imshow(proto_heat, cmap="Reds", alpha=0.65, extent=(0, 224, 224, 0), vmin=0, vmax=1)
            ax.set_title(f"p{proto_id} weight={w[proto_id]:.2f}", fontsize=8)

            flat_scores = train_sim[:, :, proto_id].reshape(-1)
            best_flat = int(torch.argmax(flat_scores).item())
            pair_pos = best_flat // train_sim.shape[1]
            patch_id = best_flat % train_sim.shape[1]
            train_global_idx = int(train_indices[pair_pos])
            train_image_id = int(data["image_ids"][train_global_idx])
            proto_image = Image.open(data["images"][train_image_id]).convert("RGB").resize((224, 224))

            case_ax = axes[1][2 + col_offset]
            case_ax.imshow(proto_image)
            x = (patch_id % side) * 16
            y = (patch_id // side) * 16
            rect = plt.Rectangle((x, y), 16 * region_size, 16 * region_size, fill=False, edgecolor="red", linewidth=2.2)
            case_ax.add_patch(rect)
            case_ax.set_title(f"p{proto_id} case patch\ns={flat_scores[best_flat]:.2f}", fontsize=8)

            explanation["active_prototypes"].append(
                {
                    "prototype": proto_id,
                    "weight": float(w[proto_id].item()),
                    "case_pair_index": train_global_idx,
                    "case_patch_id": int(patch_id),
                    "case_patch_xy": [int(patch_id % side), int(patch_id // side)],
                    "case_similarity": float(flat_scores[best_flat].item()),
                    "case_query": data["queries"][train_global_idx],
                    "case_image": data["images"][train_image_id],
                }
            )

        fig.tight_layout()
        save_path = output_dir / f"query_{out_i:03d}_idx_{global_idx}.png"
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        explanation["visualization"] = str(save_path)
        saved.append(explanation)

    (output_dir / "query_explanations.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")


def save_weight_grid(data, indices, weights_by_run, output_path: Path, max_rows: int = 24):
    names = list(weights_by_run.keys())
    rows = min(max_rows, len(indices))
    fig, axes = plt.subplots(rows, len(names), figsize=(4.8 * len(names), 1.55 * rows), squeeze=False)
    for row_idx in range(rows):
        idx = int(indices[row_idx])
        query = data["queries"][idx]
        for col_idx, name in enumerate(names):
            ax = axes[row_idx][col_idx]
            w = weights_by_run[name][row_idx].numpy()
            ax.bar(np.arange(len(w)), w, color="#3b6fb6")
            ax.set_ylim(0, max(0.05, float(w.max()) * 1.15))
            ax.set_xticks([])
            if row_idx == 0:
                ax.set_title(name)
            if col_idx == 0:
                ax.set_ylabel(f"{idx}", rotation=0, labelpad=14)
                ax.text(0, 1.02, query[:76], transform=ax.transAxes, fontsize=7, va="bottom")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "query_manifest_itemized_cc03m.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "itemizedclip_natural.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "intrinsic_prototype_skeleton")
    parser.add_argument("--max-images", type=int, default=80)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--split", choices=["image", "pair"], default="image")
    parser.add_argument("--region-size", type=int, default=1)
    parser.add_argument("--num-prototypes", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--ground-weight", type=float, default=0.5)
    parser.add_argument("--sparse-weight", type=float, default=0.01)
    parser.add_argument("--diversity-weight", type=float, default=0.02)
    parser.add_argument("--compactness-weight", type=float, default=0.0)
    parser.add_argument("--compactness-topk", type=int, default=64)
    parser.add_argument("--project-init", action="store_true")
    parser.add_argument("--projection-every", type=int, default=0)
    parser.add_argument("--projection-topk", type=int, default=64)
    parser.add_argument("--score-temperature", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(args.manifest, args.max_images)
    itemizedclip, preprocess, tokenizer = load_itemizedclip(args.checkpoint, device)
    data = extract_features(itemizedclip, preprocess, tokenizer, rows, device)

    n = len(data["queries"])
    if args.split == "image":
        unique_images = torch.unique(data["image_ids"])
        image_perm = unique_images[torch.randperm(len(unique_images))]
        train_image_n = max(1, int(len(image_perm) * args.train_frac))
        train_images = set(int(v) for v in image_perm[:train_image_n].tolist())
        train_idx = torch.tensor([i for i, image_id in enumerate(data["image_ids"].tolist()) if int(image_id) in train_images], dtype=torch.long)
        test_idx = torch.tensor([i for i, image_id in enumerate(data["image_ids"].tolist()) if int(image_id) not in train_images], dtype=torch.long)
    else:
        perm = torch.randperm(n)
        train_n = max(8, int(n * args.train_frac))
        train_idx = perm[:train_n]
        test_idx = perm[train_n:]
    if len(test_idx) < 4:
        test_idx = train_idx[-min(16, len(train_idx)) :]

    runs = {}
    for name, gw in [("match_only", 0.0), ("match_plus_ground", args.ground_weight)]:
        model, history = train_one(data, train_idx, args, gw, device)
        torch.save(
            {
                "model_state": model.state_dict(),
                "num_prototypes": args.num_prototypes,
                "dim": data["text_features"].shape[-1],
                "region_size": args.region_size,
                "ground_weight": gw,
                "config": vars(args),
            },
            args.output_dir / f"{name}_checkpoint.pt",
        )
        train_metrics, train_weights, _ = evaluate(model, data, train_idx, device)
        test_metrics, test_weights, _ = evaluate(model, data, test_idx, device)
        save_prototype_contact_sheets(
            model,
            data,
            train_idx,
            args.output_dir / name / "prototype_contact_sheets",
            device,
        )
        save_query_explanations(
            model,
            data,
            test_idx,
            train_idx,
            args.output_dir / name / "query_explanations",
            device,
        )
        runs[name] = {
            "ground_weight": gw,
            "history": history,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "test_weights": test_weights,
        }

    summary = {
        "num_images": len(data["images"]),
        "num_pairs": n,
        "num_train": int(len(train_idx)),
        "num_test": int(len(test_idx)),
        "num_prototypes": args.num_prototypes,
        "region_size": args.region_size,
        "split": args.split,
        "device": str(device),
        "runs": {
            name: {
                "ground_weight": run["ground_weight"],
                "train_metrics": run["train_metrics"],
                "test_metrics": run["test_metrics"],
                "final_history": run["history"][-1],
            }
            for name, run in runs.items()
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, run in runs.items():
        (args.output_dir / f"{name}_history.json").write_text(json.dumps(run["history"], indent=2), encoding="utf-8")

    save_weight_grid(
        data,
        test_idx,
        {name: run["test_weights"] for name, run in runs.items()},
        args.output_dir / "test_sparse_weights.png",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
