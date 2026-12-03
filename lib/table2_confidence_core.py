#!/usr/bin/env python3
"""Core methods for the Table 2 top-1 confidence benchmark.

Confidence methods are evaluated against the top-1 correctness label produced
by their declared retriever. The main comparison uses deterministic cosine;
vMF-CLIP additionally reports a separate native-PPK retrieval block.
"""
from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


EPS = 1e-8


def binary_auroc(confidence: torch.Tensor, correct: torch.Tensor) -> float:
    """Tie-aware Mann-Whitney AUROC for confidence predicting correctness."""
    scores = confidence.detach().double().flatten().cpu()
    labels = correct.detach().bool().flatten().cpu()
    finite = torch.isfinite(scores)
    scores, labels = scores[finite], labels[finite]
    n_pos = int(labels.sum())
    n_neg = int(labels.numel()) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = torch.argsort(scores, stable=True)
    sorted_scores = scores[order]
    ranks = torch.empty(scores.numel(), dtype=torch.float64)
    start = 0
    while start < scores.numel():
        stop = start + 1
        while stop < scores.numel() and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    rank_sum = ranks[labels].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def retrieval_metrics(ranks: torch.Tensor) -> dict[str, float]:
    ranks = ranks.detach().float().cpu()
    return {
        "R@1": float((ranks <= 1).float().mean()),
        "R@5": float((ranks <= 5).float().mean()),
        "R@10": float((ranks <= 10).float().mean()),
        "MRR": float((1.0 / ranks).mean()),
        "MedianRank": float(ranks.median()),
    }


@torch.no_grad()
def score_top1_details(
    score_chunk_fn: Callable[[int, int], torch.Tensor],
    query_count: int,
    candidate_count: int,
    positives: list[list[int]],
    query_norm: torch.Tensor,
    candidate_norm: torch.Tensor,
    *,
    entropy_scale: float = 1.0,
    chunk_size: int = 512,
) -> dict[str, torch.Tensor]:
    """Compute top-1 details from chunks of native retrieval logits."""
    if len(positives) != query_count:
        raise ValueError("positives must contain one entry per query.")
    if candidate_count < 1:
        raise ValueError("At least one candidate is required.")
    top1_idx = torch.empty(query_count, dtype=torch.long)
    top1_score = torch.empty(query_count)
    margin = torch.empty(query_count)
    entropy = torch.empty(query_count)
    ranks = torch.empty(query_count, dtype=torch.long)

    for start in range(0, query_count, chunk_size):
        stop = min(query_count, start + chunk_size)
        scores = score_chunk_fn(start, stop).detach().float()
        expected_shape = (stop - start, candidate_count)
        if tuple(scores.shape) != expected_shape:
            raise ValueError(
                f"score_chunk_fn returned {tuple(scores.shape)}; expected {expected_shape}."
            )
        top2 = scores.topk(k=min(2, scores.shape[1]), dim=1)
        entropy_logits = scores * float(entropy_scale)
        log_probs = entropy_logits - torch.logsumexp(entropy_logits, dim=1, keepdim=True)
        probs = log_probs.exp()
        entropy[start:stop] = -(probs * log_probs).sum(dim=1).cpu()
        top1_idx[start:stop] = top2.indices[:, 0].cpu()
        top1_score[start:stop] = top2.values[:, 0].cpu()
        if top2.values.shape[1] == 1:
            margin[start:stop] = 0.0
        else:
            margin[start:stop] = (top2.values[:, 0] - top2.values[:, 1]).cpu()

        scores_cpu = scores.cpu()
        for local_index in range(stop - start):
            positive_index = torch.as_tensor(positives[start + local_index], dtype=torch.long)
            best_positive = scores_cpu[local_index, positive_index].max()
            ranks[start + local_index] = int((scores_cpu[local_index] > best_positive).sum()) + 1

    correct = ranks.eq(1)
    selected_candidate_norm = candidate_norm.detach().float().cpu()[top1_idx]
    return {
        "top1_index": top1_idx,
        "rank": ranks,
        "correct": correct,
        "top1_score": top1_score,
        "score_margin": margin,
        "softmax_entropy": entropy,
        "negative_softmax_entropy": -entropy,
        "query_norm": query_norm.detach().float().cpu(),
        "candidate_norm": selected_candidate_norm,
    }


@torch.no_grad()
def cosine_top1_details(
    query_mu: torch.Tensor,
    candidate_mu: torch.Tensor,
    positives: list[list[int]],
    query_norm: torch.Tensor,
    candidate_norm: torch.Tensor,
    *,
    logit_scale: float = 1.0,
    chunk_size: int = 512,
) -> dict[str, torch.Tensor]:
    """Compute top-1 details from cosine logits at the model temperature."""
    query_mu = query_mu.float()
    candidate_mu = candidate_mu.float()
    details = score_top1_details(
        lambda start, stop: query_mu[start:stop] @ candidate_mu.T,
        query_count=query_mu.shape[0],
        candidate_count=candidate_mu.shape[0],
        positives=positives,
        query_norm=query_norm,
        candidate_norm=candidate_norm,
        entropy_scale=logit_scale,
        chunk_size=chunk_size,
    )
    details["top1_cosine"] = details["top1_score"]
    details["cosine_margin"] = details["score_margin"]
    return details


def pair_phi(
    query_kappa: torch.Tensor,
    candidate_kappa: torch.Tensor,
    resultant_ratio: Callable[[Any], Any],
) -> torch.Tensor:
    """Phi=(kq*kc/(kq+kc))*R(kq+kc), evaluated without similarity scores."""
    kq = query_kappa.detach().double().cpu()
    kc = candidate_kappa.detach().double().cpu()
    total = (kq + kc).clamp_min(EPS)
    r_value = torch.as_tensor(resultant_ratio(total.numpy()), dtype=torch.float64)
    return (kq * kc / total) * r_value


def top1_vote_consistency(top1_votes: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """Fraction of stochastic predictors voting for each query's modal top-1."""
    votes = torch.stack(top1_votes) if isinstance(top1_votes, list) else top1_votes
    votes = votes.detach().long().cpu()
    if votes.ndim != 2 or votes.shape[0] == 0:
        raise ValueError("top1_votes must have shape [predictor, query].")
    confidence = torch.empty(votes.shape[1], dtype=torch.float32)
    for query_index in range(votes.shape[1]):
        _, counts = torch.unique(votes[:, query_index], return_counts=True)
        confidence[query_index] = counts.max().float() / votes.shape[0]
    return confidence


@torch.no_grad()
def cosine_top1_indices(
    query_mu: torch.Tensor,
    candidate_mu: torch.Tensor,
    *,
    chunk_size: int = 512,
) -> torch.Tensor:
    parts = []
    for start in range(0, query_mu.shape[0], chunk_size):
        scores = query_mu[start : start + chunk_size].float() @ candidate_mu.float().T
        parts.append(scores.argmax(dim=1).cpu())
    return torch.cat(parts)


@torch.no_grad()
def adversarial_linear_confidence(
    query_mu: torch.Tensor,
    candidate_mu: torch.Tensor,
    *,
    chunk_size: int = 512,
) -> torch.Tensor:
    """First-order L2 distance required to cross the top-1/top-2 boundary.

    This is the vectorized form of ``adversarial_lin`` in the official uCLIP
    implementation. Inputs are normalized, but the formula remains valid if
    small numerical norm errors are present.
    """
    outputs: list[torch.Tensor] = []
    candidates = F.normalize(candidate_mu.float(), dim=-1)
    for start in range(0, query_mu.shape[0], chunk_size):
        query = F.normalize(query_mu[start : start + chunk_size].float(), dim=-1)
        scores = query @ candidates.T
        top2 = scores.topk(2, dim=1)
        c1 = candidates[top2.indices[:, 0]]
        c2 = candidates[top2.indices[:, 1]]
        margin = top2.values[:, 0] - top2.values[:, 1]
        gradient = (c1 - c2) - margin[:, None] * query
        outputs.append((margin / gradient.norm(dim=1).clamp_min(EPS)).cpu())
    return torch.cat(outputs)


def adversarial_pgd_confidence(
    query_mu: torch.Tensor,
    candidate_mu: torch.Tensor,
    *,
    step_size: float = 0.025,
    max_iter: int = 50,
) -> torch.Tensor:
    """Official uCLIP-style PGD distance needed to change top-1 retrieval."""
    device = query_mu.device
    gallery = candidate_mu.detach().float().to(device)
    outputs = []
    for query in query_mu.float():
        q0 = query.detach()
        with torch.no_grad():
            original_top1 = int(F.cosine_similarity(q0[None], gallery, dim=1).argmax())
        q_adv = q0.clone().requires_grad_(True)
        for _ in range(max_iter):
            similarities = F.cosine_similarity(q_adv[None], gallery, dim=1)
            if int(similarities.argmax()) != original_top1:
                break
            runner_up = similarities.clone()
            runner_up[original_top1] = -1e4
            loss = similarities[original_top1] - runner_up.max()
            gradient = torch.autograd.grad(loss, q_adv)[0]
            if not torch.isfinite(gradient).all() or float(gradient.norm()) == 0.0:
                break
            q_adv = (q_adv - step_size * gradient / gradient.norm()).detach().requires_grad_(True)
        outputs.append((q_adv.detach() - q0).norm().cpu())
    return torch.stack(outputs)


def _stratified_folds(labels: torch.Tensor, folds: int, seed: int) -> torch.Tensor:
    labels = labels.detach().bool().cpu()
    assignment = torch.empty(labels.numel(), dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    for value in (False, True):
        indices = torch.where(labels == value)[0]
        indices = indices[torch.randperm(indices.numel(), generator=generator)]
        assignment[indices] = torch.arange(indices.numel()) % folds
    return assignment


def _fit_logistic_regression(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    weight_decay: float,
    max_iter: int,
) -> torch.Tensor:
    x = features.detach().double().cpu()
    y = labels.detach().double().cpu()
    design = torch.cat((x, torch.ones(x.shape[0], 1, dtype=x.dtype)), dim=1)
    weights = torch.zeros(design.shape[1], dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(design @ weights, y)
        loss = loss + 0.5 * weight_decay * weights[:-1].square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weights.detach()


def norm_probe_oof(
    query_norm: torch.Tensor,
    candidate_norm: torch.Tensor,
    correct: torch.Tensor,
    *,
    folds: int = 5,
    seed: int = 0,
    weight_decay: float = 1e-3,
    max_iter: int = 100,
) -> torch.Tensor:
    """Out-of-fold logistic probe using only log query/candidate norms."""
    labels = correct.detach().bool().cpu()
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    folds = min(int(folds), n_pos, n_neg)
    if folds < 2:
        raise ValueError("Norm probe requires at least two correct and two incorrect queries.")
    features = torch.stack(
        (
            query_norm.detach().double().cpu().clamp_min(EPS).log(),
            candidate_norm.detach().double().cpu().clamp_min(EPS).log(),
        ),
        dim=1,
    )
    fold_ids = _stratified_folds(labels, folds, seed)
    predictions = torch.empty(labels.numel(), dtype=torch.float64)
    for fold in range(folds):
        train = fold_ids != fold
        test = ~train
        mean = features[train].mean(dim=0)
        std = features[train].std(dim=0, unbiased=False).clamp_min(EPS)
        train_x = (features[train] - mean) / std
        test_x = (features[test] - mean) / std
        weights = _fit_logistic_regression(
            train_x, labels[train], weight_decay=weight_decay, max_iter=max_iter
        )
        design = torch.cat((test_x, torch.ones(test_x.shape[0], 1, dtype=test_x.dtype)), dim=1)
        predictions[test] = torch.sigmoid(design @ weights)
    return predictions.float()


class ProbVLMMLP(nn.Module):
    """Three-layer residual adapter used by the official ProbVLM code."""

    def __init__(self, dim: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.mean_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.inv_alpha_head = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU()
        )
        self.beta_head = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU()
        )

    def forward(self, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.trunk(embedding) + embedding
        return self.mean_head(hidden), self.inv_alpha_head(hidden), self.beta_head(hidden)


class ProbVLMAdapter(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.image = ProbVLMMLP(dim, hidden_dim, dropout)
        self.text = ProbVLMMLP(dim, hidden_dim, dropout)

    def forward(
        self, image_embedding: torch.Tensor, text_embedding: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        return self.image(image_embedding), self.text(text_embedding)


def generalized_gaussian_nll(
    mean: torch.Tensor,
    inv_alpha: torch.Tensor,
    beta_raw: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-4,
    official_code_approximation: bool = False,
) -> torch.Tensor:
    inv_alpha = inv_alpha + eps
    beta = beta_raw + eps
    residual = (mean - target).abs()
    if official_code_approximation:
        data_term = (residual * inv_alpha * beta).clamp(1e-4, 1e3)
    else:
        data_term = (residual * inv_alpha).clamp_min(eps).pow(beta.clamp(0.1, 5.0))
    nll = data_term - inv_alpha.log() + torch.lgamma(beta.reciprocal()) - beta.log()
    return nll.mean()


def probvlm_training_loss(
    image_prediction: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    text_prediction: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    image_target: torch.Tensor,
    text_target: torch.Tensor,
    *,
    cross_modal_weight: float = 1e-4,
    l1_weight: float = 1.0,
    nll_weight: float = 1e-4,
    official_code_approximation: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    def objective(prediction: tuple[torch.Tensor, ...], target: torch.Tensor) -> torch.Tensor:
        mean, inv_alpha, beta = prediction
        return l1_weight * F.l1_loss(mean, target) + nll_weight * generalized_gaussian_nll(
            mean, inv_alpha, beta, target,
            official_code_approximation=official_code_approximation,
        )

    image_intra = objective(image_prediction, image_target)
    text_intra = objective(text_prediction, text_target)
    image_to_text = objective(image_prediction, text_target)
    text_to_image = objective(text_prediction, image_target)
    total = image_intra + text_intra + cross_modal_weight * (image_to_text + text_to_image)
    components = {
        "image_intra": float(image_intra.detach()),
        "text_intra": float(text_intra.detach()),
        "cross": float((image_to_text + text_to_image).detach()),
    }
    return total, components


def generalized_gaussian_variance(
    inv_alpha: torch.Tensor, beta_raw: torch.Tensor
) -> torch.Tensor:
    """Per-dimension aleatoric variance from ProbVLM Eq. (9)."""
    alpha = (inv_alpha + 1e-5).reciprocal().clamp(1e-4, 5.0)
    beta = (beta_raw + 0.1).clamp(0.1, 5.0)
    return alpha.square() * torch.exp(torch.lgamma(3.0 / beta) - torch.lgamma(1.0 / beta))


@torch.no_grad()
def probvlm_uncertainty(
    tower: ProbVLMMLP,
    embeddings: torch.Tensor,
    *,
    mc_passes: int = 15,
    dropout: float = 0.3,
) -> dict[str, torch.Tensor]:
    """Return scalar aleatoric, epistemic, and total uncertainty per sample."""
    tower.eval()
    for module in tower.modules():
        if isinstance(module, nn.Dropout):
            module.p = dropout
            module.train()
    means, aleatoric = [], []
    for _ in range(mc_passes):
        mean, inv_alpha, beta = tower(embeddings)
        means.append(mean)
        aleatoric.append(generalized_gaussian_variance(inv_alpha, beta))
    mean_stack = torch.stack(means)
    aleatoric_value = torch.stack(aleatoric).mean(dim=0).mean(dim=1)
    epistemic_value = mean_stack.var(dim=0, unbiased=False).mean(dim=1)
    return {
        "aleatoric": aleatoric_value.cpu(),
        "epistemic": epistemic_value.cpu(),
        "total": (aleatoric_value + epistemic_value).cpu(),
    }


def load_probvlm_adapter(
    path: str,
    *,
    dim: int,
    device: torch.device,
) -> tuple[ProbVLMAdapter, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    metadata = checkpoint if isinstance(checkpoint, dict) else {}
    state_dict = metadata.get("adapter", metadata.get("state_dict", checkpoint))
    hidden_dim = int(metadata.get("hidden_dim", 256))
    dropout = float(metadata.get("dropout", 0.1))
    adapter = ProbVLMAdapter(dim, hidden_dim, dropout)
    adapter.load_state_dict(state_dict)
    adapter.to(device).eval()
    return adapter, metadata
