from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F

try:
    import torch.distributed.nn
    from torch import distributed as dist

    has_distributed = True
except ImportError:
    has_distributed = False



def gather_features(
        image_features,
        text_features,
        image_kappa=None,
        text_kappa=None,
        local_loss=False,
        gather_with_grad=False,
        rank=0,
        world_size=1,
):
    assert has_distributed, 'torch.distributed did not import correctly, please use a PyTorch version with support.'
    gather_kappa = image_kappa is not None or text_kappa is not None
    if gather_kappa:
        assert image_kappa is not None and text_kappa is not None
    # We gather tensors from all gpus
    if gather_with_grad:
        all_image_features = torch.cat(torch.distributed.nn.all_gather(image_features), dim=0)
        all_text_features = torch.cat(torch.distributed.nn.all_gather(text_features), dim=0)
        if gather_kappa:
            all_image_kappa = torch.cat(torch.distributed.nn.all_gather(image_kappa), dim=0)
            all_text_kappa = torch.cat(torch.distributed.nn.all_gather(text_kappa), dim=0)
    else:
        gathered_image_features = [torch.zeros_like(image_features) for _ in range(world_size)]
        gathered_text_features = [torch.zeros_like(text_features) for _ in range(world_size)]
        dist.all_gather(gathered_image_features, image_features)
        dist.all_gather(gathered_text_features, text_features)
        if gather_kappa:
            gathered_image_kappa = [torch.zeros_like(image_kappa) for _ in range(world_size)]
            gathered_text_kappa = [torch.zeros_like(text_kappa) for _ in range(world_size)]
            dist.all_gather(gathered_image_kappa, image_kappa)
            dist.all_gather(gathered_text_kappa, text_kappa)
        if not local_loss:
            # ensure grads for local rank when all_* features don't have a gradient
            gathered_image_features[rank] = image_features
            gathered_text_features[rank] = text_features
            if gather_kappa:
                gathered_image_kappa[rank] = image_kappa
                gathered_text_kappa[rank] = text_kappa
        all_image_features = torch.cat(gathered_image_features, dim=0)
        all_text_features = torch.cat(gathered_text_features, dim=0)
        if gather_kappa:
            all_image_kappa = torch.cat(gathered_image_kappa, dim=0)
            all_text_kappa = torch.cat(gathered_text_kappa, dim=0)

    if gather_kappa:
        return all_image_features, all_text_features, all_image_kappa, all_text_kappa
    return all_image_features, all_text_features


def norm_to_confidence(norm, beta, eps=1e-6):
    # Paper Sec. 3.2: bounded intermediate variable
    #   c = c0 r / (c0 r + (1 - c0)),  r = n / n_bar,
    # so that the reference norm n_bar (r = 1) maps to the operating point c0
    # (paper default c0 = 0.3). Implemented in the algebraically identical
    # single-parameter form c = n / (n + beta) with beta = n_bar (1 - c0) / c0.
    norm = torch.clamp(norm, min=0.0)
    c = norm / (norm + beta)
    return torch.clamp(c, min=0.0, max=1.0 - eps)


def confidence_to_kappa(c, dim, eps=1e-6, kappa_max=None):
    c = torch.clamp(c, min=0.0, max=1.0 - eps)
    # Paper Eq. (1); Banerjee et al. (2005) approximate inverse of the vMF
    # mean resultant length: kappa = c (d - c^2) / (1 - c^2).
    kappa = c * (dim - c ** 2) / (1.0 - c ** 2)

    if kappa_max is not None:
        kappa = torch.clamp(kappa, max=kappa_max)

    return kappa


def norm_to_kappa(norm, dim, beta, eps=1e-6, kappa_max=None):
    # Full norm -> c -> kappa mapping of paper Sec. 3.2 / Eq. (1).
    c = norm_to_confidence(norm, beta=beta, eps=eps)
    return confidence_to_kappa(c, dim=dim, eps=eps, kappa_max=kappa_max)


def log_c_vmf_approx(kappa, dim, eps=1e-6):
    # Paper Eq. (4): closed-form approximation of the vMF log-normalizer
    # log C_d(kappa) (up to kappa-independent constants), built to avoid
    # evaluating the modified Bessel function at large kappa.
    kappa = torch.clamp(kappa, min=eps)
    alpha = (dim - 1) / 2.0
    s = torch.sqrt(alpha ** 2 + kappa ** 2)
    integral_A = s - alpha * torch.log(alpha + s)
    return -integral_A


def ppk_vmf_logits(
        image_features,
        text_features,
        image_kappa,
        text_kappa,
        eps=1e-6,
):
    # Paper Eq. (5): implemented PPK score
    #   s_ij = log C_d(kappa_i) + log C_d(kappa_j) - log C_d(rho_ij),
    # with rho_ij as in Eq. (2) and log C_d approximated by Eq. (4).
    dim = image_features.shape[-1]

    cos_sim = image_features @ text_features.T

    kappa_i = torch.clamp(image_kappa, min=eps)[:, None]
    rho_j = torch.clamp(text_kappa, min=eps)[None, :]

    # Paper Eq. (2): rho_ij^2 = kappa_i^2 + kappa_j^2 + 2 kappa_i kappa_j cos(theta_ij).
    r_ij_sq = (
        kappa_i ** 2
        + rho_j ** 2
        + 2.0 * kappa_i * rho_j * cos_sim
    )
    r_ij = torch.sqrt(torch.clamp(r_ij_sq, min=eps))

    log_c_img = log_c_vmf_approx(image_kappa, dim, eps=eps)[:, None]
    log_c_txt = log_c_vmf_approx(text_kappa, dim, eps=eps)[None, :]
    log_c_r = log_c_vmf_approx(r_ij, dim, eps=eps)

    return log_c_img + log_c_txt - log_c_r


class ClipLoss(nn.Module):

    def __init__(
            self,
            local_loss=False,
            gather_with_grad=False,
            cache_labels=False,
            rank=0,
            world_size=1,
            target_confidence=0.3,
            image_target_confidence=None,
            text_target_confidence=None,
            beta_ema_decay=0.99,
            kappa_max=1e4,
            normtemp_baseline=False,
    ):
        super().__init__()
        image_target_confidence = target_confidence if image_target_confidence is None else image_target_confidence
        text_target_confidence = target_confidence if text_target_confidence is None else text_target_confidence
        for name, value in (
            ("target_confidence", target_confidence),
            ("image_target_confidence", image_target_confidence),
            ("text_target_confidence", text_target_confidence),
        ):
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in the open interval (0, 1).")
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.target_confidence = target_confidence
        self.image_target_confidence = image_target_confidence
        self.text_target_confidence = text_target_confidence
        self.beta_ema_decay = beta_ema_decay
        self.kappa_max = kappa_max
        self.normtemp_baseline = normtemp_baseline

        self.register_buffer("image_norm_ema", torch.tensor(0.0), persistent=True)
        self.register_buffer("text_norm_ema", torch.tensor(0.0), persistent=True)
        self.register_buffer("ema_initialized", torch.tensor(False), persistent=True)
        self.last_kappa_metrics = {}

        # cache state
        self.prev_num_logits = 0
        self.labels = {}

    def get_ground_truth(self, device, num_logits) -> torch.Tensor:
        # calculated ground-truth and cache if enabled
        if self.prev_num_logits != num_logits or device not in self.labels:
            labels = torch.arange(num_logits, device=device, dtype=torch.long)
            if self.world_size > 1 and self.local_loss:
                labels = labels + num_logits * self.rank
            if self.cache_labels:
                self.labels[device] = labels
                self.prev_num_logits = num_logits
        else:
            labels = self.labels[device]
        return labels

    def get_logits(self, image_features, text_features, logit_scale, logit_bias=None):
        if self.world_size > 1:
            all_image_features, all_text_features = gather_features(
                image_features,
                text_features,
                local_loss=self.local_loss,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
            )

            if self.local_loss:
                logits_per_image = logit_scale * image_features @ all_text_features.T
                logits_per_text = logit_scale * text_features @ all_image_features.T
            else:
                logits_per_image = logit_scale * all_image_features @ all_text_features.T
                logits_per_text = logits_per_image.T
        else:
            logits_per_image = logit_scale * image_features @ text_features.T
            logits_per_text = logit_scale * text_features @ image_features.T

        if logit_bias is not None:
            logits_per_image += logit_bias
            logits_per_text += logit_bias

        return logits_per_image, logits_per_text

    def forward(
            self,
            image_features,
            text_features,
            logit_scale,
            image_norm=None,
            text_norm=None,
            logit_bias=None,
            output_dict=False,
    ):
        device = image_features.device
        if image_norm is None:
            raise ValueError("PPK vMF ClipLoss requires image_norm computed from pre-normalized image features.")
        if text_norm is None:
            raise ValueError("PPK vMF ClipLoss requires text_norm computed from pre-normalized text features.")

        if self.image_norm_ema.device != device:
            self.image_norm_ema = self.image_norm_ema.to(device=device)
            self.text_norm_ema = self.text_norm_ema.to(device=device)
            self.ema_initialized = self.ema_initialized.to(device=device)

        with torch.no_grad():
            image_norm_mean = image_norm.detach().mean()
            text_norm_mean = text_norm.detach().mean()

            if has_distributed and dist.is_available() and dist.is_initialized():
                image_norm_mean = image_norm_mean.clone()
                text_norm_mean = text_norm_mean.clone()
                dist.all_reduce(image_norm_mean, op=dist.ReduceOp.AVG)
                dist.all_reduce(text_norm_mean, op=dist.ReduceOp.AVG)

            if not bool(self.ema_initialized):
                self.image_norm_ema.copy_(image_norm_mean)
                self.text_norm_ema.copy_(text_norm_mean)
                self.ema_initialized.fill_(True)
            else:
                self.image_norm_ema.mul_(self.beta_ema_decay).add_(
                    image_norm_mean * (1.0 - self.beta_ema_decay)
                )
                self.text_norm_ema.mul_(self.beta_ema_decay).add_(
                    text_norm_mean * (1.0 - self.beta_ema_decay)
                )

        # Paper Sec. 3.2: n_bar is the per-modality EMA of the batch-mean
        # pre-normalized norm during training (frozen to a held-out CC3M reference mean
        # at evaluation). beta = n_bar (1 - c0) / c0 packages n_bar and c0 into
        # the single parameter of the equivalent c = n / (n + beta) form used
        # by norm_to_confidence above.
        image_ratio = (1.0 - self.image_target_confidence) / self.image_target_confidence
        text_ratio = (1.0 - self.text_target_confidence) / self.text_target_confidence
        beta_image = torch.clamp(self.image_norm_ema * image_ratio, min=1e-6)
        beta_text = torch.clamp(self.text_norm_ema * text_ratio, min=1e-6)

        if self.normtemp_baseline:
            # Appendix G NormTemp baseline: the norms enter only as a
            # pair-specific temperature on the cosine logit,
            # s_ij = logit_scale * (c_i / c0_img) * (c_j / c0_txt) * cos(theta_ij),
            # with the same bounded relative-norm mapping and EMA calibration
            # as the PPK objective but no vMF/PPK structure. At the
            # modality-average norm (c = c0) both factors equal 1 and the
            # score reduces exactly to the standard CLIP logit, so
            # logit_scale keeps its usual role and is trained as usual.
            c_image = norm_to_confidence(image_norm, beta=beta_image)
            c_text = norm_to_confidence(text_norm, beta=beta_text)
            scale_image = c_image / self.image_target_confidence
            scale_text = c_text / self.text_target_confidence
            self.last_kappa_metrics = {
                "image_c_mean": c_image.detach().mean(),
                "image_c_std": c_image.detach().std(unbiased=False),
                "text_c_mean": c_text.detach().mean(),
                "text_c_std": c_text.detach().std(unbiased=False),
            }

            if self.world_size > 1:
                all_image_features, all_text_features, all_image_scale, all_text_scale = gather_features(
                    image_features,
                    text_features,
                    image_kappa=scale_image,
                    text_kappa=scale_text,
                    local_loss=self.local_loss,
                    gather_with_grad=self.gather_with_grad,
                    rank=self.rank,
                    world_size=self.world_size,
                )
                if self.local_loss:
                    logits_per_image = logit_scale \
                        * (scale_image[:, None] * all_text_scale[None, :]) \
                        * (image_features @ all_text_features.T)
                    logits_per_text = logit_scale \
                        * (scale_text[:, None] * all_image_scale[None, :]) \
                        * (text_features @ all_image_features.T)
                else:
                    logits_per_image = logit_scale \
                        * (all_image_scale[:, None] * all_text_scale[None, :]) \
                        * (all_image_features @ all_text_features.T)
                    logits_per_text = logits_per_image.T
            else:
                logits_per_image = logit_scale \
                    * (scale_image[:, None] * scale_text[None, :]) \
                    * (image_features @ text_features.T)
                logits_per_text = logits_per_image.T

            if logit_bias is not None:
                logits_per_image += logit_bias
                logits_per_text += logit_bias

            labels = self.get_ground_truth(device, logits_per_image.shape[0])
            total_loss = (
                F.cross_entropy(logits_per_image, labels) +
                F.cross_entropy(logits_per_text, labels)
            ) / 2
            return {"contrastive_loss": total_loss} if output_dict else total_loss

        dim = image_features.shape[-1]
        image_kappa = norm_to_kappa(
            image_norm,
            dim=dim,
            beta=beta_image,
            kappa_max=self.kappa_max,
        )
        text_kappa = norm_to_kappa(
            text_norm,
            dim=dim,
            beta=beta_text,
            kappa_max=self.kappa_max,
        )
        self.last_kappa_metrics = {
            "image_kappa_mean": image_kappa.detach().mean(),
            "image_kappa_std": image_kappa.detach().std(unbiased=False),
            "text_kappa_mean": text_kappa.detach().mean(),
            "text_kappa_std": text_kappa.detach().std(unbiased=False),
        }

        if self.world_size > 1:
            all_image_features, all_text_features, all_image_kappa, all_text_kappa = gather_features(
                image_features,
                text_features,
                image_kappa=image_kappa,
                text_kappa=text_kappa,
                local_loss=self.local_loss,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
            )

            if self.local_loss:
                logits_per_image = ppk_vmf_logits(
                    image_features,
                    all_text_features,
                    image_kappa,
                    all_text_kappa,
                )
                logits_per_text = ppk_vmf_logits(
                    all_image_features,
                    text_features,
                    all_image_kappa,
                    text_kappa,
                ).T
            else:
                logits_per_image = ppk_vmf_logits(
                    all_image_features,
                    all_text_features,
                    all_image_kappa,
                    all_text_kappa,
                )
                logits_per_text = logits_per_image.T
        else:
            logits_per_image = ppk_vmf_logits(
                image_features,
                text_features,
                image_kappa,
                text_kappa,
            )
            logits_per_text = logits_per_image.T

        if logit_bias is not None:
            logits_per_image += logit_bias
            logits_per_text += logit_bias

        labels = self.get_ground_truth(device, logits_per_image.shape[0])

        # Paper Eq. (6): bidirectional contrastive objective over the raw
        # log-PPK scores (no global logit scale; the pair-specific inverse
        # temperature of Eq. (8) is implicit in the score's local slope).
        total_loss = (
            F.cross_entropy(logits_per_image, labels) +
            F.cross_entropy(logits_per_text, labels)
        ) / 2

        return {"contrastive_loss": total_loss} if output_dict else total_loss


class CoCaLoss(ClipLoss):
    def __init__(
            self,
            caption_loss_weight,
            clip_loss_weight,
            pad_id=0,  # pad_token for open_clip custom tokenizer
            local_loss=False,
            gather_with_grad=False,
            cache_labels=False,
            rank=0,
            world_size=1,
    ):
        super().__init__(
            local_loss=local_loss,
            gather_with_grad=gather_with_grad,
            cache_labels=cache_labels,
            rank=rank,
            world_size=world_size,
        )

        self.clip_loss_weight = clip_loss_weight
        self.caption_loss_weight = caption_loss_weight
        self.caption_loss = nn.CrossEntropyLoss(ignore_index=pad_id)

    def forward(self, image_features, text_features, logits, labels, logit_scale, output_dict=False):
        if self.clip_loss_weight:
            clip_loss = super().forward(image_features, text_features, logit_scale)
            clip_loss = self.clip_loss_weight * clip_loss
        else:
            clip_loss = torch.tensor(0, device=logits.device)

        caption_loss = self.caption_loss(
            logits.permute(0, 2, 1),
            labels,
        )
        caption_loss = caption_loss * self.caption_loss_weight

        if output_dict:
            return {"contrastive_loss": clip_loss, "caption_loss": caption_loss}

        return clip_loss, caption_loss


class DistillClipLoss(ClipLoss):

    def dist_loss(self, teacher_logits, student_logits):
        return -(teacher_logits.softmax(dim=1) * student_logits.log_softmax(dim=1)).sum(dim=1).mean(dim=0)

    def forward(
            self,
            image_features,
            text_features,
            logit_scale,
            dist_image_features,
            dist_text_features,
            dist_logit_scale,
            output_dict=False,
    ):
        logits_per_image, logits_per_text = \
            self.get_logits(image_features, text_features, logit_scale)

        dist_logits_per_image, dist_logits_per_text = \
            self.get_logits(dist_image_features, dist_text_features, dist_logit_scale)

        labels = self.get_ground_truth(image_features.device, logits_per_image.shape[0])

        contrastive_loss = (
            F.cross_entropy(logits_per_image, labels) +
            F.cross_entropy(logits_per_text, labels)
        ) / 2

        distill_loss = (
            self.dist_loss(dist_logits_per_image, logits_per_image) +
            self.dist_loss(dist_logits_per_text, logits_per_text)
        ) / 2

        if output_dict:
            return {"contrastive_loss": contrastive_loss, "distill_loss": distill_loss}

        return contrastive_loss, distill_loss


def neighbour_exchange(from_rank, to_rank, tensor, group=None):
    tensor_recv = torch.zeros_like(tensor)
    send_op = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor,
        to_rank,
        group=group,
    )
    recv_op = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_recv,
        from_rank,
        group=group,
    )
    reqs = torch.distributed.batch_isend_irecv([send_op, recv_op])
    for req in reqs:
        req.wait()
    return tensor_recv


def neighbour_exchange_bidir(left_rank, right_rank, tensor_to_left, tensor_to_right, group=None):
    tensor_from_left = torch.zeros_like(tensor_to_right)
    tensor_from_right = torch.zeros_like(tensor_to_left)
    send_op_left = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor_to_left,
        left_rank,
        group=group,
    )
    send_op_right = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor_to_right,
        right_rank,
        group=group,
    )
    recv_op_left = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_from_left,
        left_rank,
        group=group,
    )
    recv_op_right = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_from_right,
        right_rank,
        group=group,
    )
    reqs = torch.distributed.batch_isend_irecv([send_op_right, send_op_left, recv_op_right, recv_op_left])
    for req in reqs:
        req.wait()
    return tensor_from_right, tensor_from_left


class NeighbourExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, from_rank, to_rank, group, tensor):
        ctx.group = group
        ctx.from_rank = from_rank
        ctx.to_rank = to_rank
        return neighbour_exchange(from_rank, to_rank, tensor, group=group)

    @staticmethod
    def backward(ctx, grad_output):
        return (None, None, None) + (NeighbourExchange.apply(ctx.to_rank, ctx.from_rank, ctx.group, grad_output),)


def neighbour_exchange_with_grad(from_rank, to_rank, tensor, group=None):
    return NeighbourExchange.apply(from_rank, to_rank, group, tensor)


class NeighbourExchangeBidir(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left_rank, right_rank, group, tensor_to_left, tensor_to_right):
        ctx.group = group
        ctx.left_rank = left_rank
        ctx.right_rank = right_rank
        return neighbour_exchange_bidir(left_rank, right_rank, tensor_to_left, tensor_to_right, group=group)

    @staticmethod
    def backward(ctx, *grad_outputs):
        return (None, None, None) + \
            NeighbourExchangeBidir.apply(ctx.right_rank, ctx.left_rank, ctx.group, *grad_outputs)


def neighbour_exchange_bidir_with_grad(left_rank, right_rank, tensor_to_left, tensor_to_right, group=None):
    return NeighbourExchangeBidir.apply(left_rank, right_rank, group, tensor_to_left, tensor_to_right)


class SigLipLoss(nn.Module):
    """ Sigmoid Loss for Language Image Pre-Training (SigLIP) - https://arxiv.org/abs/2303.15343

    @article{zhai2023sigmoid,
      title={Sigmoid loss for language image pre-training},
      author={Zhai, Xiaohua and Mustafa, Basil and Kolesnikov, Alexander and Beyer, Lucas},
      journal={arXiv preprint arXiv:2303.15343},
      year={2023}
    }
    """
    def __init__(
            self,
            cache_labels: bool = False,
            rank: int = 0,
            world_size: int = 1,
            dist_impl: Optional[str] = None,
            chunk_size: int = 0,
    ):
        super().__init__()
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.dist_impl = dist_impl or 'bidir'  # default to bidir exchange for now, this will likely change
        self.chunk_size = chunk_size  # 0 = no chunking (original behavior)
        assert self.dist_impl in ('bidir', 'shift', 'reduce', 'gather')

        # cache state FIXME cache not currently used, worthwhile?
        self.prev_num_logits = 0
        self.labels = {}

    def get_ground_truth(self, device, dtype, num_logits, negative_only=False) -> torch.Tensor:
        labels = -torch.ones((num_logits, num_logits), device=device, dtype=dtype)
        if not negative_only:
            labels = 2 * torch.eye(num_logits, device=device, dtype=dtype) + labels
        return labels

    def get_logits(self, image_features, text_features, logit_scale, logit_bias=None):
        logits = logit_scale * image_features @ text_features.T
        if logit_bias is not None:
            logits += logit_bias
        return logits

    def _loss(self, image_features, text_features, logit_scale, logit_bias=None, negative_only=False):
        if self.chunk_size > 0:
            return self._chunked_loss(image_features, text_features, logit_scale, logit_bias, negative_only)
        logits = self.get_logits(image_features, text_features, logit_scale, logit_bias)
        labels = self.get_ground_truth(
            image_features.device,
            image_features.dtype,
            image_features.shape[0],
            negative_only=negative_only,
        )
        loss = -F.logsigmoid(labels * logits).sum() / image_features.shape[0]
        return loss

    def _chunked_loss(self, image_features, text_features, logit_scale, logit_bias=None, negative_only=False):
        """Memory-efficient loss that chunks the logit computation.

        Peak memory: O(chunk_size * N) instead of O(B * N).
        Useful when per-device batch is large (e.g. B > 4096).

        Uses the identities -logsigmoid(-x) = softplus(x) and
        softplus(-x) - softplus(x) = -x to avoid materializing a labels
        tensor: the all-negative loss is softplus(logits), and each diagonal
        positive needs only a -logits[k, i+k] correction.
        """
        B = image_features.shape[0]
        N = text_features.shape[0]
        chunk_size = min(self.chunk_size, B)
        total_loss = torch.zeros((), device=image_features.device, dtype=torch.float32)

        for i in range(0, B, chunk_size):
            end_i = min(i + chunk_size, B)
            img_chunk = image_features[i:end_i]
            logits = self.get_logits(img_chunk, text_features, logit_scale, logit_bias)

            # Treat every pair as negative: -logsigmoid(-logits) == softplus(logits)
            chunk_loss = F.softplus(logits).sum()

            if not negative_only:
                # Replace local positives with positive-pair loss:
                # softplus(-x) - softplus(x) == -x, so subtract the positive logits.
                num_pos = max(0, min(end_i, N) - i)
                if num_pos > 0:
                    rows = torch.arange(num_pos, device=logits.device)
                    pos_logits = logits[rows, i + rows]
                    chunk_loss = chunk_loss - pos_logits.sum()

            total_loss = total_loss + chunk_loss

        return total_loss / B

    def forward(self, image_features, text_features, logit_scale, logit_bias, output_dict=False):
        loss = self._loss(image_features, text_features, logit_scale, logit_bias)

        if self.world_size > 1:
            if self.dist_impl == 'bidir':
                right_rank = (self.rank + 1) % self.world_size
                left_rank = (self.rank - 1 + self.world_size) % self.world_size
                text_features_to_right = text_features_to_left = text_features
                num_bidir, remainder = divmod(self.world_size - 1, 2)
                for i in range(num_bidir):
                    text_features_recv = neighbour_exchange_bidir_with_grad(
                        left_rank,
                        right_rank,
                        text_features_to_left,
                        text_features_to_right,
                    )
                    for f in text_features_recv:
                        loss += self._loss(
                            image_features,
                            f,
                            logit_scale,
                            logit_bias,
                            negative_only=True,
                        )
                    text_features_to_left, text_features_to_right = text_features_recv

                if remainder:
                    text_features_recv = neighbour_exchange_with_grad(
                        left_rank,
                        right_rank,
                        text_features_to_right
                    )
                    loss += self._loss(
                        image_features,
                        text_features_recv,
                        logit_scale,
                        logit_bias,
                        negative_only=True,
                    )
            elif self.dist_impl == "shift":
                right_rank = (self.rank + 1) % self.world_size
                left_rank = (self.rank - 1 + self.world_size) % self.world_size
                text_features_to_right = text_features
                for i in range(self.world_size - 1):
                    text_features_from_left = neighbour_exchange_with_grad(
                        left_rank,
                        right_rank,
                        text_features_to_right,
                    )
                    loss += self._loss(
                        image_features,
                        text_features_from_left,
                        logit_scale,
                        logit_bias,
                        negative_only=True,
                    )
                    text_features_to_right = text_features_from_left
            elif self.dist_impl == "reduce":
                for i in range(self.world_size):
                    text_from_other = torch.distributed.nn.all_reduce(
                        text_features * (self.rank == i),
                        torch.distributed.ReduceOp.SUM,
                    )
                    loss += float(i != self.rank) * self._loss(
                        image_features,
                        text_from_other,
                        logit_scale,
                        logit_bias,
                        negative_only=True,
                    )
            elif self.dist_impl == "gather":
                all_text = torch.distributed.nn.all_gather(text_features)
                for i in range(self.world_size):
                    loss += float(i != self.rank) * self._loss(
                        image_features,
                        all_text[i],
                        logit_scale,
                        logit_bias,
                        negative_only=True,
                    )
            else:
                assert False

        return {"contrastive_loss": loss} if output_dict else loss
