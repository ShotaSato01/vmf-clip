from typing import Dict, Optional

import torch
import torch.nn as nn

from .image_text_task import ImageTextTask


class CLIPTask(ImageTextTask):
    """Standard CLIP training task wrapping model + ClipLoss."""

    def __init__(
            self,
            model: nn.Module,
            *,
            loss: Optional[nn.Module] = None,
            default_loss: bool = True,
            local_loss: bool = False,
            gather_with_grad: bool = False,
            cache_labels: bool = True,
            rank: int = 0,
            world_size: int = 1,
            target_confidence: float = 0.3,
            image_target_confidence: Optional[float] = None,
            text_target_confidence: Optional[float] = None,
            beta_ema_decay: float = 0.99,
            kappa_max: float = 1e4,
            normtemp_baseline: bool = False,
            device: Optional[torch.device] = None,
            dtype: Optional[torch.dtype] = None,
            verbose: bool = True,
    ):
        super().__init__(model, device=device, dtype=dtype, verbose=verbose)
        if loss is not None:
            self.loss = loss
        elif default_loss:
            from vmf_clip.loss import ClipLoss
            self.loss = ClipLoss(
                local_loss=local_loss,
                gather_with_grad=gather_with_grad,
                cache_labels=cache_labels,
                rank=rank,
                world_size=world_size,
                target_confidence=target_confidence,
                image_target_confidence=image_target_confidence,
                text_target_confidence=text_target_confidence,
                beta_ema_decay=beta_ema_decay,
                kappa_max=kappa_max,
                normtemp_baseline=normtemp_baseline,
            )
        # else: eval-only construction, no self.loss attribute

    def training_forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        model_out = self.trainable_module(**batch)
        logit_scale = model_out["logit_scale"]
        losses = self.loss(**model_out, output_dict=True)
        total_loss = sum(v for k, v in losses.items() if k.endswith('_loss'))
        losses["loss"] = total_loss
        losses["logit_scale"] = logit_scale
        self._add_kappa_metrics(losses)
        return losses

    def compute_accum_loss(self, inputs, inputs_no_accum, accum_batches):
        losses = self.loss(**inputs, **inputs_no_accum, output_dict=True)
        self._add_kappa_metrics(losses)
        return losses

    def _add_kappa_metrics(self, losses):
        for name, value in getattr(self.loss, "last_kappa_metrics", {}).items():
            losses[name] = value
