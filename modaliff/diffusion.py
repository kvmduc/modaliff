"""Diffusion process, training losses and samplers around the Modaliff denoiser.

  GaussianDiffusion   DDPM forward process (cosine / linear schedule) with x0-, noise- or
                      v-prediction (paper default: x0-prediction, Tab. 7 compares the others)
                        - p_losses:          one-to-one denoising loss (Eq. 8)
                        - unpaired_losses:   learning a missing modality pair through text (Eq. 10)
                        - composition_losses: caption-based multi-condition finetuning (Eq. 13)
                        - sample:            DDIM, single condition + classifier-free guidance
                        - sample_composed:   training-free score composition (Eq. 11)
                        - sample_joint:      finetuned multi-condition sampling (one joint pass)
  RectifiedFlow       the RF variant of Tab. 7 (x_t = (1 - t) x0 + t eps, target eps - x0)

All latents are passed in the denoiser's scaled space (see `modaliff.latents`).
"""
from __future__ import annotations

import math
from collections import defaultdict
from contextlib import nullcontext
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from tqdm.auto import tqdm

from .lora import lora_disabled

Condition = Tuple[torch.Tensor, int]          # (scaled latent [B, L, C], modality id)


def extract(a: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
    return a.gather(-1, t).reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))


def linear_beta_schedule(timesteps: int) -> torch.Tensor:
    scale = 1000 / timesteps
    return torch.linspace(scale * 0.0001, scale * 0.02, timesteps, dtype=torch.float64)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule (Nichol & Dhariwal, 2021)."""
    x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


def mean_flat(x: torch.Tensor) -> torch.Tensor:
    return x.mean(dim=list(range(1, x.ndim)))


def ddim_time_pairs(num_timesteps: int, steps: int) -> List[Tuple[int, int]]:
    times = torch.linspace(-1, num_timesteps - 1, steps=steps + 1)
    times = list(reversed(times.int().tolist()))
    return list(zip(times[:-1], times[1:]))


class GaussianDiffusion(nn.Module):
    def __init__(self, model: nn.Module, *, timesteps: int = 1000, objective: str = "pred_x0",
                 beta_schedule: str = "cosine"):
        super().__init__()
        assert objective in {"pred_noise", "pred_x0", "pred_v"}
        self.model = model
        self.objective = objective
        betas = {"linear": linear_beta_schedule, "cosine": cosine_beta_schedule}[beta_schedule](timesteps)
        self.num_timesteps = int(betas.shape[0])

        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        snr = alphas_cumprod / (1 - alphas_cumprod)
        loss_weight = {"pred_noise": torch.ones_like(snr), "pred_x0": snr, "pred_v": snr / (snr + 1)}[objective]

        def buf(name, val):
            self.register_buffer(name, val.to(torch.float32), persistent=False)

        buf("alphas_cumprod", alphas_cumprod)
        buf("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        buf("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        buf("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        buf("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1))
        buf("loss_weight", loss_weight)

    # ── parameterisation helpers ─────────────────────────────────────────────
    def predict_start_from_noise(self, x_t, t, noise):
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
                - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise)

    def predict_noise_from_start(self, x_t, t, x0):
        return ((extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0)
                / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape))

    def predict_v(self, x_start, t, noise):
        return (extract(self.sqrt_alphas_cumprod, t, x_start.shape) * noise
                - extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * x_start)

    def predict_start_from_v(self, x_t, t, v):
        return (extract(self.sqrt_alphas_cumprod, t, x_t.shape) * x_t
                - extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * v)

    def to_x0(self, x_t, t, out):
        """Model output -> x0 estimate."""
        if self.objective == "pred_x0":
            return out
        if self.objective == "pred_noise":
            return self.predict_start_from_noise(x_t, t, out)
        return self.predict_start_from_v(x_t, t, out)

    def to_noise(self, x_t, t, out):
        """Model output -> noise estimate; x0 is clamped to [-1, 1] first (used by the
        multi-condition samplers)."""
        if self.objective == "pred_noise":
            return out
        return self.predict_noise_from_start(x_t, t, self.to_x0(x_t, t, out).clamp(-1.0, 1.0))

    def regression_target(self, x_start, t, noise):
        if self.objective == "pred_noise":
            return noise
        if self.objective == "pred_x0":
            return x_start
        return self.predict_v(x_start, t, noise)

    @autocast("cuda", enabled=False)
    def q_sample(self, x_start, t, noise=None):
        noise = torch.randn_like(x_start) if noise is None else noise
        return (extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
                + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    # ── training ─────────────────────────────────────────────────────────────
    def p_losses(self, x_start, t, noise=None, **model_kwargs):
        """One-to-one denoising loss (Eq. 8) with the objective's SNR weighting."""
        noise = torch.randn_like(x_start) if noise is None else noise
        x_t = self.q_sample(x_start, t, noise=noise)
        out = self.model(x_t, time=t, **model_kwargs)
        loss = mean_flat(F.mse_loss(out, self.regression_target(x_start, t, noise), reduction="none"))
        return (loss * extract(self.loss_weight, t, loss.shape)).mean()

    def forward(self, x_start, **model_kwargs):
        t = torch.randint(0, self.num_timesteps, (x_start.shape[0],), device=x_start.device).long()
        return self.p_losses(x_start, t, **model_kwargs)

    def unpaired_losses(self, xs: Dict[str, torch.Tensor], classes: Dict[str, int], t: torch.Tensor,
                        unpaired: Sequence[dict], paired: Sequence[dict], num_refine_steps: int = 3,
                        lambda_unpaired: float = 1.0, lambda_paired: float = 1.0) -> Dict[str, torch.Tensor]:
        """Learning a route without paired data through the shared text modality (Eq. 10), jointly
        with the paired routes (Eq. 8) as in Eq. 6: loss = lambda_unpaired * L_unpair + lambda_paired * L_pair.

        `xs` maps batch slots to scaled latents and `classes` maps them to modality ids. A batch holds
        two independent pairs, e.g. (image, image caption) and (audio, audio caption).

        unpaired: specs dict(name, target, cond, teacher_cond). The student route cond -> target has
            no paired data; teacher_cond is the caption paired with cond, so teacher_cond -> target is a
            learned one-to-one route. x_t of the target is drawn from the teacher, z_t ~ p(z | teacher_cond),
            by `num_refine_steps` x0-renoising steps from the forward-noised target, and the student is
            regressed onto the stop-gradient teacher prediction at that x_t.
        paired: specs dict(name, target, cond) of one-to-one routes on the paired data, regressed onto
            the clean target at the forward-noised x_t.

        Run under autocast with cache_enabled=False: the teacher passes run under no_grad, and cached
        weight casts would cut the student's gradients.
        """
        N, device = t.shape[0], t.device

        def cls(slot):
            return torch.full((N,), classes[slot], device=device, dtype=torch.long)

        def denoise(x_t, target, cond):
            return self.model(x_t, time=t, context=xs[cond], target_class=cls(target),
                              context_class=cls(cond), cond_drop_prob=0.0)

        noises = {k: torch.randn_like(v) for k, v in xs.items()}
        x_t = {k: self.q_sample(xs[k], t, noise=noises[k]) for k in xs}

        # z_t ~ p(z | teacher_cond): renoise the teacher's x0 estimate at the same t
        refined = {k: v.detach().clone() for k, v in x_t.items()}
        teacher_of = {}
        for spec in unpaired:
            teacher_of.setdefault(spec["target"], spec["teacher_cond"])
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                for _ in range(num_refine_steps):
                    for slot, cond in teacher_of.items():
                        x0 = self.to_x0(refined[slot], t, denoise(refined[slot], slot, cond))
                        refined[slot] = self.q_sample(x0, t, noise=torch.randn_like(x0))
        finally:
            self.model.train(was_training)
        with torch.no_grad():
            teacher = {spec["name"]: denoise(refined[spec["target"]], spec["target"], spec["teacher_cond"]).detach()
                       for spec in unpaired}

        losses = {}
        for spec in unpaired:
            pred = denoise(refined[spec["target"]], spec["target"], spec["cond"])
            losses[f"unpaired_{spec['name']}"] = mean_flat((pred - teacher[spec["name"]]) ** 2)
        for spec in paired:
            pred = denoise(x_t[spec["target"]], spec["target"], spec["cond"])
            target = self.regression_target(xs[spec["target"]], t, noises[spec["target"]])
            losses[f"paired_{spec['name']}"] = mean_flat((pred - target) ** 2)

        zero = torch.zeros(N, device=device)
        l_unpaired = sum((v for k, v in losses.items() if k.startswith("unpaired_")), zero)
        l_paired = sum((v for k, v in losses.items() if k.startswith("paired_")), zero)
        losses.update(l_unpaired=l_unpaired, l_paired=l_paired,
                      loss=lambda_unpaired * l_unpaired + lambda_paired * l_paired)
        return losses

    def composition_losses(self, xs: Dict[str, torch.Tensor], t: torch.Tensor, tasks: Sequence[dict],
                           num_refine_steps: int = 3, frozen_teacher: bool = True) -> Dict[str, torch.Tensor]:
        """Caption-based multi-condition finetuning (Eq. 13).

        For a composed pair, the teacher is the one-to-one route conditioned on the composed
        caption latent `txt12`; the student sees the two original conditions jointly
        (context + extra condition) and is regressed onto the teacher's prediction at the same
        noisy target. Before the teacher pass, x_t is refined with `num_refine_steps`
        x0-renoising steps under the teacher so it lies on the txt12 -> target trajectory.
        With `frozen_teacher`, teacher passes run with the LoRA adapters disabled.

        Tasks with `supervised=True` regress the student directly onto the real target latent
        (used for text targets, whose target *is* the composed caption).
        """
        N, device = t.shape[0], t.device
        txt_cls = torch.ones(N, device=device, dtype=torch.long)
        groups = defaultdict(list)
        for spec in tasks:
            groups[(spec["target_key"], spec["target_cls"])].append(spec)

        losses = {}
        for (target_key, target_cls), specs in groups.items():
            tgt_cls = torch.full((N,), target_cls, device=device, dtype=torch.long)

            def student(x_t, spec):
                return self.model(x_t, time=t, context=xs[spec["cond_key"]], target_class=tgt_cls,
                                  context_class=torch.full((N,), spec["cond_cls"], device=device, dtype=torch.long),
                                  extra_conds=[(xs[spec["extra_key"]], spec["extra_cls"])], cond_drop_prob=0.0)

            if all(spec.get("supervised", False) for spec in specs):
                noise = torch.randn_like(xs[target_key])
                x_t = self.q_sample(xs[target_key], t, noise=noise)
                target = self.regression_target(xs[target_key], t, noise)
                for spec in specs:
                    losses[spec["name"]] = mean_flat((student(x_t, spec) - target) ** 2)
                continue

            def teacher(x_t):
                return self.model(x_t, time=t, context=xs["txt12"], target_class=tgt_cls,
                                  context_class=txt_cls, cond_drop_prob=0.0)

            with (lora_disabled(self.model) if frozen_teacher else nullcontext()):
                x_t = self.q_sample(xs[target_key], t, noise=torch.randn_like(xs[target_key]))
                was_training = self.model.training
                self.model.eval()
                try:
                    with torch.no_grad():
                        for _ in range(num_refine_steps):
                            x0 = self.to_x0(x_t, t, teacher(x_t))
                            x_t = self.q_sample(x0, t, noise=torch.randn_like(x0))
                finally:
                    self.model.train(was_training)
                x_t = x_t.detach()
                with torch.no_grad():
                    target = teacher(x_t).detach()

            for spec in specs:
                losses[spec["name"]] = mean_flat((student(x_t, spec) - target) ** 2)

        losses["loss"] = sum(losses.values())
        return losses

    # ── sampling ─────────────────────────────────────────────────────────────
    def _ddim_step(self, z, x_start, eps, time, time_next):
        if time_next < 0:
            return x_start
        alpha_next = self.alphas_cumprod[time_next]
        return x_start * alpha_next.sqrt() + (1 - alpha_next).sqrt() * eps     # deterministic DDIM (eta = 0)

    @torch.no_grad()
    def sample(self, context, context_class: int, target_class: int, shape, cond_scale: float = 6.0,
               steps: int = 50) -> torch.Tensor:
        """Single-condition DDIM with classifier-free guidance (Eq. 3)."""
        B, device = shape[0], context.device
        tgt = torch.full((B,), target_class, device=device, dtype=torch.long)
        ctx = torch.full((B,), context_class, device=device, dtype=torch.long)
        z = torch.randn(shape, device=device)
        for time, time_next in tqdm(ddim_time_pairs(self.num_timesteps, steps), desc="sampling", leave=False):
            t = torch.full((B,), time, device=device, dtype=torch.long)
            guided, null, cond = self.model.forward_with_cond_scale(
                z, t, context=context, target_class=tgt, context_class=ctx, cond_scale=cond_scale)
            if self.objective == "pred_x0":
                eps_null = self.predict_noise_from_start(z, t, null)
                eps = eps_null + (self.predict_noise_from_start(z, t, cond) - eps_null) * cond_scale
                x_start = self.predict_start_from_noise(z, t, eps)
            elif self.objective == "pred_noise":
                eps = guided
                x_start = self.predict_start_from_noise(z, t, eps).clamp(-8.0, 8.0)
            else:
                x_start = self.predict_start_from_v(z, t, guided)
                eps = self.predict_noise_from_start(z, t, x_start)
            z = self._ddim_step(z, x_start, eps, time, time_next)
        return z

    @torch.no_grad()
    def sample_composed(self, conditions: Sequence[Tuple[torch.Tensor, int, float]], target_class: int, shape,
                        steps: int = 50) -> torch.Tensor:
        """Training-free multi-condition sampling by score composition (Eq. 11):

            eps = eps(z, empty) + sum_j w_j * (eps(z, c_j) - eps(z, empty))

        conditions: [(scaled latent, modality id, weight w_j), ...]
        """
        B, device = shape[0], conditions[0][0].device
        tgt = torch.full((B,), target_class, device=device, dtype=torch.long)
        anchor, anchor_cls, _ = conditions[0]
        anchor_cls = torch.full((B,), anchor_cls, device=device, dtype=torch.long)
        z = torch.randn(shape, device=device)
        for time, time_next in tqdm(ddim_time_pairs(self.num_timesteps, steps), desc="composed sampling", leave=False):
            t = torch.full((B,), time, device=device, dtype=torch.long)
            out_null = self.model(z, t, context=anchor, target_class=tgt, context_class=anchor_cls, cond_drop_prob=1.0)
            eps_null = self.to_noise(z, t, out_null)
            eps = eps_null.clone()
            for ctx, ctx_cls, w in conditions:
                ctx_cls = torch.full((B,), ctx_cls, device=device, dtype=torch.long)
                out = self.model(z, t, context=ctx, target_class=tgt, context_class=ctx_cls, cond_drop_prob=0.0)
                eps = eps + w * (self.to_noise(z, t, out) - eps_null)
            z = self._ddim_step(z, self.predict_start_from_noise(z, t, eps), eps, time, time_next)
        return z

    @torch.no_grad()
    def sample_joint(self, primary: Condition, extras: Sequence[Condition], target_class: int, shape,
                     cond_scale: float = 6.0, steps: int = 50) -> torch.Tensor:
        """Multi-condition sampling with the finetuned model: all conditions enter one forward
        pass (primary as `context`, the rest as `extra_conds`), with classifier-free guidance
        against the pass where every condition is replaced by its null token."""
        (p_ctx, p_cls), B = primary, shape[0]
        device = p_ctx.device
        tgt = torch.full((B,), target_class, device=device, dtype=torch.long)
        p_cls = torch.full((B,), p_cls, device=device, dtype=torch.long)
        extras = list(extras)
        z = torch.randn(shape, device=device)
        for time, time_next in tqdm(ddim_time_pairs(self.num_timesteps, steps), desc="joint sampling", leave=False):
            t = torch.full((B,), time, device=device, dtype=torch.long)
            kw = dict(context=p_ctx, target_class=tgt, context_class=p_cls, extra_conds=extras)
            eps = self.to_noise(z, t, self.model(z, t, cond_drop_prob=0.0, **kw))
            if cond_scale != 1.0:
                eps_null = self.to_noise(z, t, self.model(z, t, cond_drop_prob=1.0, **kw))
                eps = eps_null + cond_scale * (eps - eps_null)
            z = self._ddim_step(z, self.predict_start_from_noise(z, t, eps), eps, time, time_next)
        return z


class RectifiedFlow(GaussianDiffusion):
    """Rectified-flow variant (Tab. 7): x_t = (1 - s) x0 + s * eps with s = t / (T - 1),
    the model predicts v = eps - x0, sampling integrates the ODE with Euler steps."""

    def __init__(self, model: nn.Module, *, timesteps: int = 1000, **_):
        super().__init__(model, timesteps=timesteps, objective="pred_v")

    def _s(self, t, ndim):
        return (t.float() / (self.num_timesteps - 1)).view(-1, *((1,) * (ndim - 1)))

    @autocast("cuda", enabled=False)
    def q_sample(self, x_start, t, noise=None):
        noise = torch.randn_like(x_start) if noise is None else noise
        s = self._s(t, x_start.ndim)
        return (1.0 - s) * x_start + s * noise

    def p_losses(self, x_start, t, noise=None, **model_kwargs):
        noise = torch.randn_like(x_start) if noise is None else noise
        out = self.model(self.q_sample(x_start, t, noise), time=t, **model_kwargs)
        return mean_flat(F.mse_loss(out, noise - x_start, reduction="none")).mean()

    @torch.no_grad()
    def sample(self, context, context_class: int, target_class: int, shape, cond_scale: float = 6.0,
               steps: int = 50) -> torch.Tensor:
        B, device = shape[0], context.device
        tgt = torch.full((B,), target_class, device=device, dtype=torch.long)
        ctx = torch.full((B,), context_class, device=device, dtype=torch.long)
        times = torch.linspace(1.0, 0.0, steps + 1, device=device)
        x = torch.randn(shape, device=device)
        for i in tqdm(range(steps), desc="rf sampling", leave=False):
            t_idx = (times[i] * (self.num_timesteps - 1)).long().clamp(0, self.num_timesteps - 1)
            t = torch.full((B,), t_idx.item(), device=device, dtype=torch.long)
            _, v_null, v_cond = self.model.forward_with_cond_scale(
                x, t, context=context, target_class=tgt, context_class=ctx, cond_scale=cond_scale)
            x = x + (v_null + cond_scale * (v_cond - v_null)) * (times[i + 1] - times[i])
        return x

    def composition_losses(self, *args, **kwargs):
        raise NotImplementedError("multi-condition finetuning is implemented for the DDPM model only")

    def unpaired_losses(self, *args, **kwargs):
        raise NotImplementedError("learning without paired data is implemented for the DDPM model only")

    def sample_composed(self, *args, **kwargs):
        raise NotImplementedError("score composition is implemented for the DDPM model only")

    def sample_joint(self, *args, **kwargs):
        raise NotImplementedError("joint multi-condition sampling is implemented for the DDPM model only")
