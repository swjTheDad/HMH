"""Anatomical and temporal priors for right-local HandTrack finger corrections."""
import numpy as np
import torch

from .body import FINGER_ORDER
from .handtrack import compose_rows, rows_energy


def correction_seconds(clip):
    """Use source PTS for videos, explicit uniform fps for programmatic clips."""
    if getattr(clip, 'video', None):
        from .audit import source_seconds
        return source_seconds(clip, {})
    if not np.isfinite(clip.fps) or clip.fps <= 0:
        raise ValueError('finger corrections need positive fps or source video timing')
    return np.arange(clip.n, dtype=float) / clip.fps


class FingerCorrections:
    """Only valid covered frames move; missing coverage splits temporal stencils.

    Limits apply to composed rows, in the same anatomical components as the audit.
    A margin inside its allowed slack gives the stiff soft penalty room to oppose
    contact forces before an audit violation. Smoothness acts on the actual local
    correction, in radians/second squared, rather than on the upstream motion.
    """
    def __init__(self, hand, coverage, solved, sigma_rows_deg, seconds, options):
        from .audit import TOLERANCES
        self.hand, self.sigma = hand, sigma_rows_deg
        self.coverage = torch.as_tensor(coverage, device=self.sigma.device, dtype=torch.bool)
        self.solved = torch.as_tensor(solved, device=self.sigma.device, dtype=torch.bool) & self.coverage
        self.frames = torch.nonzero(self.coverage, as_tuple=True)[0]
        self.cap_sigma = float(options['handtrack_correction_sigma'])
        self.limit_sigma = np.deg2rad(options['handtrack_limit_sigma_deg'])
        self.accel_sigma = np.deg2rad(options['handtrack_accel_deg_s2'])
        margin = float(options['handtrack_limit_margin_deg'])
        if (not np.isfinite([self.cap_sigma, self.limit_sigma, self.accel_sigma, margin]).all()
                or self.cap_sigma < 0 or self.limit_sigma <= 0 or self.accel_sigma <= 0 or margin < 0):
            raise ValueError('finger prior tolerances must be positive, cap and margin nonnegative')
        slack = [TOLERANCES['thumb_limit_deg' if d == 'thumb' else 'finger_limit_deg'] for d in FINGER_ORDER for _ in range(3)]
        if margin > min(slack):
            raise ValueError('finger limit margin must not exceed the audit slack')
        self.slack = self.sigma.new_tensor(np.deg2rad(np.asarray(slack) - margin))[:, None]
        seconds = np.asarray(seconds, dtype=float)
        if seconds.shape != (len(self.coverage),) or not np.isfinite(seconds).all() or np.any(np.diff(seconds) <= 0):
            raise ValueError('finger corrections need strictly increasing times for all frames')
        self.middle = torch.nonzero(self.coverage[:-2] & self.coverage[1:-1] & self.coverage[2:], as_tuple=True)[0] + 1
        dt = self.sigma.new_tensor(np.diff(seconds))
        self.before, self.after = dt[self.middle - 1, None, None], dt[self.middle, None, None]

    def delta(self, raw):
        if self.cap_sigma:
            cap = torch.deg2rad(self.sigma)[..., None] * self.cap_sigma
            ratio = raw.norm(dim=-1, keepdim=True) / cap
            factor = torch.where(ratio > 1e-6, torch.tanh(ratio) / ratio.clamp(min=1e-12), torch.ones_like(ratio))
            raw = torch.where(self.solved[:, None, None], raw * factor, raw)
        return torch.where(self.coverage[:, None, None], raw, torch.zeros_like(raw))

    def rows(self, target, raw):
        return torch.where(self.coverage[:, None, None], compose_rows(target, self.delta(raw)), target)

    def terms(self, composed, raw):
        delta = self.delta(raw)
        zero = delta.sum() * 0
        if not len(self.frames):
            return dict(handtrack_rows=zero, handtrack_limits=zero, handtrack_smooth=zero)
        c = self.hand.components(composed[self.frames])
        limits = self.hand.limits
        excess = torch.relu(limits[..., 0] - c) + torch.relu(c - limits[..., 1])
        limit = (torch.relu(excess - self.slack) / self.limit_sigma).square().sum((-1, -2)).mean()
        smooth = zero
        if len(self.middle):
            m = self.middle
            velocity_before = (delta[m] - delta[m - 1]) / self.before
            velocity_after = (delta[m + 1] - delta[m]) / self.after
            acceleration = 2 * (velocity_after - velocity_before) / (self.before + self.after)
            smooth = (acceleration / self.accel_sigma).square().sum((-1, -2)).mean()
        return dict(handtrack_rows=rows_energy(delta[self.frames], self.sigma[self.frames]).mean(),
                    handtrack_limits=limit, handtrack_smooth=smooth)
