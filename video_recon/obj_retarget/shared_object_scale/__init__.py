"""One rigid asset, one scale in a registered batch's shared environment gauge.

No mesh deformation, model inference, trajectory replacement or automatic
visual acceptance. Task-specific residuals subclass ScaleCorrection.
"""
from .fitting import ScaleContext, ScaleCorrection

__all__ = ['ScaleContext', 'ScaleCorrection']
