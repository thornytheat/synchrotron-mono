"""Microbatch piezo-drift gradient accumulation, norm clipping, and version fencing."""

from synchrotron_mono.piezo_grad_sched.contracts import (
    OpticsVersionMismatchError,
    PiezoAccumulatorState,
    PiezoStepConfig,
    PiezoStepReceipt,
)
from synchrotron_mono.piezo_grad_sched.service import (
    PiezoGradientScheduler,
    clip_gradient_l2,
    compute_injection_decay_lr,
)

__all__ = [
    "OpticsVersionMismatchError",
    "PiezoAccumulatorState",
    "PiezoGradientScheduler",
    "PiezoStepConfig",
    "PiezoStepReceipt",
    "clip_gradient_l2",
    "compute_injection_decay_lr",
]
