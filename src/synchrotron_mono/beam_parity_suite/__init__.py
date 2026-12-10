"""Multi-schedule numerical parity probes and linear-memory benchmarks."""

from synchrotron_mono.beam_parity_suite.contracts import (
    MemoryBenchResult,
    ParityProbeReport,
    ParityScenarioResult,
    SyntheticDatasetConfig,
)
from synchrotron_mono.beam_parity_suite.service import (
    BeamParitySuite,
    generate_crystal_frames,
)

__all__ = [
    "BeamParitySuite",
    "MemoryBenchResult",
    "ParityProbeReport",
    "ParityScenarioResult",
    "SyntheticDatasetConfig",
    "generate_crystal_frames",
]
