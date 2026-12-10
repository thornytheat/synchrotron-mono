"""Tests for synchrotron_mono.beamline_packets."""

from __future__ import annotations

import math
import unittest

from synchrotron_mono.beamline_packets import (
    CrystalTelemetryFrame,
    PacketSliceRequest,
    PacketSlicerService,
    PacketValidationError,
    canonical_frame_key,
    is_active_frame,
)


def _frame(
    frame_id: str,
    mirror_key: str = "DCM-A",
    ring_cycle_ns: int = 1000,
    *,
    beamline_id: str = "BL07-DCM",
    bragg_urad: float = 142500.1,
    shutter_open: bool = True,
    is_padding: bool = False,
    sentinel_flag: bool = False,
) -> CrystalTelemetryFrame:
    return CrystalTelemetryFrame(
        frame_id=frame_id,
        beamline_id=beamline_id,
        mirror_key=mirror_key,
        ring_cycle_ns=ring_cycle_ns,
        bragg_urad=bragg_urad,
        ln2_flow_lpm=18.4,
        heat_load_w=310.0,
        photon_flux_log=12.4,
        grad_pitch=0.04,
        grad_roll=-0.01,
        shutter_open=shutter_open,
        is_padding=is_padding,
        sentinel_flag=sentinel_flag,
    )


class TestBeamlinePackets(unittest.TestCase):
    def setUp(self) -> None:
        self.slicer = PacketSlicerService()

    def test_causal_cutoff_rejects_future_cycles(self) -> None:
        frames = (
            _frame("f1", "DCM-A", 1000),
            _frame("f2", "DCM-B", 2000),
            _frame("f-future", "DCM-A", 2001),
            _frame("f-far-future", "VFM-A", 9999),
        )
        sliced = self.slicer.slice_packet(
            PacketSliceRequest(
                beamline_id="BL07-DCM",
                batch_key="k1",
                cutoff_cycle_ns=2000,
                frames=frames,
            )
        )
        self.assertEqual([f.frame_id for f in sliced.active_frames], ["f1", "f2"])
        self.assertEqual(sliced.excluded_future_count, 2)
        self.assertEqual(sliced.window_max_ns, 2000)

    def test_padding_and_shutter_mask_zero_contribution(self) -> None:
        frames = (
            _frame("f1", "DCM-A", 1000),
            _frame("f-closed", "DCM-A", 1100, shutter_open=False),
            _frame("f-pad", "DCM-B", 1200, is_padding=True),
            _frame("f-sentinel", "VFM-A", 1300, sentinel_flag=True),
            _frame("f-nan", "HFM-B", 1400, bragg_urad=math.nan),
        )
        sliced = self.slicer.slice_packet(
            PacketSliceRequest(
                beamline_id="BL07-DCM",
                batch_key="k-mask",
                cutoff_cycle_ns=2000,
                frames=frames,
            )
        )
        self.assertEqual([f.frame_id for f in sliced.active_frames], ["f1"])
        self.assertEqual(sliced.excluded_masked_count, 4)
        self.assertFalse(is_active_frame(frames[1]))
        self.assertFalse(is_active_frame(frames[4]))

    def test_canonical_ordering_is_arrival_order_invariant(self) -> None:
        f_a = _frame("f2", "DCM-A", 1500)
        f_b = _frame("f1", "DCM-A", 1200)
        f_c = _frame("f3", "VFM-A", 1000)
        s1 = self.slicer.slice_packet(
            PacketSliceRequest("BL07-DCM", "k-ord-1", 3000, (f_c, f_a, f_b))
        )
        s2 = self.slicer.slice_packet(
            PacketSliceRequest("BL07-DCM", "k-ord-2", 3000, (f_b, f_c, f_a))
        )
        self.assertEqual(s1.active_frames, s2.active_frames)
        self.assertEqual(
            [canonical_frame_key(f) for f in s1.active_frames],
            [("DCM-A", 1200, "f1"), ("DCM-A", 1500, "f2"), ("VFM-A", 1000, "f3")],
        )

    def test_deduplication_and_foreign_beamline_exclusion(self) -> None:
        frames = (
            _frame("f1", "DCM-A", 1000),
            _frame("f1", "DCM-A", 1000),
            _frame("f-other", "DCM-A", 1000, beamline_id="BL14-ID"),
        )
        sliced = self.slicer.slice_packet(
            PacketSliceRequest("BL07-DCM", "k-dup", 2000, frames)
        )
        self.assertEqual(len(sliced.active_frames), 1)
        self.assertEqual(sliced.excluded_duplicate_count, 1)
        self.assertEqual(sliced.excluded_foreign_beamline_count, 1)

    def test_partition_microbatches_and_merge_slices(self) -> None:
        frames = tuple(_frame(f"f{i}", f"DCM-{chr(65 + i % 2)}", 1000 + i) for i in range(6))
        s1 = self.slicer.slice_packet(PacketSliceRequest("BL07-DCM", "b1", 2000, frames[:3]))
        s2 = self.slicer.slice_packet(PacketSliceRequest("BL07-DCM", "b2", 2000, frames[3:]))
        merged = self.slicer.merge_slices((s2, s1), merged_batch_key="merged")
        self.assertEqual(len(merged.active_frames), 6)
        parts = self.slicer.partition_by_mirror(merged)
        self.assertEqual(list(parts.keys()), ["DCM-A", "DCM-B"])
        chunks = self.slicer.split_microbatches(merged.active_frames, 2)
        self.assertEqual(len(chunks), 3)

    def test_validation_errors_and_interleaved_padding(self) -> None:
        with self.assertRaises(PacketValidationError):
            self.slicer.slice_packet(PacketSliceRequest("", "k", 1000, ()))
        with self.assertRaises(PacketValidationError):
            self.slicer.split_microbatches((), 0)
        with self.assertRaises(PacketValidationError):
            CrystalTelemetryFrame.from_dict({"frame_id": "incomplete"})

        base = (_frame("f1", "DCM-A", 1000), _frame("f2", "DCM-B", 1100))
        padded = self.slicer.interleave_padding(base, pad_every=1)
        resliced = self.slicer.slice_packet(
            PacketSliceRequest("BL07-DCM", "k-pad", 2000, padded)
        )
        self.assertEqual(resliced.active_frames, base)
        self.assertEqual(resliced.excluded_masked_count, 2)


if __name__ == "__main__":
    unittest.main()
