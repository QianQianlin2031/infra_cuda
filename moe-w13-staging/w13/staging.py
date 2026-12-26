"""Single-stream and pipelined consumers of a host-resident expert bank."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .cuda import launch, mapped_view

MODES = ("uva", "copy", "scalar", "active", "resident", "serial", "pipeline", "pipeline_copy")
SELECTIVE = ("scalar", "active", "serial", "pipeline")
OVERLAP = ("pipeline", "pipeline_copy")
SHARDED = ("serial", *OVERLAP)
THREADS = 256
CHUNK_BYTES = THREADS * 8 * 16  # Matches kernels.cu


@dataclass
class HostBank:
    # Both handles are held for the lifetime of device work. Never mutate a
    # bank while any stream may still be reading it.
    cpu: torch.Tensor
    view: torch.Tensor

    @classmethod
    def wrap(cls, cpu):
        if cpu.ndim < 2 or not (0 < cpu.size(0) <= 32767):
            raise ValueError("Expected a nonempty [experts, ...] byte tensor")
        row = cpu[0].numel()
        if not row or row % 16 or row // 16 > 2**31 - CHUNK_BYTES:
            raise ValueError("Bytes per expert must be positive and vector aligned")
        if cpu.data_ptr() % 16:
            raise ValueError("Host base must be 16-byte aligned")
        view = mapped_view(cpu)
        if view.data_ptr() % 16:
            raise ValueError("UVA base must be 16-byte aligned")
        return cls(cpu, view)

    @property
    def row_bytes(self):
        return self.cpu[0].numel()


def scratch_bytes(mode, experts, row_bytes, chunk_experts):
    """Bytes of W13 data in HBM, excluding mask, scales and operator workspace."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode}")
    if mode == "uva":
        return 0
    if mode in SHARDED:
        if not (0 < chunk_experts < experts and experts % chunk_experts == 0):
            raise ValueError("A shard must be a proper divisor of the number of experts")
        return (2 if mode in OVERLAP else 1) * row_bytes * chunk_experts
    return row_bytes * experts


class W13Runner:
    """Reusable W13 workspace. Construct and invoke on one CUDA stream.

    consume(w13, first_expert) must schedule work on the current stream
    and return a tensor independent of the reusable W13 buffer. In sum mode
    it returns this shard's *globally weighted* contribution, zero for tokens
    with no local expert. Never renormalize per shard. Use cat for disjoint,
    expert-ordered gate/up outputs before the downstream MoE reduction.
    The packed routes come from the same router as consume; they are trusted
    expert IDs, not raw externally supplied bytes.
    """

    def __init__(self, bank: HostBank, mode: str, chunk_experts: int = 0, *, merge="sum"):
        if merge not in ("sum", "cat"):
            raise ValueError("Expected merge='sum' or 'cat'")
        self.merge = merge
        self.bank = bank
        self.mode = mode
        self.stream = torch.cuda.current_stream()
        if bank.view.device != self.stream.device:
            raise ValueError("Bank device and current CUDA device differ")
        self.experts = bank.cpu.size(0)
        self.weight_bytes = scratch_bytes(mode, self.experts, bank.row_bytes, chunk_experts)
        self.chunk = chunk_experts if mode in SHARDED else self.experts
        slots = 2 if mode in OVERLAP else 1
        self.buffers = []
        if mode != "uva":
            for _ in range(slots):
                buf = torch.empty_like(bank.cpu[: self.chunk], device=self.stream.device)
                self.buffers.append(buf)
        if mode == "resident":
            # An optimistic baseline. Only this path excludes a one-time H2D copy.
            self.buffers[0].copy_(bank.cpu, non_blocking=True)
        if mode in SELECTIVE:
            self.mask = torch.empty(self.experts, dtype=torch.int32, device=self.stream.device)
        if mode in OVERLAP:
            self.transfer = torch.cuda.Stream()
            self.start = torch.cuda.Event()
            self.ready = [torch.cuda.Event() for _ in range(slots)]
            self.used = [torch.cuda.Event() for _ in range(slots)]

    def _mark(self, packed):
        if (
            packed is None
            or packed.device != self.stream.device
            or packed.dtype != torch.int32
            or packed.ndim != 2
            or not packed.is_contiguous()
            or not packed.numel()
        ):
            raise ValueError("Selective modes require contiguous packed CUDA int32 [tokens,k]")
        self.mask.zero_()
        n = packed.numel()
        launch("mark_experts", (n + THREADS - 1) // THREADS, 1, packed, n, self.experts, self.mask)

    def _stage(self, first, slot):
        if self.mode == "pipeline_copy":
            # Copy contiguous slices on the transfer stream. This path moves all
            # experts, and relies on the runtime for H2D rather than an SM kernel.
            self.buffers[slot].copy_(self.bank.cpu[first : first + self.chunk], non_blocking=True)
            return
        row = self.bank.row_bytes
        kernel = "stage_w13_scalar" if self.mode == "scalar" else "stage_w13"
        launch(
            kernel,
            (row + CHUNK_BYTES - 1) // CHUNK_BYTES,
            self.chunk,
            self.bank.view,
            self.buffers[slot],
            self.mask,
            first,
            row // 16,
        )

    def __call__(self, packed, consume):
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("W13Runner is bound to its creating CUDA stream")
        if self.mode == "uva":
            return consume(self.bank.view, 0)
        if self.mode == "resident":
            return consume(self.buffers[0], 0)
        if self.mode == "copy":
            self.buffers[0].copy_(self.bank.cpu, non_blocking=True)
            return consume(self.buffers[0], 0)

        if self.mode in SELECTIVE:
            self._mark(packed)
        if self.mode in ("active", "scalar"):
            self._stage(0, 0)
            return consume(self.buffers[0], 0)

        # A copy of shard j+1 may overlap compute on j. The initial dependency
        # also covers consumers of the previous invocation on the main stream.
        overlap = self.mode in OVERLAP
        if overlap:
            self.start.record(self.stream)
            self.transfer.wait_event(self.start)
        total, parts = None, []
        for j, first in enumerate(range(0, self.experts, self.chunk)):
            slot = j % len(self.buffers)
            if overlap:
                with torch.cuda.stream(self.transfer):
                    if j >= len(self.buffers):
                        self.transfer.wait_event(self.used[slot])
                    self._stage(first, slot)
                    self.ready[slot].record(self.transfer)
                self.stream.wait_event(self.ready[slot])
            else:
                self._stage(first, slot)
            contribution = consume(self.buffers[slot], first)
            if overlap:
                self.used[slot].record(self.stream)
            if self.merge == "cat":
                parts.append(contribution)
            elif total is None:
                total = contribution.to(dtype=torch.float32, copy=True)
            else:
                total.add_(contribution)
        if parts:
            return torch.cat(parts, dim=0)
        return total.to(contribution.dtype)
