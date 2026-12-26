"""Synthetic expert shapes, routing and a traffic model. No CUDA dependencies."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Shape:
    experts: int
    hidden: int
    intermediate: int
    top_k: int

    def __post_init__(self):
        if not 1 <= self.top_k <= self.experts <= 32767:
            raise ValueError("Expect 1 <= top_k <= experts <= 32767")
        if any(n <= 0 or n % 16 for n in (self.hidden, self.intermediate)):
            raise ValueError("NVFP4 dimensions must be positive multiples of 16")

    @property
    def row_bytes(self):
        # gate + up, two FP4 values in a byte. Scales live on the accelerator.
        return self.hidden * self.intermediate

    @property
    def w13_shape(self):
        return (self.experts, 2 * self.intermediate, self.hidden // 2)

    @property
    def w2_shape(self):
        return (self.experts, self.hidden, self.intermediate // 2)


SHAPES = {
    "small": Shape(64, 2048, 1024, 8),
    "prefill": Shape(256, 6144, 2048, 8),
}
PATTERNS = ("uniform", "balanced", "boundary", "hot", "striped")
ROUTE_SCALE = 2.5


@dataclass
class Routes:
    logits: torch.Tensor
    ids: torch.Tensor
    packed: torch.Tensor
    counts: list[int]  # Collected once for reports, never read by the staging kernel.


def pack(ids, weights):
    """FlashInfer PackedScoreIdx: expert in high bits, BF16 score in low bits."""
    bits = weights.to(torch.bfloat16).contiguous().view(torch.int16).int()
    return (ids.int() << 16) | (bits & 0xFFFF)


def select_experts(logits, k):
    """GPU-safe route computation. No host counts or synchronization."""
    scores, ids = logits.sigmoid().topk(k, dim=-1)
    weights = scores * (ROUTE_SCALE / scores.sum(dim=-1, keepdim=True))
    return ids, pack(ids, weights)


def make_routes(shape, tokens, pattern, seed, device):
    """Generate non-grouped sigmoid routing. Prepare once outside timed runs."""
    e, k = shape.experts, shape.top_k
    if tokens <= 0 or tokens * k >= 2**31:
        raise ValueError("Invalid number of token-expert slots")
    rng = torch.Generator(device=device).manual_seed(seed)
    if pattern in ("uniform", "hot", "striped"):
        logits = torch.randn(tokens, e, generator=rng, device=device, dtype=torch.float32)
        if pattern in ("hot", "striped"):
            # Same scores and load histogram, different placement in EP windows.
            logits[:, max(k, e // 4) :] = -40
            if pattern == "striped":
                if e % 4 or k > e // 4:
                    raise ValueError("striped needs experts divisible by 4 and >= 4*top_k")
                logits = logits.view(tokens, 4, e // 4).transpose(1, 2).reshape(tokens, e)
    elif pattern in ("balanced", "boundary"):
        ids = torch.arange(tokens * k, device=device).reshape(tokens, k) % e
        if pattern == "boundary":
            if e % (2 * k) or tokens * k % e:
                raise ValueError(
                    "boundary requires experts divisible by 2*top_k and balanced counts"
                )
            # Move one visit from every expert in the lower half to its peer.
            # All IDs within a token stay distinct. Only E/2 assignments change.
            ids[: e // (2 * k)] += e // 2
        logits = torch.full((tokens, e), -8.0, dtype=torch.float32, device=device)
        rank = torch.linspace(4.0, 1.0, k, device=device).expand(tokens, k)
        logits.scatter_(1, ids, rank)
    else:
        raise ValueError(f"Unknown pattern: {pattern}")
    ids, packed = select_experts(logits, k)
    counts = torch.bincount(ids.flatten(), minlength=e).tolist()
    return Routes(logits, ids.int(), packed, counts)


def tile_schedule(counts, tile):
    """One entry per nonempty (expert, token tile), including partially full tiles."""
    if tile <= 0 or any(n < 0 for n in counts):
        raise ValueError("Invalid tile size or count")
    return [e for e, n in enumerate(counts) for _ in range((n + tile - 1) // tile)]


def traffic(shape, counts, tile):
    """Predicted W13 payload only. No L2 reuse across direct-access token tiles."""
    if len(counts) != shape.experts or not sum(counts):
        raise ValueError("Expected one count per expert with at least one active expert")
    if tile <= 0 or any(n < 0 for n in counts):
        raise ValueError("Invalid tile size or count")
    active = sum(n > 0 for n in counts)
    tiles = sum((n + tile - 1) // tile for n in counts)
    size = shape.row_bytes
    return {
        "token_tile": tile,
        "active_experts": active,
        "routes": sum(counts),
        "min_per_expert": min(counts),
        "max_per_expert": max(counts),
        "token_tiles": tiles,
        "unique_bytes": active * size,
        "amplification": tiles / active,
        "predicted_w13_rx_bytes": {
            "uva": tiles * size,
            "resident": 0,
            "copy": shape.experts * size,
            "scalar": active * size,
            "active": active * size,
            "serial": active * size,
            "pipeline": active * size,
            "pipeline_copy": shape.experts * size,
        },
    }
