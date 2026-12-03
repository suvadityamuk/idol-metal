#!/usr/bin/env python3
"""Live Apple silicon end-to-end 2-block parity test for `fast/ane_pingpong.py` at Idol's exact
sequence lengths:
  - L_cond   = 12,294 (8,192 latent + 4,101 context + 1 camera) -> ANE grid 64 x 193 = 12,352
  - L_uncond =  8,195 (8,192 latent +     2 context + 1 camera) -> ANE grid 64 x 129 =  8,256
"""

from __future__ import annotations

import math
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "native" / "ane_bridge"))

from export_idol_ane import COND_GRID, UNCOND_GRID, export_joint_blocks_to_ane  # noqa: E402
from fast.ane_pingpong import _sdpa_mps, load_ane_runners, run_joint_blocks_pingpong  # noqa: E402
import idol_ane_mps  # noqa: E402


@dataclass
class MockKBlock:
    table: torch.Tensor
    rn: None
    wqkv: torch.Tensor
    bqkv: torch.Tensor
    qg: torch.Tensor
    kg: torch.Tensor
    scale: float
    wo: torch.Tensor
    bo: torch.Tensor
    w1: torch.Tensor
    b1: torch.Tensor
    w2: torch.Tensor
    b2: torch.Tensor
    eps1: float = 1e-6
    eps2: float = 1e-6


def make_mock_block(seed: int, dev: torch.device) -> MockKBlock:
    g = torch.Generator().manual_seed(seed)

    def w(r, c):
        return (torch.randn(r, c, generator=g) * (1.0 / math.sqrt(c))).to(dev, dtype=torch.float16)

    def b(n):
        return (torch.randn(n, generator=g) * 0.02).to(dev, dtype=torch.float16)

    return MockKBlock(
        table=(torch.randn(1, 6 * 1024, generator=g) * 0.05).to(dev, dtype=torch.float32),
        rn=None,
        wqkv=w(3072, 1024),
        bqkv=b(3072),
        qg=torch.ones(16, 64, device=dev, dtype=torch.float32),
        kg=torch.ones(16, 64, device=dev, dtype=torch.float32),
        scale=1.0,
        wo=w(1024, 1024),
        bo=b(1024),
        w1=w(4096, 1024),
        b1=b(4096),
        w2=w(1024, 4096),
        b2=b(1024),
    )


def run_serial_ref(blocks: list[MockKBlock], h_in: torch.Tensor, t_mod: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    L, C = h_in.shape[1], h_in.shape[2]
    x = h_in[0].contiguous()
    for b in blocks:
        mod = t_mod + b.table.type(t_mod.dtype)
        sh1, sc1, g1, sh2, sc2, g2 = [c[0] for c in mod.chunk(6, dim=1)]
        sc1 = 1 + sc1
        sc2 = 1 + sc2
        y1 = F.layer_norm(x.float(), (C,), eps=b.eps1).half() * sc1 + sh1
        qkv = F.linear(y1, b.wqkv, b.bqkv)
        q, k, v = qkv.view(1, L, 3, 16, 64).unbind(2)
        q = (F.normalize(q.float(), dim=-1) * b.qg * b.scale).half()
        k = (F.normalize(k.float(), dim=-1) * b.kg * b.scale).half()
        o = _sdpa_mps(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3), bias)
        ha = F.linear(o.permute(0, 2, 1, 3).reshape(L, C), b.wo, b.bo)
        x = x + ha * g1
        y2 = F.layer_norm(x.float(), (C,), eps=b.eps2).half() * sc2 + sh2
        hm = F.linear(F.gelu(F.linear(y2, b.w1, b.b1), approximate="tanh"), b.w2, b.b2)
        x = x + hm * g2
    return x[None]


def main() -> None:
    assert torch.backends.mps.is_available(), "MPS device required"
    dev = torch.device("mps")
    L_c, L_u = 12294, 8195
    cache_dir = REPO_ROOT / ".test_ane_cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)

    try:
        blocks = [make_mock_block(100 + i, dev) for i in range(2)]
        manifest = export_joint_blocks_to_ane(blocks, cache_dir, cond_grid=COND_GRID, uncond_grid=UNCOND_GRID, verify_plan=True)
        for bm in manifest["blocks"]:
            assert bm["z3_overflow_free"], f"Z3 check failed on block {bm['index']}"
            for k, fm in bm["files"].items():
                assert fm["ane_ops"] > 0 and fm["gpu_ops"] == 0 and fm["cpu_ops"] == 0, f"Non-ANE fallback: {k} {fm}"

        ane_blocks = load_ane_runners(cache_dir)
        torch.manual_seed(7)
        h_cond = torch.randn(1, L_c, 1024, device=dev, dtype=torch.float16)
        h_uncond = torch.randn(1, L_u, 1024, device=dev, dtype=torch.float16)
        t_mod = torch.randn(1, 6 * 1024, device=dev, dtype=torch.float16) * 0.1
        bias_u = torch.zeros(1, 1, 1, L_u, device=dev, dtype=torch.float16)
        bias_u[..., 8192] = 8.3125
        bias_u[..., 8193] = 3.2773

        with torch.no_grad():
            # Compute clean serial MPS reference first (with empty_cache to avoid PyTorch 2.8 MPS FP16 graph-cache NaN)
            _ = run_serial_ref(blocks, h_cond, t_mod, None)
            _ = run_serial_ref(blocks, h_uncond, t_mod, bias_u)
            idol_ane_mps.sync()
            torch.mps.empty_cache()

            t0 = time.perf_counter()
            ref_c = run_serial_ref(blocks, h_cond, t_mod, None)
            ref_u = run_serial_ref(blocks, h_uncond, t_mod, bias_u)
            idol_ane_mps.sync()
            ref_ms = (time.perf_counter() - t0) * 1000.0
            assert not torch.isnan(ref_c).any() and not torch.isnan(ref_u).any(), "Serial MPS reference produced NaN"

            # Warm-up & time heterogeneous ANE ping-pong
            _ = run_joint_blocks_pingpong(blocks, ane_blocks, h_cond, h_uncond, t_mod, bias_u)
            idol_ane_mps.sync()

            t1 = time.perf_counter()
            ane_c, ane_u = run_joint_blocks_pingpong(blocks, ane_blocks, h_cond, h_uncond, t_mod, bias_u)
            idol_ane_mps.sync()
            ane_ms = (time.perf_counter() - t1) * 1000.0

            assert ane_c.shape == (1, L_c, 1024) and ane_u.shape == (1, L_u, 1024)
            assert not torch.isnan(ane_c).any() and not torch.isnan(ane_u).any(), "ANE ping-pong produced NaN"
            rel_c = float(torch.linalg.norm((ref_c - ane_c).float().cpu()) / torch.linalg.norm(ref_c.float().cpu()))
            rel_u = float(torch.linalg.norm((ref_u - ane_u).float().cpu()) / torch.linalg.norm(ref_u.float().cpu()))
            all_zc = all(
                r.last_zero_copy()
                for ab in ane_blocks
                for r in (ab.ffn_c, ab.ffn_u, ab.qkv_c, ab.qkv_u, ab.out_c, ab.out_u)
                if r is not None
            )

        print(f"PASS 12/12 ANE models, Z3 safe, zero_copy={all_zc}, cond relL2={rel_c:.5f}, uncond relL2={rel_u:.5f} ({ref_ms:.1f} -> {ane_ms:.1f} ms)")
        assert all_zc and rel_c < 3e-3 and rel_u < 3e-3
    finally:
        if cache_dir.exists():
            shutil.rmtree(cache_dir)


if __name__ == "__main__":
    main()
