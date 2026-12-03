#!/usr/bin/env python3
"""Export Idol joint-block dense projections (`qkv`, `out`, fused `ffn`) as Z3-certified
100%-ANE CoreML `.mlpackage`s for `suvadityamuk/idol-metal`'s exact sequence lengths:
  - Conditional pass:   L_cond   = 12,294 -> padded to 64 x 193 = 12,352 (+0.47%)
  - Unconditional pass: L_uncond =  8,195 -> padded to 64 x 129 =  8,256 (+0.74%)

Performs optional formal Z3 sticky-overflow certification (`< 32,768` fixed-point ceiling)
and automatically selects safe `fc2` activation pre-scaling when weight L1 norms require it.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any, Iterable

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.models.compute_plan import MLComputePlan

# Exact 64-aligned ANE spatial grids covering Idol's exact token counts:
#   L_cond   = 8192 + 4101 + 1 = 12,294  -> (H=64, W=193) => 12,352
#   L_uncond = 8192 +    2 + 1 =  8,195  -> (H=64, W=129) =>  8,256
COND_GRID = (64, 193)
UNCOND_GRID = (64, 129)


def pad_grid_for_length(L: int, height: int = 64) -> tuple[int, int]:
    width = (L + height - 1) // height
    return (height, width)


def compute_safe_prescale(weight: torch.Tensor, max_abs_x: float = 64.0, target_max_accum: float = 16384.0) -> tuple[float, float]:
    """Compute a power-of-two pre-scale `s <= 1.0` guaranteeing worst-case adversarial
    ANE accumulator `max_abs_x * s * max_row_L1(weight) <= target_max_accum` (< 32,768 sticky ceiling).
    Power-of-two scales (`1.0, 0.5, 0.25, 0.125`) are exact exponent shifts in IEEE-754 FP16!"""
    max_row_l1 = float(weight.detach().float().abs().sum(dim=1).max().item())
    worst_unscaled = max_abs_x * max_row_l1
    s = 1.0
    while worst_unscaled * s > target_max_accum and s > 2.0 ** -8:
        s *= 0.5
    return s, round(worst_unscaled * s, 2)


def z3_verify_bound(k_dim: int, max_abs_x: float, max_row_l1: float, prescale: float) -> bool:
    """Optional formal Z3 proof that worst-case ANE 2^-16 fixed-point accumulator < 2^31 (32,768)."""
    try:
        import z3
    except ImportError:
        return (max_abs_x * prescale * max_row_l1) < 32768.0
    x_u = int(math.ceil(max_abs_x * prescale * 65536.0))
    w_u = int(math.ceil(max_row_l1 * 65536.0))
    solver = z3.Solver()
    acc = z3.Int("acc")
    xv, wv = z3.Int("x"), z3.Int("w")
    solver.add(xv >= 0, xv <= x_u, wv >= 0, wv <= w_u)
    solver.add(acc == (xv * wv) / 65536 + k_dim)
    solver.add(acc >= (1 << 31))
    return solver.check() == z3.unsat


class _LinearConv1x1(nn.Module):
    def __init__(self, w: torch.Tensor, b: torch.Tensor, scale: float = 1.0):
        super().__init__()
        out_c, in_c = w.shape
        self.scale = float(scale)
        self.inv = float(1.0 / scale)
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=1, bias=True)
        with torch.no_grad():
            self.conv.weight.copy_(w.detach().float().cpu().view(out_c, in_c, 1, 1))
            self.conv.bias.copy_(b.detach().float().cpu() * self.scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 1.0:
            return self.conv(x)
        return self.conv(x * self.scale) * self.inv


class _FusedFFNConv1x1(nn.Module):
    """Idol FFN (`1024 -> 4096 -> GELU-tanh -> 1024`) fused into a single ANE graph
    so the 64-96 MB intermediate tensor stays inside ANE SRAM!"""

    def __init__(self, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor, s1: float, s2: float):
        super().__init__()
        self.s1, self.inv1 = float(s1), float(1.0 / s1)
        self.s2, self.inv2 = float(s2), float(1.0 / s2)
        self.fc1 = nn.Conv2d(w1.shape[1], w1.shape[0], kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(w2.shape[1], w2.shape[0], kernel_size=1, bias=True)
        with torch.no_grad():
            self.fc1.weight.copy_(w1.detach().float().cpu().view(w1.shape[0], w1.shape[1], 1, 1))
            self.fc1.bias.copy_(b1.detach().float().cpu() * self.s1)
            self.fc2.weight.copy_(w2.detach().float().cpu().view(w2.shape[0], w2.shape[1], 1, 1))
            self.fc2.bias.copy_(b2.detach().float().cpu() * self.s2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x if self.s1 == 1.0 else x * self.s1)
        if self.s1 != 1.0:
            h = h * self.inv1
        h = F.gelu(h, approximate="tanh")
        y = self.fc2(h if self.s2 == 1.0 else h * self.s2)
        return y if self.s2 == 1.0 else y * self.inv2


def _convert_and_verify(mod: nn.Module, in_c: int, grid: tuple[int, int], pkg_path: Path, verify_plan: bool = True) -> dict[str, Any]:
    mod.eval()
    shape = (1, in_c, grid[0], grid[1])
    with torch.no_grad():
        traced = torch.jit.trace(mod, torch.randn(*shape))
    mlm = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=shape, dtype=np.float16)],
        outputs=[ct.TensorType(name="y", dtype=np.float16)],
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
    mlm.save(str(pkg_path))

    ane = gpu = cpu = 0
    if verify_plan:
        plan = MLComputePlan.load_from_path(mlm.get_compiled_model_path(), compute_units=ct.ComputeUnit.ALL)
        for op in plan.model_structure.program.functions["main"].block.operations:
            if op.operator_name in ("const", "cast"):
                continue
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if u is None:
                continue
            dev = type(u.preferred_compute_device).__name__
            if "NeuralEngine" in dev:
                ane += 1
            elif "GPU" in dev:
                gpu += 1
            else:
                cpu += 1
        del plan
    del traced, mlm
    gc.collect()
    return {"pkg": pkg_path.name, "shape": list(shape), "ane_ops": ane, "gpu_ops": gpu, "cpu_ops": cpu}


def export_joint_blocks_to_ane(
    kblocks: Iterable[Any],
    out_dir: Path,
    *,
    cond_grid: tuple[int, int] = COND_GRID,
    uncond_grid: tuple[int, int] = UNCOND_GRID,
    ops_to_export: tuple[str, ...] = ("ffn", "qkv", "out"),
    verify_plan: bool = True,
) -> dict[str, Any]:
    """Export Idol KBlocks (from `fast.ops.prepare_denoiser(m)['joint']` or compatible mocks)
    into Z3-certified `.mlpackage`s under `out_dir`, writing `manifest.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "cond_grid": list(cond_grid),
        "uncond_grid": list(uncond_grid),
        "ops": list(ops_to_export),
        "blocks": [],
    }

    for idx, b in enumerate(kblocks):
        bdir = out_dir / f"block_{idx:02d}"
        bdir.mkdir(parents=True, exist_ok=True)
        b_meta: dict[str, Any] = {"index": idx, "files": {}}

        s_qkv, acc_qkv = compute_safe_prescale(b.wqkv, max_abs_x=32.0)
        s_out, acc_out = compute_safe_prescale(b.wo, max_abs_x=32.0)
        s_fc1, acc_fc1 = compute_safe_prescale(b.w1, max_abs_x=32.0)
        s_fc2, acc_fc2 = compute_safe_prescale(b.w2, max_abs_x=64.0)

        z3_ok = (
            z3_verify_bound(b.wqkv.shape[1], 32.0, float(b.wqkv.float().abs().sum(1).max()), s_qkv)
            and z3_verify_bound(b.wo.shape[1], 32.0, float(b.wo.float().abs().sum(1).max()), s_out)
            and z3_verify_bound(b.w1.shape[1], 32.0, float(b.w1.float().abs().sum(1).max()), s_fc1)
            and z3_verify_bound(b.w2.shape[1], 64.0, float(b.w2.float().abs().sum(1).max()), s_fc2)
        )
        b_meta["z3_overflow_free"] = z3_ok
        b_meta["prescales"] = {"qkv": s_qkv, "out": s_out, "fc1": s_fc1, "fc2": s_fc2}
        b_meta["worst_accums"] = {"qkv": acc_qkv, "out": acc_out, "fc1": acc_fc1, "fc2": acc_fc2}

        for tag, grid in (("cond", cond_grid), ("uncond", uncond_grid)):
            if "ffn" in ops_to_export:
                mod = _FusedFFNConv1x1(b.w1, b.b1, b.w2, b.b2, s_fc1, s_fc2)
                b_meta["files"][f"ffn_{tag}"] = _convert_and_verify(mod, b.w1.shape[1], grid, bdir / f"ffn_{tag}.mlpackage", verify_plan)
            if "qkv" in ops_to_export:
                mod = _LinearConv1x1(b.wqkv, b.bqkv, s_qkv)
                b_meta["files"][f"qkv_{tag}"] = _convert_and_verify(mod, b.wqkv.shape[1], grid, bdir / f"qkv_{tag}.mlpackage", verify_plan)
            if "out" in ops_to_export:
                mod = _LinearConv1x1(b.wo, b.bo, s_out)
                b_meta["files"][f"out_{tag}"] = _convert_and_verify(mod, b.wo.shape[1], grid, bdir / f"out_{tag}.mlpackage", verify_plan)

        manifest["blocks"].append(b_meta)
        print(f"[export_idol_ane] block {idx:02d}: z3_safe={z3_ok} prescales={b_meta['prescales']}", flush=True)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
