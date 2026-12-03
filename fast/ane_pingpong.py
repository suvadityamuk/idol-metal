"""Zero-copy GPU + Apple Neural Engine (ANE) CFG ping-pong for Idol's 24 joint blocks.

Because the conditional (L = 12,294) and unconditional (L = 8,195) passes do not interact across the
24 joint blocks, a 0.5-block skewed ping-pong runs ANE `FFN` (1024 -> 4096 -> GELU-tanh -> 1024) of
one pass concurrently while the Metal GPU executes `SDPA + RePo/RoPE` of the other pass, with `QKV`
and `Out` also offloaded to zero-copy ANE `conv1x1`.

Requires:
  - `coremltools` (for one-time `.mlpackage` export into `ane_cache_dir`)
  - Built `native/ane_bridge/idol_ane_mps*.so` (auto-built via `native/ane_bridge/build_bridge.py`)
  - Optional `z3-solver` for formal sticky-`+-32768` ANE overflow bounds during export
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_bridge():
    bridge_dir = str(REPO_ROOT / "native" / "ane_bridge")
    if bridge_dir not in sys.path:
        sys.path.insert(0, bridge_dir)
    try:
        import idol_ane_mps
        return idol_ane_mps
    except ImportError:
        from build_bridge import build
        build()
        import idol_ane_mps
        return idol_ane_mps


@dataclass
class BlockANERunners:
    ffn_c: Any
    ffn_u: Any
    qkv_c: Any | None = None
    qkv_u: Any | None = None
    out_c: Any | None = None
    out_u: Any | None = None


def load_ane_runners(ane_cache_dir: Path) -> list[BlockANERunners]:
    bridge = _load_bridge()
    manifest = json.loads((ane_cache_dir / "manifest.json").read_text())
    ch, cw = manifest["cond_grid"]
    uh, uw = manifest["uncond_grid"]
    runners: list[BlockANERunners] = []
    for b in manifest["blocks"]:
        bdir = ane_cache_dir / f"block_{b['index']:02d}"
        files = b["files"]

        def _maybe(key: str, in_c: int, out_c: int, h: int, w: int):
            if key not in files:
                return None
            return bridge.ANEOpRunner(str(bdir / files[key]["pkg"]), in_c, h, w, out_c, h, w)

        runners.append(
            BlockANERunners(
                ffn_c=_maybe("ffn_cond", 1024, 1024, ch, cw),
                ffn_u=_maybe("ffn_uncond", 1024, 1024, uh, uw),
                qkv_c=_maybe("qkv_cond", 1024, 3072, ch, cw),
                qkv_u=_maybe("qkv_uncond", 1024, 3072, uh, uw),
                out_c=_maybe("out_cond", 1024, 1024, ch, cw),
                out_u=_maybe("out_uncond", 1024, 1024, uh, uw),
            )
        )
    return runners


def _default_ln_mod(
    x: torch.Tensor,
    sc: torch.Tensor,
    sh: torch.Tensor,
    h: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    eps: float = 1e-6,
):
    x_out = (x + h * gate) if (h is not None and gate is not None) else x
    y = F.layer_norm(x_out.float(), (x_out.shape[-1],), eps=eps).half() * sc + sh
    return x_out, y


def _sdpa_mps(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_bias: torch.Tensor | None = None,
    q_chunk: int = 256,
) -> torch.Tensor:
    """Use native MPS flash SDPA on macOS 26+ (PyTorch 2.15), and query-chunked SDPA on
    older macOS/PyTorch releases to avoid O(L^2) attention-matrix OOMs on 16 GB Macs."""
    ver = platform.mac_ver()[0]
    mac_major = int(ver.split(".")[0]) if ver else 15
    if mac_major >= 26:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
    L = q.shape[2]
    out = torch.empty_like(q)
    for s in range(0, L, q_chunk):
        e = min(s + q_chunk, L)
        out[:, :, s:e, :] = F.scaled_dot_product_attention(q[:, :, s:e, :], k, v, attn_mask=attn_bias)
    return out


def run_joint_blocks_pingpong(
    blocks: list[Any],
    ane_blocks: list[BlockANERunners],
    h_cond: torch.Tensor,       # [1, L_cond, 1024] FP16 MPS
    h_uncond: torch.Tensor,     # [1, L_uncond, 1024] FP16 MPS
    t_mod: torch.Tensor,        # [1, 6*1024] FP16 MPS
    bias_uncond: torch.Tensor | None = None,
    *,
    ops_mod: Any | None = None,
    sdpa_fn: Callable | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run all N joint blocks for both `h_cond` and `h_uncond` using a 0.5-block skewed
    heterogeneous ping-pong (GPU SDPA/RePo || zero-copy ANE FFN/QKV/Out)."""
    assert len(blocks) == len(ane_blocks) and len(blocks) >= 1
    assert h_cond.shape[0] == 1 and h_uncond.shape[0] == 1
    N = len(blocks)
    L_c, C = int(h_cond.shape[1]), int(h_cond.shape[2])
    L_u = int(h_uncond.shape[1])
    dev = h_cond.device
    sdpa = sdpa_fn or _sdpa_mps

    buf_qkv_c = torch.empty(L_c, 3 * C, device=dev, dtype=torch.float16)
    buf_qkv_u = torch.empty(L_u, 3 * C, device=dev, dtype=torch.float16)
    buf_out_c = torch.empty(L_c, C, device=dev, dtype=torch.float16)
    buf_out_u = torch.empty(L_u, C, device=dev, dtype=torch.float16)
    buf_ffn_c = torch.empty(L_c, C, device=dev, dtype=torch.float16)
    buf_ffn_u = torch.empty(L_u, C, device=dev, dtype=torch.float16)

    mods = []
    for b in blocks:
        mod = t_mod + b.table.type(t_mod.dtype)
        c = mod.chunk(6, dim=1)
        mods.append((c[0][0], (1 + c[1])[0], c[2][0], c[3][0], (1 + c[4])[0], c[5][0]))

    def _ln_mod_repo(b, x, sc, sh, h=None, gate=None):
        if ops_mod is not None:
            return ops_mod.resid_ln_mod_repo(x, sc, sh, h=h, gate=gate, repo=b.rn, eps_ln=b.eps1)
        x_out, y = _default_ln_mod(x, sc, sh, h=h, gate=gate, eps=b.eps1)
        if getattr(b, "rn", None) is not None:
            rw, rb, eps_r = b.rn
            r = F.layer_norm(x_out.float(), (C,), rw, rb, eps=eps_r)
        else:
            r = None
        return x_out, y, r

    def _ln_mod2(b, x, sc, sh, h, gate):
        if ops_mod is not None:
            x1, y2, _ = ops_mod.resid_ln_mod_repo(x, sc, sh, h=h, gate=gate, eps_ln=b.eps2)
            return x1, y2
        return _default_ln_mod(x, sc, sh, h=h, gate=gate, eps=b.eps2)

    def _gpu_repo_sdpa(b, L: int, r: torch.Tensor | None, qkv: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        if ops_mod is not None and r is not None:
            a = ops_mod.silu_mul(F.linear(r, b.wg), F.linear(r, b.wc))
            delta = F.linear(a, b.wf)
            q, k = ops_mod.repo_rope_qk(qkv, delta, b.ft, b.fd, b.axis, b.qg, b.kg, b.scale)
            v = qkv.view(1, L, 3, 16, 64)[:, :, 2]
            o = sdpa(
                q.view(1, L, 16, 64).permute(0, 2, 1, 3),
                k.view(1, L, 16, 64).permute(0, 2, 1, 3),
                v.permute(0, 2, 1, 3),
                bias,
            )
            return o.permute(0, 2, 1, 3).reshape(L, C).contiguous()
        q, k, v = qkv.view(1, L, 3, 16, 64).unbind(2)
        if r is not None:
            a = F.silu(F.linear(r, b.wg)) * F.linear(r, b.wc)
            delta = F.linear(a, b.wf).view(1, L, 16, 3)
            x_ax = delta[..., b.axis.long()]
            ang = (x_ax * b.ft + x_ax * b.fd) * np.pi
            cs, sn = torch.cos(ang), torch.sin(ang)
            def _apply_rope(t: torch.Tensor) -> torch.Tensor:
                tf = t.float().view(1, L, 16, 32, 2)
                re = tf[..., 0] * cs - tf[..., 1] * sn
                im = tf[..., 0] * sn + tf[..., 1] * cs
                return torch.stack((re, im), dim=-1).view(1, L, 16, 64).half()
            q, k = _apply_rope(q), _apply_rope(k)
        q = (F.normalize(q.float(), dim=-1) * b.qg * b.scale).half()
        k = (F.normalize(k.float(), dim=-1) * b.kg * b.scale).half()
        o = sdpa(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3), bias)
        return o.permute(0, 2, 1, 3).reshape(L, C).contiguous()

    def _run_qkv(ane_r, b, y, buf):
        return ane_r.forward_sync(y, buf) if ane_r is not None else F.linear(y, b.wqkv, b.bqkv)

    def _run_out(ane_r, b, o, buf):
        return ane_r.forward_sync(o, buf) if ane_r is not None else F.linear(o, b.wo, b.bo)

    x_c = h_cond[0].contiguous()
    x_u = h_uncond[0].contiguous()
    pend_c: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    pend_u: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    # Prologue: attention half of block 0 for conditional pass
    b0, ab0 = blocks[0], ane_blocks[0]
    sh1, sc1, g1, sh2, sc2, g2 = mods[0]
    x_c, y1_c, r_c = _ln_mod_repo(b0, x_c, sc1, sh1)
    qkv_c = _run_qkv(ab0.qkv_c, b0, y1_c, buf_qkv_c)
    o_c = _gpu_repo_sdpa(b0, L_c, r_c, qkv_c, None)
    ha_c = _run_out(ab0.out_c, b0, o_c, buf_out_c)
    x1_c, y2_c = _ln_mod2(b0, x_c, sc2, sh2, ha_c, g1)

    # Steady-state 0.5-block skewed ping-pong
    for i in range(N):
        bi, abi = blocks[i], ane_blocks[i]
        sh1_i, sc1_i, g1_i, sh2_i, sc2_i, g2_i = mods[i]

        # Half B: GPU runs uncond[i] SDPA+RePo || ANE runs cond[i] FFN
        if pend_u is None:
            x_u, y1_u, r_u = _ln_mod_repo(bi, x_u, sc1_i, sh1_i)
        else:
            x_u, y1_u, r_u = _ln_mod_repo(bi, pend_u[0], sc1_i, sh1_i, h=pend_u[1], gate=pend_u[2])
        qkv_u = _run_qkv(abi.qkv_u, bi, y1_u, buf_qkv_u)

        abi.ffn_c.launch_async(y2_c)
        o_u = _gpu_repo_sdpa(bi, L_u, r_u, qkv_u, bias_uncond)
        hm_c = abi.ffn_c.wait(buf_ffn_c)
        pend_c = (x1_c, hm_c, g2_i)

        ha_u = _run_out(abi.out_u, bi, o_u, buf_out_u)
        x1_u, y2_u = _ln_mod2(bi, x_u, sc2_i, sh2_i, ha_u, g1_i)

        # Half A: GPU runs cond[i+1] SDPA+RePo || ANE runs uncond[i] FFN
        if i + 1 < N:
            bn, abn = blocks[i + 1], ane_blocks[i + 1]
            sh1_n, sc1_n, g1_n, sh2_n, sc2_n, g2_n = mods[i + 1]
            x_c, y1_c, r_c = _ln_mod_repo(bn, pend_c[0], sc1_n, sh1_n, h=pend_c[1], gate=pend_c[2])
            qkv_c = _run_qkv(abn.qkv_c, bn, y1_c, buf_qkv_c)

            abi.ffn_u.launch_async(y2_u)
            o_c = _gpu_repo_sdpa(bn, L_c, r_c, qkv_c, None)
            hm_u = abi.ffn_u.wait(buf_ffn_u)
            pend_u = (x1_u, hm_u, g2_i)

            ha_c = _run_out(abn.out_c, bn, o_c, buf_out_c)
            x1_c, y2_c = _ln_mod2(bn, x_c, sc2_n, sh2_n, ha_c, g1_n)
        else:
            hm_u = abi.ffn_u.forward_sync(y2_u, buf_ffn_u)
            pend_u = (x1_u, hm_u, g2_i)

    assert pend_c is not None and pend_u is not None
    if ops_mod is not None:
        out_c = ops_mod.resid(pend_c[0], pend_c[1], pend_c[2])[None]
        out_u = ops_mod.resid(pend_u[0], pend_u[1], pend_u[2])[None]
    else:
        out_c = (pend_c[0] + pend_c[1] * pend_c[2])[None]
        out_u = (pend_u[0] + pend_u[1] * pend_u[2])[None]
    return out_c, out_u


def install_ane(
    pipe: Any,
    ane_cache_dir: str | Path = "~/.cache/idol-metal-ane",
    *,
    use_kernels: bool | None = None,
    interval_cfg: tuple[float, float] = (0.0, 1.0),
) -> Any:
    """Install ANE ping-pong into an `IdolPipeline` (optionally on top of `fast.pipeline.install`).

    On macOS < 26 (Metal 3), automatically disables Metal 4 `FUSE_GELU` and uses portable PyTorch
    glue when the Metal 4 kernel package is unavailable.
    """
    import idol.pipeline as pipeline_mod
    from fast import ops
    from fast.dit import FastDenoiser

    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from export_idol_ane import export_joint_blocks_to_ane

    ver = platform.mac_ver()[0]
    mac_major = int(ver.split(".")[0]) if ver else 15
    if mac_major < 26:
        ops.FUSE_GELU = False
    if use_kernels is None:
        use_kernels = (mac_major >= 26) or (ops.PKG is not None)

    cache_path = Path(ane_cache_dir).expanduser()
    fd_cache: dict[int, tuple[FastDenoiser, list[BlockANERunners]]] = {}

    def sample_flow_ane(
        model,
        noise,
        cond,
        neg_cond,
        steps=50,
        rescale_t=3.0,
        cfg_strength=3.0,
        verbose=True,
        batch_cfg=False,
    ):
        if id(model) not in fd_cache:
            fd = FastDenoiser(model, impl="kernels", collapse_uncond=True)
            if not (cache_path / "manifest.json").exists():
                export_joint_blocks_to_ane(fd.kblocks["joint"], cache_path)
            ane_blocks = load_ane_runners(cache_path)
            fd_cache[id(model)] = (fd, ane_blocks)
        fd, ane_blocks = fd_cache[id(model)]

        fd.prepare(cond, neg_cond)
        sample = {"latent": noise["latent"], "camera": noise["camera"]}
        t_seq = np.linspace(1.0, 0.0, steps + 1)
        t_seq = rescale_t * t_seq / (1.0 + (rescale_t - 1) * t_seq)
        dev = sample["latent"].device
        ops_active = ops if use_kernels else None

        for i in range(steps):
            t, t_prev = float(t_seq[i]), float(t_seq[i + 1])
            tt = torch.tensor([1000.0 * t], device=dev, dtype=torch.float32)
            m = fd.m
            z, cam = sample["latent"], sample["camera"]
            t_emb = m.t_embedder(tt)
            t_mod = m.adaLN_modulation(t_emb).type(fd.dtype)
            h_x = m.input_layer(z).type(fd.dtype) + fd.pos
            if ops_active is not None:
                h_x = ops_active.run_blocks(fd.kblocks["noise"], h_x, t_mod)
            else:
                from fast.dit import block_torch, repo_torch
                for repo, blk in zip(m.noise_repo_layers, m.noise_refiner):
                    h_x = block_torch(blk, h_x, t_mod, repo_torch(repo, h_x))
            h_cam = m.cam_refiner(cam).type(fd.dtype)

            use_cfg = (cfg_strength > 0.0) and (interval_cfg[0] <= t <= interval_cfg[1])
            if use_cfg:
                hc_in = torch.cat([h_x, fd.h_cond, h_cam], dim=1)
                hu_in = torch.cat([h_x, fd.h_neg, h_cam], dim=1)
                bias_u = fd._bias(hu_in.shape[1], h_x.shape[1], dev)
                hc_out, hu_out = run_joint_blocks_pingpong(
                    fd.kblocks["joint"], ane_blocks, hc_in, hu_in, t_mod, bias_u, ops_mod=ops_active
                )
                vc = fd._head(hc_out, z, cam, t_emb)
                vu = fd._head(hu_out, z, cam, t_emb)
                sample = {
                    k: sample[k] - ((1.0 + cfg_strength) * vc[k] - cfg_strength * vu[k]) * (t - t_prev)
                    for k in ("latent", "camera")
                }
            else:
                hc_in = torch.cat([h_x, fd.h_cond, h_cam], dim=1)
                if ops_active is not None:
                    hc_out = ops_active.run_blocks(fd.kblocks["joint"], hc_in, t_mod)
                else:
                    from fast.dit import block_torch, repo_torch
                    hc_out = hc_in
                    for repo, blk in zip(m.repo_layers, m.blocks):
                        hc_out = block_torch(blk, hc_out, t_mod, repo_torch(repo, hc_out))
                vc = fd._head(hc_out, z, cam, t_emb)
                sample = {k: sample[k] - vc[k] * (t - t_prev) for k in ("latent", "camera")}

        from tensordict import TensorDict
        return TensorDict(sample, batch_size=1)

    pipeline_mod.sample_flow = sample_flow_ane
    return pipe
