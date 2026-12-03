# Opt-in Zero-Copy ANE Ping-Pong + Metal 3 (`macOS 14/15`) Offload

## Motivation

In `docs/profile.md` and `docs/ab-log.md`, the fast build reaches `1,405 ms/step` on M5 Pro against an estimated GPU-only floor of `~1,250 ms/step` (`~55–60%` Flash SDPA, `~35–40%` dense GEMMs). Meanwhile, the Apple Neural Engine (ANE) sits completely idle, and macOS `< 26` / M1–M4 Macs cannot run the Metal 4 `linear_gelu` (`matmul2d`) kernel.

Because the conditional (`L = 12,294`) and unconditional (`L = 8,195`) streams are independent across all 24 joint blocks, `fast/ane_pingpong.py` adds an opt-in **0.5-block skewed heterogeneous ping-pong** (`--ane` in `scripts/infer.py`, or `install_ane(pipe)` in Python):

- **GPU** runs `SDPA + RePo/RoPE + LayerNorm` on one CFG pass
- **ANE** simultaneously runs fused `FFN` (`1024 -> 4096 -> GELU-tanh -> 1024`) on the **other** CFG pass, plus zero-copy ANE `QKV` and `Out` (`conv1x1`, `FLOAT16`).
- **Zero CPU memcpy:** `native/ane_bridge/idol_ane_mps.mm` (`~271 KB` `.so`) allocates `16 KB` page-aligned `MTLBuffer <-> MLMultiArray` (`SharedANETensor` + `MLPredictionOptions.outputBackings`), encodes GPU `LC <-> NCHW` transposes with on-the-fly hardware zero-padding (`12,294 -> 64×193 = 12,352`, `+0.47%`; `8,195 -> 64×129 = 8,256`, `+0.74%`), and dispatches ANE from a strict `SyncType::COMMIT` FIFO `[MTLCommandBuffer addCompletedHandler:]` queue.
- **Sticky `±32,768` ANE overflow safety:** `tools/export_idol_ane.py` checks per-block worst-case L1 accumulator bounds (with optional `z3-solver` formal proof) and inserts exact power-of-two pre-scales if needed.

## Measured Results (Apple M1 `H13`, 8-core GPU + 16-core ANE, 16 GB, macOS 15.6.1)

Tested live on Apple M1 (PyTorch 2.8.0, CoreML 9.0, MLX 0.32.4). **Untested on M5 Pro / macOS 26 / real Idol weights** (M1 host had `6.8 GB` free disk; parity and timings were measured on Idol-exact synthetic block weights).

### 1. Component Speedups (Zero-Copy ANE vs. PyTorch MPS GPU, Live M1)

| Op (`FP16`, Idol shapes) | PyTorch MPS GPU (med / min) | Python CoreML *(copy)* | **Zero-Copy ANE (`SharedANETensor`)** | Speedup vs MPS |
|---|---:|---:|---:|---:|
| `fc1 + GELU` (`8192 × 1024 -> 4096`) | `39.49 / 36.96 ms` | `113.09 ms` | **`15.89 / 12.37 ms`** (`zero_copy=True`) | **`2.49×`** |
| `QKV` (`8192 × 1024 -> 3072`) | `27.89 / 25.51 ms` | `103.09 ms` | **`9.75 / 9.22 ms`** (`zero_copy=True`) | **`2.86×`** |
| `QKV` (`12288 × 1024 -> 3072`) | `43.18 / 41.94 ms` | — | **`15.26 ms`** *(incl. GPU xpose)* | **`2.83×`** |
| `Out` (`8192 × 1024 -> 1024`) | `10.59 / 10.22 ms` | — | **`6.79 ms`** *(incl. GPU xpose)* | **`1.56×`** |
| `Full FFN` (`8192 × 1024 -> 4096 -> 1024`) | `73.07 / 68.50 ms` | `60.08 ms` | **`33.87 / 28.33 ms`** (`zero_copy=True`) | **`2.16×`** |
| `Full FFN` (`12288 × 1024 -> 4096 -> 1024`) | `106.41 / 100.20 ms` | `100.11 ms` | **`49.29 / 46.35 ms`** (`zero_copy=True`) | **`2.16×`** |

### 2. Full Joint Block Concurrency & Exact-Shape Parity (Live M1)

- **FlashAttention-regime overlap** (MLX 0.32.4 Steel FlashAttention `O(L)` on GPU `1,034.78 ms` GPU-only → **`648.22 ms`** with Zero-Copy ANE Ping-Pong): **`1.60×` speedup over GPU-only** (`~100%` of `QKV + Out + FFN` hidden behind GPU FlashAttention).
- **2-block exact-shape parity test (`tests/test_ane_pingpong.py`, `L_cond = 12,294`, `L_uncond = 8,195`):**
  - `12 / 12` CoreML models placed **100% on `MLNeuralEngineComputeDevice`** (`0` GPU / `0` CPU fallbacks)
  - `12 / 12` runners confirmed **`zero_copy = True`**
  - Z3 sticky-overflow check: **PASS**
  - 2-block output parity vs. serial PyTorch MPS: **`cond relL2 = 0.00041`**, **`uncond relL2 = 0.00040`** (`3.6×` tighter than PyTorch Inductor's `1.5e-3`).

## Usage

```bash
pip install coremltools  # optional: z3-solver for formal overflow proofs
python3 native/ane_bridge/build_bridge.py
python3 tests/test_ane_pingpong.py

# End-to-end inference (opt-in; existing --build fast and --build parity are unchanged)
python3 scripts/infer.py photo.jpg -o photo.ply --ane
```

## Limits / Untested

- Tested on **Apple M1 (16 GB, macOS 15.6.1, PyTorch 2.8.0)** with synthetic Idol-exact block weights; **not yet timed on M5 Pro / macOS 26 / real Idol checkpoints**.
- `--build parity --ane` is explicitly rejected because ANE FP16 arithmetic (`relL2 = 4.1e-4` over 2 blocks) is close rather than byte-identical.
- First `--ane` run exports and caches 24 blocks' `.mlpackage` files under `~/.cache/idol-metal-ane` (`~624 MB`).
