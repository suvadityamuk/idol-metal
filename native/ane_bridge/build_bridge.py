#!/usr/bin/env python3
"""Portable 1-command builder for `idol_ane_mps` PyTorch MPS <-> ANE extension (macOS 14–26, PyTorch 2.8–2.15)."""

from __future__ import annotations

import subprocess
import sysconfig
from pathlib import Path

import torch.utils.cpp_extension as ce


def build() -> Path:
    here = Path(__file__).resolve().parent
    src = here / "idol_ane_mps.mm"
    ext = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = here / f"idol_ane_mps{ext}"

    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    inc_py = sysconfig.get_path("include")
    incs = ce.include_paths()
    libs = ce.library_paths()

    cmd = [
        "/usr/bin/clang++",
        "-O3",
        "-std=c++17",
        "-stdlib=libc++",
        "-fobjc-arc",
        "-shared",
        "-undefined",
        "dynamic_lookup",
        "-isysroot",
        sdk,
        "-isystem",
        f"{sdk}/usr/include/c++/v1",
        "-DTORCH_EXTENSION_NAME=idol_ane_mps",
        f"-I{inc_py}",
        *[f"-I{p}" for p in incs],
        *[f"-L{p}" for p in libs],
        *[f"-Wl,-rpath,{p}" for p in libs],
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_python",
        "-lc10",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-framework",
        "CoreML",
        str(src),
        "-o",
        str(out),
    ]
    print("Building", out.name, "...", flush=True)
    subprocess.check_call(cmd)
    print(f"Built {out} ({out.stat().st_size / 1024:.1f} KB)", flush=True)
    return out


if __name__ == "__main__":
    build()
