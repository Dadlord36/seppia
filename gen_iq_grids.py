#!/usr/bin/env python3
"""Generate device grid tables for IQ2_XXS/IQ2_XS/IQ2_S/IQ1_M/IQ3_XXS from ggml.

Mirrors iq2xs_init_impl / iq3xs_init_impl in ggml-quants.c:
  IQ2 family (incl. IQ1_S/M grid): pos[i] = 2*((kgrid[k] >> 2*i) & 3) + 1, i=0..7
  IQ3_XXS:                        pos[i] = 2*((kgrid[k] >> 3*i) & 7) + 1, i=0..3
Also emits ksigns_iq2xs[128] parsed from ggml-common.h.
Outputs: src/kernels/common/iq_grids.cuh (extern __device__ decls for
device pass, inline static tables for host) and iq_grids.cu (the single
__device__ definitions, compiled once into seppia_kernels_common).
"""
import re
import pathlib

ROOT = pathlib.Path(__file__).parent
QUANTS = (ROOT / "ref_ggml" / "ggml-quants.c").read_text()
COMMON = (ROOT / "ref_ggml" / "ggml-common.h").read_text()
OUT = ROOT / "src" / "kernels" / "common" / "iq_grids.cuh"


def parse_array(text, name):
    m = re.search(name + r"\[[^\]]*\] = \{([^}]*)\}", text, re.S)
    assert m, f"{name} not found"
    vals = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
    return vals


def parse_table(text, name, count, word_bytes):
    m = re.search(name + r", [^)]*\)(.*?)GGML_TABLE_END", text, re.S)
    assert m, f"{name} table not found"
    vals = [int(x, 16) if x.lower().startswith("0x") else int(x)
            for x in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(1))]
    assert len(vals) == count, (name, len(vals))
    rows = []
    for v in vals:
        row = []
        for i in range(word_bytes):
            b = (v >> (8 * i)) & 0xFF
            row.append(b - 256 if b > 127 else b)
        rows.append(row)
    return rows


def grid3(kgrid, n):
    out = []
    for k in range(n):
        out.append([2 * ((kgrid[k] >> (3 * i)) & 7) + 1 for i in range(4)])
    return out


def emit(name, rows, width, prefix):
    lines = [f"{prefix} {name}[{len(rows)}][{width}] = {{"]
    for r in rows:
        lines.append("    {" + ", ".join(str(v) for v in r) + "},")
    lines.append("};")
    return lines


def emit_ksigns(prefix):
    lines = [f"{prefix} k_iq2xs_ksigns[128] = {{"]
    for i in range(0, 128, 16):
        lines.append("    " + ", ".join(str(v) for v in ksigns[i:i + 16]) + ",")
    lines.append("};")
    return lines


tables = [
    ("k_iq2xxs_grid", parse_table(COMMON, "iq2xxs_grid", 256, 8), 8),
    ("k_iq2xs_grid", parse_table(COMMON, "iq2xs_grid", 512, 8), 8),
    ("k_iq2s_grid", parse_table(COMMON, "iq2s_grid", 1024, 8), 8),
    ("k_iq1s_grid", parse_table(COMMON, "iq1s_grid", 2048, 8), 8),
    ("k_iq3xxs_grid", parse_table(COMMON, "iq3xxs_grid", 256, 4), 4),
]
# NOTE: iq3xxs_grid static table is NOT equal to grid3(kgrid_256) (scaled x4,
# special max value); the static table is what ggml dequantize uses, so it wins.

m = re.search(r"ksigns_iq2xs, 128\)(.*?)GGML_TABLE_END", COMMON, re.S)
assert m, "ksigns not found"
ksigns = [int(x) for x in re.findall(r"\d+", m.group(1))]
assert len(ksigns) == 128, len(ksigns)

OUT_CU = ROOT / "src" / "kernels" / "common" / "iq_grids.cu"

lines = ["#pragma once", "", "#include <cstdint>", "", "namespace seppia::kernels {", "",
         "#if defined(__CUDA_ARCH__)"]
for name, rows, width in tables:
    lines.append(f"extern __device__ const int8_t {name}[{len(rows)}][{width}];")
lines.append("extern __device__ const uint8_t k_iq2xs_ksigns[128];")
lines.append("#else")
for name, rows, width in tables:
    lines += emit(name, rows, width, "static const int8_t")
    lines.append("")
lines += emit_ksigns("static const uint8_t")
lines += ["#endif", "", "}  // namespace seppia::kernels", ""]
OUT.write_text("\n".join(lines))

cu = ['#include "kernels/common/iq_grids.cuh"', "", "namespace seppia::kernels {", "",
      "#if defined(__CUDA_ARCH__)"]
for name, rows, width in tables:
    cu += emit(name, rows, width, "__device__ const int8_t")
    cu.append("")
cu += emit_ksigns("__device__ const uint8_t")
cu += ["#endif", "", "}  // namespace seppia::kernels", ""]
OUT_CU.write_text("\n".join(cu))
for name, rows, width in tables:
    print(name, len(rows), "x", width, "first", rows[0], "last", rows[-1])
print("ksigns first16", ksigns[:16])
print(f"wrote {OUT}")
