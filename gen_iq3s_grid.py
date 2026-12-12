#!/usr/bin/env python3
"""Generate the IQ3_S device grid table from ggml's kgrid_512 codebook.

Mirrors iq3xs_init_impl(512) in ggml-quants.c:
    for k in 0..511: for i in 0..3: pos[i] = 2*((kgrid_512[k] >> 3*i) & 7) + 1
Output: src/kernels/common/iq3s_grid.cuh  (int8_t [512][4])
"""
import re
import pathlib

ROOT = pathlib.Path(__file__).parent
SRC = ROOT / "ref_ggml" / "ggml-quants.c"
OUT = ROOT / "src" / "kernels" / "common" / "iq3s_grid.cuh"

text = SRC.read_text()
common = (ROOT / "ref_ggml" / "ggml-common.h").read_text()
m = re.search(r"static const uint16_t kgrid_512\[512\] = \{([^}]*)\}", text, re.S)
assert m, "kgrid_512 not found"
kgrid = [int(x) for x in re.findall(r"\d+", m.group(1))]
assert len(kgrid) == 512, len(kgrid)

grid = [[2 * ((k >> (3 * i)) & 7) + 1 for i in range(4)] for k in kgrid]

# cross-check against the static iq3s_grid table in ggml-common.h
tm = re.search(r"iq3s_grid, 512\)(.*?)GGML_TABLE_END", common, re.S)
assert tm, "iq3s_grid table not found"
tvals = [int(x, 16) if x.lower().startswith("0x") else int(x)
         for x in re.findall(r"0x[0-9a-fA-F]+|\d+", tm.group(1))]
assert len(tvals) == 512, len(tvals)
tgrid = [[((v >> (8 * i)) & 0xFF) - (256 if ((v >> (8 * i)) & 0xFF) > 127 else 0)
          for i in range(4)] for v in tvals]
assert tgrid == grid, "iq3s grid mismatch vs ggml-common.h table"

lines = [
    "#pragma once",
    "",
    "#include <cstdint>",
    "",
    "namespace seppia::kernels {",
    "",
    "#if defined(__CUDACC__)",
    "__device__ static const int8_t k_iq3s_grid[512][4] = {",
]
for row in grid:
    lines.append("    {" + ", ".join(str(v) for v in row) + "},")
lines += ["};", "#endif", "", "}  // namespace seppia::kernels", ""]
OUT.write_text("\n".join(lines))
print(f"wrote {OUT} ({len(grid)} entries)")
print("first:", grid[0], "last:", grid[-1])
