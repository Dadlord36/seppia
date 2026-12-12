# Development Guide

`seppia` is a native C++20/CUDA LLM inference engine built around an acyclic six-layer stack. Model code reads top-to-bottom like PyTorch while compiling down to fused BF16, FP8, INT8, INT4, and NVFP4 Tensor Core kernels with zero heap allocations on the hot path.

## Architecture

Dependencies flow strictly downward:
`core/ -> kernels/ -> nn/ -> models/{common,<family>}/ -> engine/ -> serve/ -> cli/`

```text
src/
├── core/              # OS (os.h + os/{fs,mem,proc,term}.cpp), Bump, layout, math, GGUF, Safetensors, Perf, CUDA RAII (cuda_check.h, Arena, Heap, Stream, Graph, Uploader)
├── weights/           # Dense and expert weight policies and storage descriptors
├── gpu/               # Hardware facts and runtime precision/path selection (profile.cpp, device.cpp, cluster_probe.cu)
├── kernels/           # Hand-tuned CUDA/PTX kernels (attn, blas, control, dense, head, moe, norm, rope)
├── nn/                # Composable primitives: one primitive per file pair (tensor.h, ctx.h, norm, linear, mlp, embedding, rope, attn, moe, head)
├── models/
│   ├── common/        # 100% model-agnostic runtime (model.h, registry, graph, stage, vision, dflash2, qcache, nvfp4_reorder, suffix)
│   └── <family>/      # Self-contained model family folder + family-only kernels/
├── tier/              # KV and weight residency tiers (slab, disk, prefix, host_ram, make)
├── engine/            # Session lifecycle, scheduler, options, validate, fake, live
├── text/              # Tokenizer, Jinja chat templates, streaming UTF-8
├── image/             # Native image decode for multimodal prompts
├── serve/             # OpenAI-compatible HTTP server and web UI
└── cli/               # CLI binary, benchmarks, validation, and HUD
```

Rules of thumb:
- Put one primitive per file pair in `src/nn/`.
- Keep `src/models/common/` free of model-specific tensor names, layer counts, or filenames.
- Put every model family in its own self-contained `src/models/<family>/` folder with family-only CUDA kernels under `src/models/<family>/kernels/`.
- List sources explicitly for `seppia_kernels_norm`, `seppia_nn`, `seppia_models_common`, and every model target in `CMakeLists.txt`. Never use `GLOB` or `GLOB_RECURSE` on `src/nn/` or `src/models/`.
- See [docs/CODING_STYLE.md](CODING_STYLE.md) for naming, RAII, portability, and comment hygiene.

## Adding a New LLM Family

1. **Create `src/models/<family>/`** with explicit headers and sources for model weights, forward execution, and any family-only kernels under `src/models/<family>/kernels/`.
2. **Use `nn::Ctx` for single-source-of-truth scratch sizing and execution.** Run the exact same forward function once with `nn::Ctx::measure()` to compute peak bytes, allocate once in a `cuda::Arena`, and execute with `nn::Ctx::over(ptr, bytes, stream)`:

```cpp
void run_block(nn::Ctx& c, const BlockWeights& blk, nn::Tensor<__nv_bfloat16> h) {
  {
    auto s = c.scope();
    auto x_norm = blk.input_norm(c, h);
    auto attn_out = run_attention(c, blk, x_norm);
    nn::add_inplace(c, h, attn_out);
  }
  {
    auto s = c.scope();
    auto x_norm = blk.post_norm(c, h);
    auto mlp_out = run_mlp(c, blk, x_norm);
    nn::add_inplace(c, h, mlp_out);
  }
}

nn::Ctx mc = nn::Ctx::measure();
run_block(mc, dummy_blk, {nullptr, rows, hidden});
arena.resize(mc.total_bytes());

nn::Ctx ctx = nn::Ctx::over(arena.at(0), arena.capacity_bytes(), stream);
run_block(ctx, live_blk, h);
```

3. **Reuse `src/models/common/`** for CUDA Graph capture and LRU replay via `model::GraphCache` and `model::capture_or_replay`.
4. **Register explicit CMake targets** in [CMakeLists.txt](../CMakeLists.txt) and add CPU tests in `tests/cpu/` plus L0 GPU parity tests in `tests/l0/`.

## Build and Verification Commands

Presets live in [CMakePresets.json](../CMakePresets.json). Single-arch presets
(`sm86`/`sm89`/`sm120`) build into `build/sm<arch>`; the `sm89-seppia` build
preset builds only the `seppia` binary (the full `sm89` preset also builds all
test executables). Iteration builds are ccache-backed when `ccache`/`sccache`
is on PATH (`SEPPIA_USE_CCACHE=ON` in the dev/sm89 presets).

```bash
# One-command build (locates VS via vswhere on Windows, caps jobs at 16)
scripts/build.ps1                      # Windows: sm89 configure + seppia
scripts/build.sh                       # Linux twin
scripts/build.ps1 -Targets seppia_serve

# Or manually (Windows needs a VS developer environment for MSVC first)
cmake --preset sm89
cmake --build --preset sm89-seppia     # seppia binary only, -j16 via preset
cmake --build --preset sm89-ptx-seppia # PTX-only compile check (skips ptxas)

# Static performance lint (must exit 0 with 0 violations)
python3 scripts/perf_lint.py --strict   # python on Windows

# Test tiers: CPU-only, L0 GPU kernels/primitives, L1 full-model checks
ctest --preset cpu-tests               # CPU-only build+tests (no CUDA)
cmake --build --preset sm89 --target test_kernels_moe_experts
ctest --preset sm89-l0 -R kernels_moe_experts
ctest --preset sm89-l1                 # needs SEPPIA_MODEL_PATH fixtures

# Verify 0 register spills on a CUDA static library or binary
python3 scripts/check_spills.py build/sm89 --strict-hot
```
