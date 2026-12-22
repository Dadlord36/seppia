# NemoChonk profiling

## Structured JSON reports

Pass `--profile-json PATH` to `nemo-chonk`, `validate`, `bench`, or `serve`. The NemoChonk runtime writes a report when the engine is finalized or destroyed. Reports are disabled by default and do not emit NVTX ranges unless this option is present.

`run_nemochonk_gpu.bat` enables reports for the generation, logits, and benchmark steps and writes:

- `nemochonk_profile_cli.json`
- `nemochonk_profile_validate.json`
- `nemochonk_profile_bench.json`

Each report contains:

- Prefill and decode request counts, tokens, seconds, and tokens/second.
- Target comparisons against 2800 prefill tok/s and 60 decode tok/s.
- Host stage timings, sorted by total time, including mixer, FFN, router, experts, DSA top-k, packed-codec GEMV, dequantization fallback, normalization, and LM head.
- Host-to-device and device-to-host transfer counts and bytes.
- GPU free, total, and used bytes, plus explicit packed/BF16 trunk, buffer, and GDP/DSA state sizes.
- Packed-expert cache slots, per-layer capacity, hit/miss counts, hit rate, and pool bytes.
- Performance gates and fallback notes.

Host stage timings measure request-side execution and enqueueing. Use the NVTX/Nsight timeline for device-kernel and copy-stall analysis. GPU memory values are device-wide and can include other processes; run with Strata stopped for clean measurements.

## Nsight Systems

The wrapper uses `nsys` on `PATH` or auto-detects the standard NVIDIA Nsight Systems 2026.5.2/2026.3.2 installation directories. Run:

```bat
profile_nemochonk_nsys.bat
```

The wrapper captures CUDA and NVTX traces with memory usage, writes `nemochonk_nsys.nsys-rep`, prints `cuda_gpu_kern_sum`, `cuda_gpu_mem_time_sum`, and `nvtx_sum`, and also writes `nemochonk_profile_nsys.json`. It exits with an error if `nsys` is unavailable.

## Research targets

The JSON target fields are research goals, not claims of current performance. The default packed path decodes S8_K, other superblock codecs, and MXFP4 directly with FP32 activations and accumulation. Rotated trunk matrices transform the activation vector instead of dequantizing and rotating the full weight matrix. The separate routed-expert path keeps W1/W2 intermediates in FP32 through ReLU², optional FWHT, and weighted accumulation. BF16 matrices retain the existing cuBLAS path. For an explicit R&D experiment, `nemo-chonk --bf16-trunk` dequantizes the complete trunk to BF16 once at load and releases the packed trunk when VRAM allows; otherwise it emits a fallback note and retains the packed path. The runtime also uses host routing and a bounded per-layer packed-expert cache seeded from `strp_prior_f32`. Cache misses and the no-VRAM fallback still stream host-mapped expert slabs. Use the trunk residency, cache hit rate, and transfer reports to evaluate these paths before moving to device routing, DSA pools, and fused execution.
