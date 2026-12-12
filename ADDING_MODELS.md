# Adding another Qwen4 quant from Strata to seppia

Verified end-to-end on `UD-Q6_K_XL` (32K and 1M context, DFlash2 on, RTX 4080 16 GB).
Follow the steps in order; each one fails fast and cheaply before any weights load.

---

## TL;DR checklist

1. Complete **original GGUF shard set** in one folder (`-00001` **and** `-00002`).
2. `general.architecture` (shard 1 only) contains `qwen4`.
3. `per_layer_token_embd.weight` (shard 2) is **`ggml_type = 8` (`Q8_0`)**.
4. Launch **shard 1** with `--embed-host --quant kv=seal2`.
5. Confirm a completion returns and `[seppia:perf]` shows `decode_graph=ON`.

Anything else — packs, trunks, `.strata`, other model families — is not an input.

---

## 0. What is and is not accepted

| File kind | Example | Usable? |
|---|---|---|
| GGUF shard set (`-00001-of-0000N`) | `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | ✅ |
| Strata pack | `packs\qwen4-35b-a3b-ud-q5_k_xl\` (`index.txt`, `dense.bin`, `native_experts.txt`) | ❌ |
| Strata trunk | `trunk40-UD-Q5_K_XL.gguf` | ❌ |
| Strata model | `*.strata` | ❌ |

Reason: a pack/trunk has the PLE table split out (it exposes `token_embd.weight`
instead of `per_layer_token_embd.weight`), so seppia cannot map it. Always point
seppia at the **original downloaded shard 1**.

---

## 1. Inventory the shards

```powershell
Get-ChildItem F:\AI\Strata-data\models\qwen4-35b-a3b\*.gguf |
  Where-Object Name -NotMatch 'mmproj' |
  Select-Object Name, Length | Format-Table -AutoSize
```

A split model must have every shard. `split.count` in shard 1 tells you the
expected total. Shard 1 is the only one that carries metadata; shard 2 is
tensors only.

---

## 2. One-shot compatibility check

This prints the architecture (from whichever shard has it) plus every PLE tensor
type, and gives an explicit verdict. Run it before launching anything.

```powershell
pip install gguf   # once
@'
import glob, os
from gguf import GGUFReader

root = r"F:\AI\Strata-data\models\qwen4-35b-a3b"
PLE_OK = {8: "Q8_0"}          # verified-supported PLE block types
files = sorted(p for p in glob.glob(os.path.join(root, "*.gguf")) if "mmproj" not in p)

for p in files:
    r = GGUFReader(p)
    name = os.path.basename(p)
    arch = str(r.fields["general.architecture"].contents()) if "general.architecture" in r.fields else "n/a (non-first shard)"
    print(f"{name}: arch={arch}")
    for t in r.tensors:
        if "per_layer_token_embd" in t.name:
            ty = int(t.tensor_type)
            verdict = f"OK ({PLE_OK[ty]})" if ty in PLE_OK else "UNSUPPORTED"
            print(f"    PLE {t.name}: ggml_type={ty} -> {verdict}")
'@ | python -
```

Interpretation:

- `arch=n/a (non-first shard)` is normal for shard 2+; only shard 1 carries metadata.
- A complete model set shows a `general.architecture` line on shard 1 and a
  `PLE ...` line on shard 2.
- No `PLE ...` line anywhere in the set means it is a pack/trunk, not the model.
- `UNSUPPORTED` means stop. Do not patch the engine or rewrite the GGUF; pick a
  different quant.

### GGML type codes seen in practice

| Code | Type | PLE loadable |
|---:|---|---|
| 8 | `Q8_0` | ✅ |
| 7 | `Q5_1` | ❌ |
| 20 | `IQ4_NL` | ❌ |

### Observed on the local Strata data

| File | Arch | PLE type | Result |
|---|---|---|---|
| `Qwen4-...-UD-Q6_K_XL` (both shards) | `qwen4exp` | 8 `Q8_0` | ✅ **runs** |
| `Qwen4-...-UD-Q5_K_XL` (both shards) | `qwen4exp` | 7 `Q5_1` | ❌ `unsupported ggml_type 7` |
| `Qwen4-...-UD-Q4_K_XL` (shard 1 missing) | — | 20 `IQ4_NL` | ❌ incomplete + unsupported |
| `trunk40-UD-Q5/Q6_K_XL.gguf` | `qwen4exp` | none (`token_embd`) | ❌ Strata trunk |
| ISTA GSQ-RCO `IQ3_S` (hub) | `qwen4exp` | 8 `Q8_0` (via Unsloth Q6 shard 2 / ngram-Q8_0, same blob) | ✅ runs (native IQ expert kernels) |

### On IQ4 specifically

There is **no Qwen4 IQ4 on disk**. The IQ4 present is
`Qwen3.8-Flash-Next-UD-IQ4_XS` — a *different model family*, not a Qwen4 quant,
so seppia will not run it. For a Qwen4 IQ4 you need the Unsloth set
`unsloth/Qwen4-35B-A3B-GGUF` (`*UD-IQ4_XS*`, 2 shards, ~31 GB), then repeat
steps 1–2. Do not assume the filename is enough — the arch + PLE checks decide.

---

## 3. Launch

```powershell
$exe   = "F:\AI\seppia\build\sm89\seppia.exe"
$model = "F:\AI\Strata-data\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"

& $exe serve $model `
  --drafter dflash2 --drafter-path "F:\AI\Strata-data\models\qwen4-35b-a3b\dflash2" `
  --embed-host --quant kv=seal2 --ctx 1048576 --port 8003
```

| Flag | Why |
|---|---|
| `--embed-host` | PLE table stays in host RAM (`0.00 GiB` VRAM). Required. |
| `--quant kv=seal2` | 2-bit KV; needed for 1M on 16 GB. |
| `--ctx` | `32768` for speed, `1048576` for full context. |
| `--drafter dflash2` | optional; omit or use `none` for plain decode. |
| `--ple-path` | only if shard 2 is not a sibling of shard 1. |

### Measured footprints (Q6, DFlash2, RTX 4080 16 GB)

| Context | MoE cache | KV reserved | Notes |
|---|---:|---:|---|
| 32K | 107/256 slots × 40 layers (10.31 GiB) | 120 MiB | 131 tok/s, accept 1.97/rnd |
| 1M | 76/256 slots × 40 layers (7.42 GiB) | 3.4 GiB | more expert misses → slower |

Startup log should contain:

```
moe-cache <n>/256 slots x 40 layers (<X> GiB VRAM), <Y> GiB pinned host
kv-grow VMM 16384/<ctx> tokens mapped (...)
```

If `--ctx` is too large, the MoE cache shrinks or loading fails. Drop `--ctx`
first; never raise it blindly on a small card.

---

## 4. Verify generation

```powershell
curl.exe http://127.0.0.1:8003/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with: ok\"}],\"max_tokens\":16,\"temperature\":0}"
```

Healthy stderr ends with:

```
[seppia:perf] decode_graph=ON spec_graph=ON l2_hints=ON ... kv_format=seal2 ...
```

Red flags: `decode_graph=OFF(...)`, `spec_graph=OFF(...)`, `l2_hints=OFF(...)`,
or `reuse=none` on a multi-turn request that should reuse context.

---

## 5. Optional DFlash2 drafter

Independent of trunk quant. The correct one for Qwen4 is
`RadixArk/Qwen4-35B-A3B-Dflash2` — **not** the Qwen3.8 file in
`F:\AI\Strata-data\dflash2`.

```powershell
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir F:\AI\Strata-data\models\qwen4-35b-a3b\dflash2
```

seppia finds it at `<model folder>\dflash2\` or `<parent>\<model-folder>-dflash2\`.
Valid if `config.json` exists and has `architectures` containing a DFlash2 name
or `dflash_config.selector_rank > 0`.

There is no DSpark/DSpark2 checkpoint for Qwen4. DSpark is Inkling-2-Mini-only
(`--drafter hybrid`). Qwen4 drafters are: `dflash2`, `mtp` (built into the GGUF),
`suffix`, `hybrid`.

---

## 6. Failure cheat sheet

| Error / symptom | Meaning | Fix |
|---|---|---|
| `tensor per_layer_token_embd.weight has unsupported ggml_type N` | PLE quant unsupported | Choose a quant with PLE `Q8_0` |
| `KeyError: 'general.architecture'` when inspecting | You read shard 2 | Read arch from shard 1 (script above handles it) |
| `ple: GGUF table byte size mismatch` | Corrupt/renamed shard | Re-download |
| `unknown architecture` / model not detected | Not a `qwen4` family file | Wrong model |
| Loads, then OOM on first request | `--ctx` too large | Lower `--ctx`, keep `kv=seal2` |
| `not a dflash2 checkpoint` | Wrong drafter folder | Use the Qwen4 drafter |

---

## 7. Ready-to-run launcher

`run_qwen4_q6.bat`, `run_qwen4_q8.bat` and `run_qwen4_iq3.bat` in the repo root encode the verified configs
(Q6 full shard set, Q8 trunk + PLE shard, ISTA IQ3_S + PLE shard, all DFlash2 + 1M + seal2).
