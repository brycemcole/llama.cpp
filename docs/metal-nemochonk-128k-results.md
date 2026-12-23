# Metal Optimizations for Long-Context (128k–256k) NemoChonk / Hybrid Sparse-Attention + Delta-Net Inference

Benchmark results and kernel changes targeting 128k–256k context lengths on Apple Silicon Metal.

## Test Setup

- **Hardware**: Apple M3 Max (14 CPU cores: 10P + 4E, 30-core GPU, 300 GB/s unified memory bandwidth), 36 GiB RAM, macOS 27.3, Metal 4 (`has_tensor = false`)
- **Base commit**: `ggml-org/llama.cpp` @ `50283ac`
- **Build**: `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=ON`
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (24.90 GiB, 95.19B params / ~7B active, 40 layers: 32 Gated Delta Product + 8 MQA sparse-indexed attention with `top_k=2048`, 512 latent MoE experts, 3-stream Hyper-Connections, `vocab_size=262144`)
- **Flags**: `-ngl 99 -fa 1 -ctk f8_e4m3 -ctv f8_e4m3 -b 2048 -ub 512` (unless noted)

## End-to-End Benchmarks (`llama-bench`)

| Test | Stock (`f8_e4m3`) | Optimized (`f8_e4m3`) | Optimized (`q4_0` KV) | Gain (`f8_e4m3`) |
| --- | ---: | ---: | ---: | ---: |
| `pp512 @ d131072` | `278.17 t/s` | **`360.89 t/s`** | — | **+29.7%** |
| `pp2048 @ d131072` | `279.03 t/s` | **`368.87 t/s`** *(peak `373.83`)* | — | **+32.2%** *(peak +34.0%)* |
| `tg64 @ d131072` | `34.70 t/s` | **`38.30 t/s`** | — | **+10.4%** |
| `pp512 @ d262144` | `216.48 t/s` | **`293.39 t/s`** | `298.44 t/s` | **+35.5%** (+37.9% `q4_0`) |
| `pp2048 @ d262144` | `228.24 t/s` | **`316.30 t/s`** *(cool, pre-D3/E)* | `329.01 t/s` | **+38.6%** (+44.2% `q4_0`) |
| `tg64 @ d262144` | `31.36 t/s` | **`37.60 t/s`** | `34.00 t/s` | **+19.9%** |

Notes:
- Stock `d=0` `pp2048` measured `364.69 t/s`; optimized `pp2048 @ d131072` exceeds stock `d=0`.
- Decode drop from 128k → 256k fell from `3.34 t/s` (`34.70 → 31.36`) to `0.70 t/s` (`38.30 → 37.60`).
- `q8_0` KV @ `d262144` measured `pp512 = 280.02 t/s`, `pp2048 = 328.01 t/s`, `tg64 = 33.36 t/s`.
- Cool-clock `f8_e4m3` runs avoid macOS `powermode 0` GPU downclocking after ~60s of continuous prefill.

## Second Round: Real Code Context at ~124k (`llama-server`)

A 126,976 token context of real source code is restored from a saved state, then the server reads 2,048 new tokens and writes a reply. All configurations ran one after the other in 2 rounds with 2 runs each on an idle machine. The table shows the mean, the range is in brackets. These numbers are not comparable with the `llama-bench` table above, which uses synthetic tokens.

| Configuration | Prefill (t/s) | Decode (t/s) |
| --- | ---: | ---: |
| Before (`e07c4e0`), original model, `-ub 512` | 184.7 (183.8-185.6) | 31.3 (30.9-31.7) |
| After, original model, `-ub 512` | 393.1 (386.5-398.3) | 43.9 (43.6-44.1) |
| After, trimmed model, `-ub 512` | 425.7 (418.2-437.3) | 50.3 (49.9-50.6) |
| After, trimmed model, `-ub 2048` | **466.8** (457.2-479.5) | **49.8** (49.2-50.1) |

What changed:

- Flash attention gets the list of the cells that the `top_k` mask keeps, so the sparse layers read 2,048 cells and not the full context.
- `Q5_K` and `Q6_K` matvec unpack 4 weights at a time. The `IQ2_XXS`, `IQ2_XS`, `IQ2_S` and `IQ1_S` matvec kernels share one implementation, and short rows no longer leave SIMD lanes idle.
- `tanh`, `relu` and `sqr` run as one fused op.
- `llama-server` makes a context checkpoint where two prompts start to differ. A new agent session can then reuse the instructions and tools of an earlier one: the start of a third session went from 15.3 s to 6.5 s (one measurement).

Perplexity on C++ source, before and after with the original model: `1.7949` and `1.7935` (`-c 8192 -ub 512`), `2.1207` and `2.1194` (`-c 1024 -ub 1`).

### Trimmed Model

The trimmed GGUF (26.07 GB, was 26.76 GB) differs from the original in these points:

- `output.weight` keeps 128,490 of 262,144 tokens, mostly other scripts are gone. `output_ids.weight` holds the token ids. The model can still read all tokens.
- 8 of 512 experts are used for each token, the original uses 10.
- The expert gate is stored as `F16`, not `F32`.
- Dense tensors are requantized with an importance matrix from code, chat and agent sessions: shared FFN, attention `q`, `v` and output head `Q5_K` -> `Q4_K`, attention gate and output `Q6_K` -> `Q5_K`, latent projections `Q8_0` -> `Q6_K`.

This has a small cost. On held-out text (16 chunks of 2,048 tokens), the 8 experts and the requantized tensors together change the perplexity from `2.1003` to `2.1218`, the mean KL divergence is `0.025`, and the top token is the same for 95.5% of the positions. The smaller output matrix was checked on its own: `2.2564` and `2.2553` on 4 chunks.

24 coding tasks in Codex with hidden tests (12 bug fixes and features in a small project, 12 exercises):

| Model | Passed in each round |
| --- | --- |
| Original | 24, 24 |
| Trimmed | 23, 23, 24 |

The two failed tasks were different ones and both passed in the other rounds. In one of them the model used up the limit of 8,192 tokens for a reply while it was still thinking. The last round of the trimmed model ran with `--reasoning-budget 1000`. The set is small, so a drop of a few percent cannot be ruled out.

### Smaller Model: 25% of the Experts Removed

The experts are 89% of the trimmed file, so only fewer experts make the model much smaller. This version keeps 10,752 of 14,336 experts and is 20.27 GB (trimmed: 26.07 GB, original: 26.76 GB).

- The experts are ranked over all layers together, so each layer keeps a different number: the first layers lose almost nothing, some later ones up to 45%. The score is the router weight times the size of the expert's output, as a share of the total for each token ([REAP](https://arxiv.org/abs/2510.13999v1) uses a similar one). It is the average over agent sessions, code and chat.
- The loader reads the number of experts of each layer from the shape of `ffn_gate_inp`. The kept experts are exact copies.

Effect of the cut alone, on the original model with the experts switched off (6 chunks of 8,192 tokens from agent sessions that were not used for the ranking):

| Cut | Smaller by | KL divergence | Different top token | Without the first chunk |
| --- | ---: | ---: | ---: | ---: |
| 25%, ranked over all layers | 5.8 GB | 0.054 | 3.4% | 0.006 / 1.5% |
| 25%, the same number in each layer | 5.8 GB | 0.216 | 5.9% | 0.020 / 2.9% |
| 50%, ranked over all layers | 11.6 GB | 0.199 | 7.2% | 0.044 / 4.4% |

The first chunk is broken text, made of short sessions that were cut in the middle of words. It was left out only after the results were known, so both numbers are shown.

A larger cut with the same ranking keeps 8,960 experts (37.5% removed). Results of the real files on the M3 Max:

| | Trimmed | 25% removed | 37.5% removed |
| --- | ---: | ---: | ---: |
| File size | 26.07 GB | **20.27 GB** | 17.34 GB |
| Wired memory (`-c 262144 -ub 512`, after a 19k token prompt) | 28.0 GB | **22.3 GB** | 19.3 GB |
| Perplexity on held-out text (16 chunks of 2,048 tokens) | 2.118 | 2.132 | 2.182 |
| Coding tasks passed in each round (of 24) | 23, 23, 24 | **24, 24** | 23 |
| Prefill / decode at 124k (6 runs) | 426 / 50.3 t/s | 445 / 51.8 t/s | 451 / 51.5 t/s |
| Prefill / decode of a 19k token prompt (3 runs in different orders) | 339 / 39.9 t/s | 369 / 43.6 t/s | 387 / 43.6 t/s |

- The gain is memory. The speed differences are a few percent up to about 14%, not much more than the differences between runs of the same model (311-364 t/s prefill for the trimmed one).
- In the second round of the 25% version, 18 tasks ran on a T4 GPU (CUDA) until the connection was lost, the other 6 on the M3 Max.
- One task of the 25% version needed the full time limit of 20 minutes and more than 20,900 tokens, its code was correct (7,400-12,700 tokens in all other rounds).
- The failed task of the 37.5% version used up the limit of 8,192 tokens for a reply while the model was still thinking. The trimmed model failed the same task in one round.
- The 25% version is the better trade: the larger cut saves another 2.9 GB, but the perplexity rises by 3.0% and not 0.7%. As above, 24 tasks cannot rule out a drop of a few percent.

## Per-Op GPU Profile (`d262144`, `pp512` / `tg1`)

| Op | Before | After | Change |
| --- | ---: | ---: | ---: |
| `LIGHTNING_INDEXER` (prefill, 8 calls) | `393.66 ms` | `199.90 ms` | **2.0× faster** |
| `LIGHTNING_INDEXER` (decode, 8 calls) | `1.49 ms` | `1.11 ms` | **1.34× faster** |
| `TOP_K` (prefill, 8 calls) | `95.01 ms` | `77.06 ms` | **1.23× faster** |
| `TOP_K` (decode, 8 calls) | `3.79 ms` | `0.25–0.31 ms` | **12–15× faster** |
| `MUL_MAT[3x1572864]` (prefill, 116 calls) | `195.36 ms` | `21.28 ms` | **9.2× faster** |
| `SSM_CONV` (decode, 32 calls) | `1.58 ms` | `0.25 ms` | **6.3× faster** |
| `GATED_DELTA_NET` (prefill, 32 calls) | `114.47 ms` | `~55 ms` | **~2× faster** |

## Summary of Changes

1. **Packed 4-token `NH=4` Lightning Indexer (prefill)** — `ggml-metal-impl.h`, `kernels/fa_aux.metal`
   - Raised `OP_LIGHTNING_INDEXER_NBPTG` from `8` to `64` (8× fewer indexer K-cache reads during prefill).
   - Lowered `OP_LIGHTNING_INDEXER_NSG` from `8` to `4` (halves `sk` shared memory from 16 KB to 8 KB for higher occupancy).
   - Packs 4 query tokens across 2 × 8×8 MMA tiles sharing loaded `mk[DK8]` registers when `NH == 4 && NHPTG == 8`.

2. **Streaming Decode Lightning Indexer** — `kernels/fa_aux.metal`, `ggml-metal-device.{h,cpp}`, `ggml-metal-ops.cpp`
   - Added `kernel_lightning_indexer_dec` for `n_batch == 1 && NH == 4`: keeps Q in registers with zero threadgroup memory and zero barriers, using 8-lane sub-simd reductions (4 keys/simdgroup, 128 keys/TG).

3. **3-Pass `top_k` + 32-TG Parallel Decode `top_k`** — `kernels/argsort.metal`, `ggml-metal-device.{h,cpp}`, `ggml-metal-ops.cpp`
   - Upgraded prefill `kernel_top_k_f32_i32` from 4-pass 8-bit (256 bins) to 3-pass 11/11/10-bit (2048 bins) with `float4` loads and simd-coalesced atomics.
   - Added a 5-kernel, 32-threadgroup parallel decode path (`kernel_top_k_dec_{clear,histo,select,filter,finish}`) for `nrows == 1 && ne00 >= 16384` so decode saturates all 30 GPU cores instead of 1 TG on 1 core.

4. **Coalesced Small-K/M `F32×F32` Matmul + Narrow-Row Binary Flattening** — `kernels/mul_mv.metal`, `ggml-metal-device.{h,cpp}`, `ggml-metal-ops.cpp`
   - Added `kernel_mul_mv_small_f32_f32` (`float4` 4-column coalescing for `K <= 4, M <= 4`) for 3-stream Hyper-Connections (`[3,3]×[3,N]`, `[1,3]×[1,N]`, `[3,1]×[3,N]`).
   - In `ggml_metal_op_bin`, flattened contiguous equal-shape `n_fuse == 1` binary ops with narrow rows (`ne0 < 64`) to avoid dispatching 1.57M threadgroups of 2 threads each on `[3, 1572864]` Hyper-Connection `ADD` ops.

5. **Packed Decode `SSM_CONV` + GDN Zero-Pad Skip** — `kernels/ssm.metal`, `ggml-metal-ops.cpp`
   - Packed `ne1 == 1` decode `SSM_CONV` into 256-thread threadgroups instead of 1 thread per threadgroup.
   - Unwrapped `RESHAPE`/`VIEW` → `PAD` on `GATED_DELTA_NET` `src[2]` and skipped trailing zero-padded `v=64..127` threadgroups when `!pk`.

6. **Zero-Smem Packed IQ2 / IQ1 Dequant & Matvec** — `kernels/mul_mv.metal`, `kernels/dequantize.h`, `ggml-metal-device.cpp`
   - Removed the per-TG lookup-table copy and `threadgroup_barrier` from `iq2_xxs` and `iq2_xs` (`smem = 0`).
   - Switched `iq2_xxs`, `iq2_xs`, `iq2_s`, and `iq1_s` unpacking to 64-bit register shifts, `popcount` sign parity, and `float4` activation loads.

## Correctness Verification

- **Perplexity (`llama-perplexity`, 8,192 tokens of C++ source, `-c 8192 -b 2048 -ub 512 --chunks 1`)**:
  - Stock `f8_e4m3`: `PPL = 2.0434 +/- 0.05374`
  - Optimized `f8_e4m3`: `PPL = 2.0447 +/- 0.05375`
  - Optimized `q4_0` KV: `PPL = 2.0492 +/- 0.05393`
- **Greedy decode parity (`llama-completion`, ~19.6k-token prompt, `--temp 0 --seed 42 -n 48`)**:
  - Character-for-character identical output between stock and optimized builds (exercises 32-TG decode `top_k` and `kernel_lightning_indexer_dec`).

## Live `llama-server` & System Tuning (36 GiB M3 Max)

Recommended server flags to avoid swap thrashing on 36 GiB RAM at 256k:

```bash
llama-server \
  -m NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf \
  -ngl 99 -c 262144 -np 1 -kvu -fa on \
  -ctk f8_e4m3 -ctv f8_e4m3 -b 2048 -ub 512 \
  -cram 512 -ctxcp 8 --fit off
```

Optional macOS settings (High Power Mode prevents sustained prefill GPU downclocking; higher wired limit adds ~1.6 GiB headroom):

```bash
sudo pmset -a powermode 2
sudo sysctl iogpu.wired_limit_mb=31744
```

On a live 19,626-token `/v1/chat/completions` request (`-c 262144`, `ProcessType=Interactive`):

| Config | Prefill | Decode (post-prefill) |
| --- | ---: | ---: |
| `powermode 0`, default wired (`30150 MB`) | `343.00 t/s` | `33.59 t/s` |
| `powermode 2`, `iogpu.wired_limit_mb=31744` | **`384.88 t/s`** | **`36.86 t/s`** |

## Tested & Rejected

- **Fewer experts for speed**: keeping 448 or 384 of 512 experts in each layer saves 2.9 or 5.8 GB, but prefill gains only 1-3% and decode does not change. It is useful to save memory, see above.
- **7 experts for each token**: the KL divergence is almost 2 times that of 8 experts.
- **Shorter thinking**: a bias on the end-of-thinking token, a bias against words like "Could" and "Wait", and an instruction to be brief did not save tokens reliably, or they caused guesses and failed tasks. `--reasoning-budget 1000` stops very long thoughts (longest one 19.8k -> 5.4k characters), but the total number of tokens stays the same.
- **Steering vectors for shorter thinking**: the best of 8 settings saved 32% of the thinking in a first scan, but only 8% of the tokens in a second test on 12 prompts. Another one wrote more tokens and passed fewer tasks.
- **`-ub 2048` on the live server**: needs 2.8 GB more wired memory than `-ub 512`, too much next to other apps on 36 GB.
- **`use_sparse = true` (`n_kv_max = top_k->ne[0]`) in `llama-graph.cpp`**: Made Metal `FLASH_ATTN_EXT` 2× slower on prefill (forces Q=1 `fa_vec` instead of 8×8 MMA) and 3.5× slower on decode (single-TG `mask_compress` over 262k entries).
- **Mismatched KV types (`-ctk f16 -ctv f8_e4m3`)**: Collapsed decode to `6–7 t/s`. Keep `-ctk` and `-ctv` matched.
- **Enabling `rs_replay` unconditionally for n-gram speculative decoding**: Added ~9% prefill overhead and extra graph reallocs on misses. Without `rs_replay`, `--spec-type ngram-mod` still accelerates verbatim reuse (`64–99 t/s`), so it is left opt-in rather than enabled by default.
- **`-ub 1024` / `-ub 2048` @ `d262144`**: Slower than `-ub 512` (`228.24` vs `225.09` / `207.07 t/s` baseline) due to `[n_kv, ub]` score/mask buffer growth.
