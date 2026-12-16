# qwen4-mac-turbo

Qwen4-35B-A3B at ~110 tok/s on a MacBook Pro M3 Max, about 2x plain llama.cpp decoding, with the same output quality.

This is a set of llama.cpp patches, a small GGUF tool and the benchmark scripts behind it. Everything is lossless: perplexity is unchanged, and greedy outputs match except for floating-point summation order.

> Status: draft, not published. Numbers below were measured on one machine (M3 Max 40-core GPU, 128 GB, macOS 27.2 beta, Q8_0 weights).

## Results

Greedy decoding through `llama-server`, 600 tokens of code / ~280 tokens of English prose, Qwen4-35B-A3B Q8_0, measured in one session with 3 interleaved runs each (the Mac had some background load):

| setup | code | prose |
|---|---|---|
| llama.cpp master (571cefa), plain decoding | 55.3 tok/s | ~55 tok/s |
| llama.cpp master, MTP drafting (n=4) + n-gram | 80.9 tok/s | 53.7 tok/s |
| **this repo** | **104.7 tok/s** (+29%) | **69.6 tok/s** (+30%) |

On an idle machine the same build reaches ~111 tok/s on code and ~73 tok/s on prose.

Copying/editing existing code (n-gram drafts hit): ~320 tok/s.

## What changed, and why it helps

Profiling showed two things: decoding on Metal is limited by the ~1400 dependent GPU steps per token (removing every barrier would give 86 tok/s instead of 57 for plain decoding), and in speculative decoding a quarter of the time went into the MTP draft passes, most of it not model compute.

1. **Pruned MTP draft head (lossless).** The MTP head scored all 248,320 tokens for every draft token (1.47 ms). A 32,768-token draft vocabulary ranked on a code corpus covers 99.88% of tokens; the draft head now costs 0.21 ms. The target model still verifies every token with the full vocabulary, so outputs do not change. `tools/add_draft_head.py` adds the pruned head to a GGUF.
2. **Faster draft sampling.** Metal TOP_K ran one threadgroup per row: a top-10 over 248K logits took 325 us per draft token. Splitting long rows across threadgroups takes it to ~25-40 us (9-11x).
3. **Fused hyper-connection mix.** Qwen4's hyper-connections run a chain of 6 small dependent ops twice per layer. Two new ops (`DSV4_HC_MIX` for 1 token, `DSV4_HC_GATE` for 2-8 tokens) cut it to 2-3 GPU steps. Plus exact rewrites: the 1/4 scale moves into the norm weight (power of two), the shared expert is added inside the residual combine, and graph build order lets independent matmuls run together.
4. **Tiled SSM convolution.** The DeltaNet conv kernel used 8192 threadgroups of 1 thread for one token, and transposed writes with a 32 KB stride in prefill. A tiled kernel: 9.2 -> 3.4 us per layer for decode.
5. **Q8_0 matvec tuning** for the 5-token verify batch (+13.7%).
6. **Prompt-cache fix for Claude Code.** Claude Code puts a per-session hash in the first system block, which defeats llama-server's prefix cache for DeltaNet models. `CLAUDE_CODE_ATTRIBUTION_HEADER=0` halves the first-prompt latency of a new session (22 s -> 11 s).

Tried and rejected (measured): DFlash2 drafter, Q6_K/Q5_K requants, q8 KV cache, indexer top-k reduction, deeper drafts (n=5/6), a grouped MoE kernel, level scheduling of the graph, resource-scoped and serial-encoder barriers, a separate 0.8B draft model.

## Reproduce

Needs an Apple Silicon Mac with enough memory for the model (the Q8_0 GGUF is ~60 GB with the n-gram table) and Xcode command line tools.

**1. Build the patched llama.cpp** (branch `qwen4-mac-turbo` of [RekarBotany/llama.cpp](https://github.com/RekarBotany/llama.cpp/tree/qwen4-mac-turbo), one commit on top of upstream `ca09e07`):

```sh
git clone -b qwen4-mac-turbo https://github.com/RekarBotany/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-tokenize llama-bench
```

**2. Add the pruned draft head to your Qwen4 GGUF.** Rank the vocabulary on text like what you generate (here: a folder of source code), then write a new GGUF with the 32K most frequent tokens as the MTP draft vocabulary:

```sh
find ~/code -name '*.py' -o -name '*.ts' -o -name '*.go' | head -5000 | xargs cat > corpus.txt
python3 tools/rank_vocab.py llama.cpp/build/bin/llama-tokenize Qwen4-35B-A3B-Q8_0.gguf corpus.txt ids.txt
LLAMA_CPP_DIR=llama.cpp python3 tools/add_draft_head.py ids.txt 32768 Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf Qwen4-35B-A3B-Q8_0-dh32k.gguf
```

Special tokens are always kept. The patched build also runs the original GGUF (with the full draft head). Upstream llama.cpp refuses the new GGUF because of the two extra tensors, so keep the original file if you also use upstream builds.

**3. Run the server:**

```sh
llama.cpp/build/bin/llama-server -m Qwen4-35B-A3B-Q8_0-dh32k.gguf --port 11435 \
  -c 262144 -np 4 --kv-unified --cache-reuse 256 -fa on -ub 2048 -b 4096 \
  --jinja --chat-template-file examples/qwen4-chat-template.jinja \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

`examples/qwen4-chat-template.jinja` is the model's template with two fixes for Claude Code (tool_reference blocks rendered as text, any reasoning effort accepted). `examples/claude-qwen` starts Claude Code against this server.

**4. Benchmark:** `bench/server_bench.sh <llama-server> <model.gguf> --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4` prints decode tok/s for the code and prose prompts. Compare against upstream llama.cpp with the original GGUF.

## Switches

All changes can be turned off at runtime for A/B tests:

| env | effect |
|---|---|
| `LLAMA_MTP_FULL_HEAD=1` | use the full 248K-token MTP head |
| `LLAMA_HC_MIX_MAX_TOKENS=0`, `LLAMA_HC_GATE_MAX_TOKENS=0` | disable the fused hyper-connection ops |
| `LLAMA_HC_FOLD_SCALE=0`, `LLAMA_HC_POST_X2=0` | disable the exact graph rewrites |
| `GGML_METAL_SSM_CONV_TILED=0` | old SSM_CONV kernels |
| `GGML_METAL_REORDER_EXT=0`, `GGML_METAL_RANGES_STRICT=1`, `GGML_METAL_FUSED_RANGES=0` | old concurrency tracking |
| `GGML_METAL_PROFILE_NODES=1` | per-op GPU time table at exit (runs ops one by one, slow) |
| `GGML_METAL_DEBUG_NO_BARRIER=1` | skip all barriers to measure their cost (output is WRONG) |
| `GGML_METAL_DEBUG_SKIPBAR_OPS=SCALE,MUL,...` | skip barriers in front of the listed ops (output is WRONG) |

## Notes

- macOS 27.2 beta returns nil from `newSharedEvent`, which crashes stock llama.cpp and Ollama with MTP. The branch falls back to `MTLEvent`.
- Under memory pressure (other large apps plus a 60 GB model) macOS evicts model pages and speed collapses to a few tok/s. `--mlock` keeps the model resident.
- Speculative decoding numbers depend on the text: code drafts well (65-80% acceptance), English prose less (27-40%).

## Upstream

Generic parts are being offered to llama.cpp as separate PRs (Metal TOP_K split, tiled SSM_CONV).
