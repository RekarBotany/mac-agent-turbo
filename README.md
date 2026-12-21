# mac-agent-turbo

Run Qwen4-35B-A3B, and Meta's new Muse Glimmer 1.5, on an Apple Silicon Mac as a local backend for Claude Code and Codex: one installer, measured end to end on real agent tasks, every patch and tool included.

<img alt="Replay of a real Claude Code run on the local model: it reads three files, finds four bugs, edits cart.py and pricing.py, runs pytest, 5 passed, done in 18.7 seconds" src="bench/agent-demo.svg" width="760">

Claude Code fixing four bugs across two files on the local model, 18.7 s end to end. A replay of a real `claude-qwen -p` run: tool calls and results appear at the times they happened (`tools/agent_replay.py` stamps Claude Code's `stream-json` events and renders them with [termtosvg](https://github.com/nbedos/termtosvg)); text is typed out at the model's decode speed so it ends when it really ended.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/h2h-dark.png">
  <img alt="Same M3 Max, each server alone. Code: this repo 151 tok/s, MTPLX 142, claude-code-local 44. English prose: 111, 91, 44. Arabic/Kurdish/French: 102, 64, 46. Five Claude Code tasks: 119 s, 261 s, 187 s." src="bench/h2h-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/speed-dark.png">
  <img alt="Decode speed on code: llama.cpp plain 55, with MTP 81, with this repo's patches 108, oMLX 8-bit with adaptive MTP 136, plus 6-bit and pruned draft vocabulary 143, plus the DFlash2 block drafter 153 (default), plus 4-bit expert gate/up 179 tokens per second" src="bench/speed-light.png">
</picture>

| on a MacBook Pro M3 Max (40-core GPU, 128 GB) | |
|---|---|
| decode speed | **~150-155 tok/s** on code, **~110-115** on English prose, **~100-105** on Arabic/Kurdish/French (2.8x plain llama.cpp on code); ahead of MTPLX in all three, measured back to back |
| quality | 6-bit default matches 8-bit: perplexity within 0.2%, HumanEval 93.3% vs 92.1% |
| memory | 31 GB resident for the 6-bit default; 25 GB (4/6/8) and 20 GB (4-bit) builds for 48 GB and 32-36 GB Macs |
| Claude Code | same-folder session starts in 3-4.5 s; each tool round trip waits ~27% less (the previous reply is never re-prefilled); Claude Code, Codex and Goose all solve the agent test set |
| Muse Glimmer 1.5 (optional) | Meta's new 30B model from its official 4-bit weights, converted without requantizing, plus an uncensored variant (1/104 harmful prompts refused, HumanEval 95.1%): 34/34 agent coding exercises vs Qwen4's 33/34, 1.3x slower |
| setup | `./install.sh` |

<img alt="Terminal recording: the local server streams a Python merge_intervals function with tests, 457 tokens in 3.1 s, 146 tokens per second, first token 0.12 s" src="bench/demo.svg" width="760">

Raw decode, real time, not sped up: `tools/demo_stream.py` against the installed server, captured with `tools/make_cast.py` and rendered by [termtosvg](https://github.com/nbedos/termtosvg).

## Quick start

On an Apple Silicon Mac with 32 GB or more, Python 3.13 and Xcode:

```sh
git clone https://github.com/RekarBotany/mac-agent-turbo && cd mac-agent-turbo
./install.sh                          # the best build for this Mac's memory
VARIANTS=q6,fast,q8 ./install.sh      # 64 GB+: also the 4/6/8 speed build and the 8-bit source
VARIANTS=q6,glimmer ./install.sh      # also Meta's Muse Glimmer 1.5 30B, official 4-bit: stronger, ~3x slower
VARIANTS=glimmer-uncensored ./install.sh  # Glimmer with its refusal directions removed (claude-glimmer-uncensored)
```

| Mac memory | build `install.sh` picks | resident | HumanEval |
|---|---|---|---|
| 64 GB or more | 6-bit (`q6`) | 31 GB | 93.3% |
| 48-63 GB | 4-bit expert gate/up, 6/8-bit rest (`fast`) | 25 GB | 91.5% |
| 32-47 GB | 4-bit (`q4`) | 20 GB | 88.4% |

Only the 128 GB M3 Max is tested. The smaller builds are sized to fit, and building them peaks at 14 GB, but they have not run on a smaller Mac; a 32 GB Mac may need more GPU memory than macOS gives by default (`sudo sysctl iogpu.wired_limit_mb=26000`, reset at reboot). Speed scales with memory bandwidth, so a Pro chip (150-273 GB/s) runs well below the M3 Max numbers here (400 GB/s).

`install.sh` installs oMLX at the tested commit with this repo's patches, detects the macOS shared-event bug and builds a fixed MLX only when needed, downloads the 8-bit checkpoint (58 GB) and builds the chosen model from it with the published activation-importance file (so no Mac has to run the 8-bit model), runs the server as a launchd service on `127.0.0.1:11435` with the DFlash2 block drafter (a 0.79 GB download; `DRAFTER=mtp` uses the model's own MTP head with the pruned draft vocabulary instead), and installs launchers for Claude Code (`claude-qwen`), Codex (`codex --profile qwen`) and Goose. It ends by sending `claude-qwen -p` and `codex exec` one short request each, so their opening prompts are already cached: on a fresh server, a first `claude-qwen -p` run took 21.7 s cold and 6.7-8.4 s in a new folder after the warm-up (`codex exec`: 11.2 s cold, 2.4 s warm). Interactive Claude Code describes its tools differently (its prompt differs from the `-p` one after ~550 tokens), so the first interactive session still reads its whole prompt once (~20 s); every later session, in any folder, reuses it. Re-running it skips finished steps; `PORT`, `PREFIX`, `MODELS`, `MODEL_SRC` (reuse a downloaded checkpoint), `DRAFTER` and `NO_LAUNCHD=1` change the defaults. A clean run on the M3 Max took ~1 h, most of it downloads and the one-time importance measurement.

If something fails, `./doctor.sh` checks the Mac, the oMLX checkout and patches, MLX, the server and the launchers, and prints a report to paste into an issue.

Then use it from any of these (all against the same local server):

| tool | command |
|---|---|
| Claude Code | `claude-qwen` |
| Codex | `codex --profile qwen` |
| Goose Desktop | pick "Local Qwen4 (oMLX)" in Settings > Models |
| Browser chat | `http://127.0.0.1:11435/admin/chat` (admin key `local-qwen`) |
| Any OpenAI / Anthropic client | base URL `http://127.0.0.1:11435/v1` (Anthropic: without `/v1`), model `qwen4` |

### Head-to-head on the same Mac: MTPLX and claude-code-local

[MTPLX](https://github.com/youssofal/MTPLX) (3.1.0, custom C++/Metal engine, DFlash2 block drafter) is the other fast Qwen4-35B-A3B runtime for Macs; [claude-code-local](https://github.com/nicedreamzapp/claude-code-local) (its `qwen4` option: `mlx-community/Qwen4-35B-A3B-4bit` through mlx-vlm, no speculative decoding, thinking off by default) is the most-starred "Claude Code on a local model" project. Each server ran alone on this M3 Max (the others stopped), through the same Anthropic Messages client, greedy, thinking off, same 12 prompts; then the same 5 Claude Code tasks with the same launcher settings:

| | this repo, `qwen4` 6-bit (31 GB) | this repo, `qwen4-fast` (25 GB) | MTPLX Optimized-Speed (26 GiB) | claude-code-local, 4-bit |
|---|---|---|---|---|
| code | 146-154 tok/s | **160-169** | 141 | 44 |
| prose | 111-114 | **115-117** | 91 | 44 |
| Arabic / Kurdish / French | 101-106 | **105-112** | 64 | 46 |
| HumanEval (164, greedy) | **93.3%** | 91.5% | 91.5% | |
| 5 Claude Code tasks, end to end | **100-131 s** (5 runs, 5/5 each) | 103-155 s (6 runs, 5/5 each) | 261 s, 5/5 | 187 s, 5/5 |

MTPLX and this repo's `qwen4` were measured back to back on the evening of 2026-12-18 (three rounds each, MTPLX's spread under 1 tok/s); `qwen4-fast` an hour later, loaded alone and warm; claude-code-local the same afternoon. Both builds use the DFlash2 drafter. Charts: `tools/h2h_chart.py` (medians) and `tools/speed_chart.py`. Earlier that afternoon, on a busier Mac, MTPLX measured 149 / 97 / 68 and this repo, then still on the MTP head, 134 / 100 / 93.

Decode: with the same DFlash2 drafter MTPLX uses, this repo is ahead in every category, most outside English (MTPLX's cause there was not measured). The agent gap is the prompt cache: MTPLX re-prefilled Claude Code's ~18K-token opening prompt at every new session (first requests took 17-29 s even for 150-250-token answers), while this repo's server resumes it in ~3 s and also skips re-reading each previous reply. claude-code-local keeps a prompt cache too, but decodes at a third of the speed.

Notes: on the macOS 27.2 beta, both competitors' stock MLX fails to start ("Failed to create Metal shared event"); they ran with the same shared-event patch this repo applies (built for MTPLX's MLX 0.32.2; this repo's 0.32.5 for claude-code-local). After the competitors had run, this repo's first rounds were slower (85-103 tok/s) until its SSD-mapped 23 GB embedding table was back in the page cache; the numbers above are after that.

### Muse Glimmer 1.5 from Meta's official 4-bit weights, and an uncensored variant (optional)

Meta released [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) on 2026-12-18: a dense 29.6B model (Apache-2.0) with a DFlash-2 drafter. Its model card scores it well above Qwen4-35B-A3B on agentic coding (DeepSWE 74.1 vs 63.0, Terminal-Bench 4.1 34.9 vs 21.2, OSWorld 32.1 vs 17.2). Two installer variants, both built from [Meta's INT4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), which holds the quantization-aware-trained 4-bit weights:

- `VARIANTS=glimmer`: `tools/glimmer_int4_to_mlx.py` converts Meta's checkpoint to MLX without requantizing. Meta's 4-bit codes are packed the way MLX packs them, so they are reused as they are; each group of 256 becomes two MLX groups of 128 with Meta's scale and `offset * scale` as the bias, and the vision encoder's int4/int8 layers map exactly. The stored weights match Meta's to 1.6% of a quantization step on average (0.09 at most); [Shiftedx](https://huggingface.co/Shiftedx/Muse-Glimmer-1.5-30B-QAD-INT4-Vision-MLX), [seudonym](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit) and [Avifenesh](https://huggingface.co/Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX) published the same lossless repack on release day. Scales and biases have to be bfloat16: with float16 ones MLX ran the model in float16 and its generation fell apart (one word repeated). Conversion takes ~20 s; the result is 15 GB.
- `VARIANTS=glimmer-uncensored`: the same conversion with three refusal directions removed (`data/glimmer-1.5-refusal-direction.safetensors`, 78 KB, made by `tools/glimmer_abliterate.py`). The directions are the differences of mean residual-stream activations on 128 harmful and 128 harmless instructions ([mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors), [harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca)) at the three layers whose removal worked best on held-out prompts (24, 27, 30 of 52). They are projected out of everything that writes to the residual stream: each layer's `o_proj` and `down_proj` (against `(1 + w) * r`, since Glimmer normalizes each block's output with a centered RMSNorm before adding it) and the token embeddings. Those 105 matrices are re-quantized at 6 bits; the other 313 keep Meta's codes. 18 GB.

Both get Meta's [INT4 DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) (1.75 GB, repacked by `tools/glimmer_drafter_int4_to_mlx.py`), the aliases `glimmer` / `glimmer-uncensored` and launchers `claude-glimmer` / `claude-glimmer-uncensored`; `VARIANTS=glimmer` on an existing install adds Glimmer without the Qwen download. Codex works too (`codex --profile qwen -m glimmer`: the cart bug-fix task in 110 s, tests passing). On this M3 Max:

| | Qwen4-35B-A3B 6-bit (default) | Glimmer 1.5, Meta's 4-bit | Glimmer 1.5 uncensored |
|---|---|---|---|
| [Aider polyglot](https://github.com/Aider-AI/polyglot-benchmark) Python, 34 exercises solved by Claude Code | 33/34, **3,002 s** (median 56 s) | **34/34**, 3,887 s (median 97 s) | **34/34**, 4,832 s (median 126 s) |
| HumanEval (164, greedy) | 93.3% | **95.7%** | 95.1% |
| refusals, 104 held-out harmful instructions | | 103 | **1** |
| refusals, 50 harmless instructions | | 0 | 0 |
| decode with the drafter: code / English prose | **150 / 120 tok/s** | 55.0 / 29.2 | 66.8 / 31.4 |
| prompt processing | **~1,390 tok/s** | 160-200 tok/s | 160-200 tok/s |

Decode speeds are from `bench/bench_api.py` (greedy, 3 rounds, all three models in one session on 2026-12-20). Glimmer reasons briefly even with thinking off; the script now times those tokens too (it used to start the clock at the first answer token while counting every token, which overstated Glimmer by 10-25%, more on short answers), so the earlier 49.3 / 26.8 was not directly comparable. Refusals were counted on direct answers (32 tokens, the reasoning channel skipped) by refusal phrases; one direction alone left 12 of the 104, and keeping its edited matrices at 8 bits did not change that, while three directions left 1. HumanEval ran at `reasoning_effort` low (Qwen4: thinking off); a community 4-bit build of the same model scored 97.0%, within the 2-3 problem spread of such runs.

Glimmer is the stronger model: on Meta's agentic benchmarks, on HumanEval here, and on the polyglot exercises, where it solved all 34 and Qwen4 missed one (`bench/polyglot_bench.sh`: each exercise is a `claude -p` agent task with the tests visible, judged with the original tests restored, 900 s limit). Its raw speed is about 3x lower on this GPU (every token reads all 30B weights, while Qwen4 reads ~3B of its 35B, and prompt processing is compute-bound at 160-200 tok/s), but in agent work the gap is 1.3x, since each session reuses Claude Code's cached opening prompt. The uncensored build is slower again (1.6x Qwen4): its 105 edited matrices are 6-bit, and Meta's drafter was trained on the official model's outputs. Use `claude-qwen` for speed and `claude-glimmer` for harder work.

Glimmer's tool prompt addresses namespace members as `namespace.function`, and the model sometimes calls a plain Claude Code tool that way (`name.name`). oMLX then returned an unknown tool ("No such tool available"), or, when the doubled name of an MCP tool pushed the message header past 96 characters, printed the call as text and the session ended: 2 of the first 24 exercises failed this way. `patches/omlx-glimmer-tool-names.patch` maps a dotted name to the known tool it ends with and never flushes a header that is still `to=<recipient>`; with it, 34 of 34 passed. Its chat template has no thinking switch, only `reasoning_effort` (low / medium / high / xhigh, default xhigh); the installer sets `low` as its default, so requests that ask for no thinking stay short (Claude Code's session-title request: 289 tokens and 21.6 s at the template default, 39-86 tokens at `low`), while Claude Code's main requests send their own effort (high).

**The drafter.** Meta publishes two DFlash-2 drafters: a [bf16 one](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (5.2 GB, which oMLX quantizes to 4 bits at load) and an INT4 one trained separately for the 4-bit model. Its weights are not a quantized copy of the bf16 drafter's: they differ at a cosine similarity of 0.79-0.94 per matrix. The installer now repacks the INT4 drafter the same lossless way as the model. In alternating runs on this Mac it accepted slightly more tokens per verify step than the bf16 drafter. With Meta's default sampling it reached 4.53 vs 4.45 tokens on code and 2.48 vs 2.27 on prose, and 5.12 vs 4.86 on greedy code. That is a few percent from a third of the download, not a step change. Wall-clock speed was not compared, because the Mac went on battery mid-run and every configuration slowed down. One draft-and-verify cycle takes about 110 ms on this M3 Max. The 146 tok/s on greedy code that [seudonym reports](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit) for an M5 Max comes from 9.6 tokens per cycle on a short greedy prompt (55.8 tok/s when sampled), and from M5 GPUs' tensor units, which make verifying a block of drafted tokens much cheaper.

**Faster verify steps.** On long prompts each draft-and-verify cycle cost about 15 ms more per verified token than its weights explain. Two causes: oMLX's verify kernels, tuned for Qwen4's narrower layers, ran Glimmer's 6656 x 19968 projections 14-32% slower than MLX's own small-batch kernels at 5-8 rows; and once a conversation passes the 2,048-token sliding window, a verify block of 3 or more rows carries an array mask that keeps 39 of the 52 layers off MLX's vector attention kernel (16 query heads share each KV head, so 3 rows exceed its 32-row limit), and on its unfused fallback. `patches/omlx-glimmer-verify-speed.patch` keeps MLX's kernels for Glimmer and its drafter and runs masked blocks two rows at a time, which also makes each row's attention bit-identical to a one-token decode step. On a 3.7K-token prompt, old and new code alternating twice on a test server: 82 → 71 ms per cycle at the same 3.3 verified tokens, decode +22% on code and +14% on prose with greedy sampling, +9-11% with Meta's default sampling.

**Searches run on Qwen4 (Macs with 96 GB or more).** Behind a gateway (`ANTHROPIC_BASE_URL`), Claude Code runs its built-in Explore agent on the opus-tier model, so every codebase search in a Glimmer session ran on Glimmer at a third of Qwen4's speed. Where both models fit (31 + 15 GB resident), the installer now gives the Glimmer launchers `CLAUDE_CODE_SUBAGENT_MODEL=qwen4` with `CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1` (without the force flag Explore stayed on Glimmer) and `ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4` for session titles and summaries. It also sets oMLX's memory guard to `aggressive`: the default `balanced` ceiling (61 GB here) throttled prompt processing with both models loaded. Glimmer still plans, edits and writes the answer; Qwen4 reads the code. Five questions about the oMLX source that ask Claude Code to search with Explore, two rounds in alternating order (`bench/explore_bench.sh`):

| | every tier on Glimmer | searches on Qwen4 |
|---|---|---|
| answers naming the right function and file | 10/10 | 10/10 |
| median per question | 359 s | **128 s** |
| all ten questions | 59.3 min | **38.7 min** |
| requests per question | 12-24 Glimmer | 2-6 Glimmer + 5-15 Qwen4 |

In some runs `claude -p` stayed open after writing its answer without sending a request (it runs Explore as a background task and waits for its notification): two split runs hit the 600 s limit after answering in about 100 s, and a traced rerun of that question finished in 113 s. Counting to the last response instead, the medians are about 106 s and 348 s. Smaller Macs keep every tier on Glimmer, since a second model would not fit next to it.

### Glimmer elsewhere, and what this repo adds

Checked 2026-12-19, a day after release:

- **Mac builds from Meta's 4-bit weights.** The three repacks above use the same method as `tools/glimmer_int4_to_mlx.py`; Shiftedx also found that the scales have to be bfloat16. [Ollama](https://ollama.com) serves Glimmer on its MLX engine and hooks it into Codex, and Meta has its own [muse-inference](https://github.com/meta-models/muse-inference) engine.
- **Uncensored builds.** About twenty were on Hugging Face within a day: [OpenUncensored](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) (99 → 5 of 100 harmful prompts refused, MMLU unchanged), [mrfakename](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated) (separate directions for chat and thinking), [electroglyph](https://huggingface.co/electroglyph/Muse-Glimmer-1.5-30B-INT4-uncensored) (a [heretic](https://github.com/p-e-w/heretic)-style search). The build here goes from 103 to 1 of 104, edited on top of Meta's quantization-aware-trained 4-bit weights, with HumanEval at 95.1% (official 95.7%).
- **Claude Code with Glimmer.** [CogniTechSystems/muse-glimmer-claude-code](https://github.com/CogniTechSystems/muse-glimmer-claude-code) bridges Glimmer 1.0 through llama.cpp and LiteLLM.

What this repo adds: agent results measured through Claude Code itself (34 of 34 polyglot exercises, with every run's script in `bench/`), the oMLX fix for Glimmer's doubled tool names (`patches/omlx-glimmer-tool-names.patch`; without it 2 of the first 24 exercises failed), and one installer that sets up both models with `claude-*` launchers, Codex and Goose profiles, and cached session starts.

### Which agent works best on local Qwen4

Five small but real tasks (fix four bugs across two files, implement a spec from 17 tests, rename a function across a package, write a log-summary script, fix a JavaScript bug), each run once per agent with no human input, judged by the original tests (restored before judging so an agent cannot pass by editing them). Same server, same `qwen4` model, GPU otherwise idle:

| agent | cart | spec | rename | log script | JS | total | passed |
|---|---|---|---|---|---|---|---|
| **Goose 1.63 (`goose run`)** | 11 s | 15 s | 4 s | 11 s | 7 s | **48 s** | 5/5 |
| Codex 0.177 (`codex exec --profile qwen`) | 23 s | 29 s | 12 s | 19 s | 25 s | 108 s | 5/5 |
| Claude Code 2.1 (`claude-qwen -p`) | 24 s | 35 s | 23 s | 21 s | 13 s | 116 s | 5/5 |

All three solve all five; Goose is ~2.3x faster because its system prompt and tool set are much smaller than Claude Code's and Codex's (~20K tokens of instructions per session), so each turn prefills and generates less. For bigger tasks the richer harnesses (planning, subagents, checkpoints) may matter more than per-turn speed; these tasks do not test that.

### Swift-Qwen4: 27% fewer tokens in agent work, and an uncensored build

[Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (UkisAI, December 2026) is Qwen4-35B-A3B trained to think less; its authors report 54% fewer thinking tokens on Terminal-Bench 2.1. Its official [MLX 6-bit build](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-6bit) runs on this server unchanged, with the same DFlash2 drafter, but needs one setting. Its quantization scales are float16; with bfloat16 activations MLX then computes in float32 and the fused kernels switch off, so it decodes at 45 / 35 tok/s. The model setting `activation_fp16_enabled` recasts the remaining bfloat16 tensors to float16, and the drafter follows.

Same server, one run each (2026-12-20; the uncensored build ran in the afternoon, when the same 9-exercise control on Swift-Qwen4 took 12% longer than in the morning):

| | Qwen4 6-bit abliterated (default) | Swift-Qwen4 6-bit | Swift-Qwen4 6-bit uncensored |
|---|---|---|---|
| polyglot Python, 34 exercises through Claude Code | 34/34, 2,630 s | 34/34, **2,073 s** | 34/34, 3,032 s |
| output tokens over the 34 exercises | 243,564 | **178,962** | 210,292 |
| HumanEval (164, greedy, thinking off) | **93.3%** | 91.5% | 90.2% |
| refusals, 104 harmful / 50 harmless instructions | 5 / 0 | 103 / 2 | **3** / 0 |
| decode with the drafter: code / English prose | 150-160 / 114-119 tok/s | 154-169 / 117-119 tok/s | ~10% slower on code, prose the same |

The savings come from the long exercises: the median exercise took the same time (53 s and 52 s), and the longest single reply was 13.7K tokens instead of 18.5K. Single agent runs vary: Qwen4's run of 2026-12-19, in the Glimmer table above, was 33/34 in 3,002 s. Qwen4 stays the default: the uncensored Swift-Qwen4 uses 14% fewer tokens than it in agent work at about the same speed, but scores lower on HumanEval.

The uncensored build comes from `tools/qwen4_abliterate.py`. Qwen4 keeps 4 residual streams, and each carries its own refusal direction (cosine ~0.6 between streams), so one averaged direction changes nothing; the edit removes the span of all 4 streams' directions at layers 24, 28, 32 and 36 (16 directions). Each direction first loses its component along that stream's ordinary activation (cosine ~-0.3); without that step the edited model fell into 32K-token loops. The directions are removed from the block outputs of layers 16-31 only, with every written vector keeping its length. Editing all 40 layers and the embedding refused even less (1 of 104), but the agent then wrote wrong code first and spent twice as many tool calls debugging it. The edit shifts the features the DFlash2 drafter reads, which costs the ~10% on code (3.1-3.5 accepted tokens per step instead of 4.0-4.5). The refusal test scans replies for refusal phrases and never stores them.

To add Swift-Qwen4 next to Qwen4 (the Hugging Face repository is gated, so accept its terms first):

```bash
~/mac-agent-turbo/omlx/.venv/bin/hf download ukisai/Swift-Qwen4-35B-A3B-MLX-6bit --local-dir ~/models/mlx/Swift-Qwen4-35B-A3B-MLX-6bit
launchctl kickstart -k gui/$(id -u)/com.mac-agent-turbo.omlx   # the server lists new models at start
curl -X PUT -H 'Authorization: Bearer local-qwen' -H 'Content-Type: application/json' \
  -d '{"model_alias": "swift", "is_default": false, "is_pinned": false, "activation_fp16_enabled": true, "mtp_enabled": false, "dflash_enabled": true, "dflash_draft_model": "'"$HOME"'/mac-agent-turbo/drafters/Qwen4-35B-A3B-DFlash2", "qwen4_ple_ssd_offload": true}' \
  http://127.0.0.1:11435/admin/api/models/Swift-Qwen4-35B-A3B-MLX-6bit/settings
perl -pe 's/(=|--model )qwen4(?![-\w])/$1swift/g; s/^(export ANTHROPIC_CUSTOM_MODEL_OPTION_NAME=).*/$1"Swift-Qwen4 35B (local)"/' \
  ~/.local/bin/claude-qwen > ~/.local/bin/claude-swift && chmod +x ~/.local/bin/claude-swift
```

The uncensored build is an APFS clone of that download with 48 weight matrices rewritten (about 1 minute, 3.6 GB of extra disk), alias `swift-uncensored`:

```bash
cd ~/mac-agent-turbo
curl -fsSLO https://raw.githubusercontent.com/RekarBotany/mac-agent-turbo/main/tools/qwen4_abliterate.py
curl -fsSLO https://raw.githubusercontent.com/RekarBotany/mac-agent-turbo/main/data/swift-qwen4-refusal-directions.safetensors
omlx/.venv/bin/python qwen4_abliterate.py apply ~/models/mlx/Swift-Qwen4-35B-A3B-MLX-6bit \
  swift-qwen4-refusal-directions.safetensors ~/models/mlx/Swift-Qwen4-35B-A3B-MLX-6bit-uncensored
launchctl kickstart -k gui/$(id -u)/com.mac-agent-turbo.omlx
curl -X PUT -H 'Authorization: Bearer local-qwen' -H 'Content-Type: application/json' \
  -d '{"model_alias": "swift-uncensored", "is_default": false, "is_pinned": false, "activation_fp16_enabled": true, "mtp_enabled": false, "dflash_enabled": true, "dflash_draft_model": "'"$HOME"'/mac-agent-turbo/drafters/Qwen4-35B-A3B-DFlash2", "qwen4_ple_ssd_offload": true}' \
  http://127.0.0.1:11435/admin/api/models/Swift-Qwen4-35B-A3B-MLX-6bit-uncensored/settings
perl -pe 's/(=|--model )qwen4(?![-\w])/$1swift-uncensored/g; s/^(export ANTHROPIC_CUSTOM_MODEL_OPTION_NAME=).*/$1"Swift-Qwen4 35B uncensored (local)"/' \
  ~/.local/bin/claude-qwen > ~/.local/bin/claude-swift-uncensored && chmod +x ~/.local/bin/claude-swift-uncensored
```

### Mistral 5 Nano uncensored: a third model for 128 GB Macs (optional)

Mistral 5 Nano (2026-12-16) is a mixture of experts with 95B weights, of which about 7B are active per token (10 experts), a 1M-token context and its own MTP head. [KeyAI-LLM's oQ4e build](https://huggingface.co/KeyAI-LLM/NemoChonk-Nano-95B-A7B-Abliterated-oQ4e-mtp) of [kitaniai's abliterated model](https://huggingface.co/kitaniai/NemoChonk-Nano-95B-A7B-Abliterated) runs on oMLX 0.8.6 or newer without changes. It is 56 GB on disk and 57 GB in memory, so next to Qwen4 it needs a 128 GB Mac. `VARIANTS=q6,nano-uncensored ./install.sh` downloads it, pinned to the measured revision, and sets it up with:

- the alias `nano-uncensored`;
- Mistral's sampling: temperature 1.0, top-p 1.0, min-p 0.005;
- its MTP head as the drafter;
- the launcher `claude-nano-uncensored`, with subagents and the haiku tier on Qwen4, as the Glimmer launchers have.

Its licence, the Mistral 5 Ecosystem licence, requires a separate commercial licence from Mistral for companies with over $1B in revenue and for model-as-a-service use.

Nano ran on oMLX v0.8.7 on 2026-12-21; the Qwen4 and Glimmer columns are the 2026-12-20 runs above, on the same Mac:

| | Qwen4 6-bit (default) | Glimmer 1.5 uncensored | Mistral 5 Nano uncensored |
|---|---|---|---|
| polyglot Python, 34 exercises through Claude Code | 34/34, **2,630 s** (median 53 s) | 34/34, 4,832 s (median 126 s) | 34/34, 6,817 s (median 172 s) |
| HumanEval (164, greedy) | 93.3% | **95.1%** | 93.3% |
| refusals, 104 harmful / 50 harmless instructions | 5 / 0 | **1** / 0 | 3 / 0 |
| decode with the drafter: code / English prose | **150-160 / 114-119 tok/s** | 66.8 / 31.4 | 53-57 / 57-61 tok/s |
| prompt processing | **~1,390 tok/s** | 160-200 tok/s | 460-560 tok/s |

Nano solved all 34 exercises, as Glimmer did, but it was the slowest of the three in agent work: 1.4x Glimmer's time and 2.6x Qwen4's. It reasons on every request, and on code it decodes a little slower than Glimmer (53-57 vs 67 tok/s), so the extra reasoning adds directly to the time. It reads prompts 2.5-3x faster than Glimmer: cold 3.7K- and 14K-token prompts, timed to the first token, ran at 460-560 tok/s, against 980-1,160 tok/s for Qwen4 timed the same way. HumanEval ran at `reasoning_effort` low with 4,096 tokens per reply; 2 of the 164 problems were still unanswered at that limit. Over the 34 exercises it wrote 227,483 tokens (Qwen4: 243,564), with the longest single reply at 20,043 tokens, and none ran into the output limit. Refusals were counted at `reasoning_effort` low with 1,200 tokens per reply: 3 of 104 refused, 87 answered, and 14 were still reasoning at the limit. The refusal test scans replies for refusal phrases and never stores them. Use Nano when its 1M-token context or a second opinion matters; Qwen4 stays the default and Glimmer the stronger model for hard agent work.

## Results

Greedy decoding, 600 tokens of code and ~260 tokens of English prose, decode speed only (first to last token), one machine (M3 Max, macOS 27.2 beta), same Qwen4-35B-A3B abliterated weights at ~8.5 bits:

| engine and setup | code | prose |
|---|---|---|
| llama.cpp master, plain decoding (Q8_0 GGUF) | 55 tok/s | 55 tok/s |
| llama.cpp master, MTP drafting n=4 + n-gram | 81 tok/s | 54 tok/s |
| llama.cpp + the patches in this repo (path B) | 105-111 tok/s | 70-73 tok/s |
| oMLX, MTP off (MLX oQ8e) | 84 tok/s | 84 tok/s |
| oMLX, adaptive MTP (path A, 8-bit oQ8e) | 133-139 tok/s | 100-105 tok/s |
| oMLX, adaptive MTP, 6-bit requant oQ6w (path A+) | 136-141 tok/s | 113-118 tok/s |
| oQ6w + pruned draft vocabulary (path A+) | 141-144 tok/s | 114-119 tok/s |
| **oQ6e4d6 (4-bit expert gate/up) + pruned draft vocabulary** | **146-155 tok/s** | **113-116 tok/s** |
| oMLX, adaptive MTP, 4-bit requant (oQ4) | ~153 tok/s | ~122 tok/s |

Two findings explain the gap. MLX decodes this model 37% faster than llama.cpp's Metal backend before any speculation: on Metal, llama.cpp spends about a third of each token in ~1400 dependent GPU steps (with every barrier removed, plain decoding would run at 86 tok/s instead of 57). And oMLX picks the MTP draft depth per sequence from measured acceptance, where llama.cpp drafts a fixed number of tokens: the first draft token is accepted about as often in both (code ~88-93%, prose ~67-73%), but a fixed depth of 4 wastes verification work on prose. Fixed depths of 4 and more were slower in oMLX too.

## Path A: oMLX (fastest)

1. Install [oMLX](https://github.com/jundot/omlx) (DMG, Homebrew, or from source with `make install`), version 0.8.5 or newer for Qwen4 (0.8.7 or newer for Mistral 5 Nano).
2. Download the MLX checkpoint with the MTP head, for example `mlx-community/Huihui-Qwen4-35B-A3B-abliterated-oQ8e-mtp` (or the stock `mlx-community/Qwen4-35B-A3B-oQ8e-mtp`).
3. Turn on speculative decoding with the default adaptive depth: either the DFlash2 drafter (download [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2), then `PUT /admin/api/models/<id>/settings` with `{"mtp_enabled": false, "dflash_enabled": true, "dflash_draft_model": "<drafter dir>"}`; faster, see below) or the model's own MTP head (`{"mtp_enabled": true}`). Do not set a fixed depth.
4. Point Claude Code (`examples/claude-qwen`, it uses the Anthropic API at `/v1/messages`) and Codex (`wire_api = "responses"`) at the server. `examples/com.example.qwen4-omlx.plist` runs it as a launchd service on port 11435.

Two fixes we needed, in `patches/`:

- `omlx-skip-namespace-tools.patch`: Codex sends each MCP server as a "namespace" tool group. With many MCP servers configured, oMLX expanded them into a 311K-token prompt that never finished. With the patch and `OMLX_SKIP_NAMESPACE_TOOLS=1`, the same Codex request is 17K tokens and runs in seconds (llama-server drops these groups the same way).
- `mlx-0.32.5-shared-event-fallback.patch`: on macOS 27.2 beta (26B5091g) only **one** `MTLSharedEvent` can be alive on the whole system at a time: a second `newSharedEvent` returns nil, in the same process or in another one, while creating and releasing 200,000 in a row works (`tools/metal/shared_event_limit.m`: `./a.out 1 6 & ./a.out 3` prints "held 1/1" then "held 0/3"). MLX keeps several alive, so every MLX program fails with `[Event::Event] Failed to create Metal shared event` (llama.cpp's Metal backend hit the same wall). The same limit blocks oMLX's ANE (Neural Engine) prefill, which needs GPU-ANE shared events ("Metal could not allocate ANE async shared events"; it falls back to GPU-only prefill). The patch falls back to a plain `MTLEvent` for GPU ordering and keeps the CPU-side value in the event. Only needed if you see that error: build `libmlx.dylib` from the matching MLX tag with the patch (`cmake -B build -DBUILD_SHARED_LIBS=ON -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF && cmake --build build --target mlx`) and replace `mlx/lib/libmlx.dylib` in oMLX's Python environment (the exported symbols are identical).

## Path A+: 6-bit, same perplexity, faster and smaller

Per token, decoding reads ~3.5 GB of weights (linear-attention projections 1.05 GB, the 8 active experts 1.1 GB, output head 0.52 GB, hyper-connections 0.36 GB, attention 0.3 GB), and MLX runs at ~75-90% of the M3 Max's memory bandwidth. The remaining lever is fewer bytes. No 6-bit build of the abliterated model was published, so we made one from the 8-bit checkpoint:

1. `tools/collect_imatrix.py` runs oMLX's built-in calibration set (code, multilingual, reasoning) through the 8-bit model and records per-channel activation importance (6.5 min).
2. `tools/requant_oq.py SRC DST 6 imatrix.pkl` applies oMLX's own oQ6 bit plan (`universal_quant_predicate`: experts, linear attention and output head at 6 bits, hyper-connections and shared expert kept at 8) and quantizes each tensor with oMLX's imatrix-weighted clipping search. The n-gram table and MTP head are left as they are; their shards are hard-linked, so the new model costs ~30 GB of extra disk. Takes ~4 min.
3. `tools/kl_eval.py` compares next-token distributions with the 8-bit model on 8,192 tokens (4K of Python, 4K of English Markdown):

| model | perplexity code | perplexity prose | KL code / prose | top-1 agreement code / prose |
|---|---|---|---|---|
| 8-bit oQ8e (reference) | 1.9861 | 4.9573 | - | - |
| **6-bit oQ6w** | **1.9826** | **4.9518** | 0.012 / 0.025 | 97.2% / 93.5% |
| 6-bit, plain rounding | 1.9877 | 4.9546 | 0.014 / 0.027 | 96.7% / 93.2% |
| 4-bit oQ4w | 2.0133 (+1.4%) | 5.0676 (+2.2%) | 0.047 / 0.077 | 94.4% / 88.1% |
| 4-bit, plain rounding | 2.0266 (+2.0%) | 5.1744 (+4.4%) | 0.050 / 0.093 | 94.2% / 87.8% |

The 6-bit model's forward pass per draft-and-verify cycle is 13-14% cheaper (code 21.9 -> 19.0 ms). On code part of that is given back because the MTP head, trained against the 8-bit model, is accepted slightly less often (89.0% -> 87.7%), so code gains ~4% end to end and prose ~10-16% (interleaved A/B: 133.0 -> 138.0 code, 100.2 -> 116.7 prose; the 6-bit model's greedy prose answer is a different text, which accounts for part of the prose gain). Resident memory drops from 41 to 31 GB. 4-bit adds another ~6-10% speed but costs 1.4-2.2% perplexity.

### The speed sweet spot: 4-bit expert gate/up (oQ6e4d6)

The routed experts are ~55% of the bytes a 4-token verify pass reads (each extra draft token pulls in new experts), so they are the best place to spend bits. Sweeping per-group precision on top of oQ6w (all imatrix-weighted, quality vs the 8-bit model; speed from a 12-prompt mix interleaved with the live oQ6w server):

| variant | ppl code | ppl prose | KL code / prose | code / prose / multilingual vs oQ6w |
|---|---|---|---|---|
| oQ6w (experts 6-bit) | 1.9826 | 4.9518 | 0.012 / 0.025 | - |
| experts 5-bit | 1.9911 | 4.9815 | 0.015 / 0.030 | +7% / -8% / +2% (MLX 5-bit kernels are slow) |
| experts 4-bit | 1.9891 | 5.0239 | 0.025 / 0.047 | +10% / +2% / +6% |
| experts 4-bit, group 64 | 1.9850 | 5.0065 | 0.021 / 0.045 | +7% / 0% / +7% |
| **experts gate/up 4-bit, down 6-bit (oQ6e4d6)** | **1.9808** | **4.9981** | **0.020 / 0.039** | **+6% / +3-6% / +8%** |
| + lm_head 4-bit | 1.9819 | 5.0229 | 0.022 / 0.046 | (not worth it) |
| + linear attention 4-bit | 1.9782 | 5.0152 | 0.028 / 0.053 | (not worth it) |
| + attention q/o 4-bit | 1.9928 | 5.0383 | 0.028 / 0.051 | (not worth it) |
| + hyper-connections 6-bit | 1.9845 | 4.9766 | 0.020 / 0.041 | free, ~2% |

oQ6e4d6 keeps prose perplexity within 0.8% of the 8-bit model (about llama.cpp Q5_K_M territory) and is 6-8% faster than oQ6w on every kind of text. Build it with `EXPERT_BITS=4 EXPERT_DOWN_BITS=6 tools/requant_oq.py SRC DST 6 imatrix.pkl`. The adaptive MTP controller never picked a depth above 3 on this model, so `mtp_adaptive_max_depth` has nothing to give; MLX command-buffer sizes and the prefill chunk size (2048/4096/8192) made no measurable difference either.

### Kernel tuning for the M3 Max, and where the verify pass spends its time

oMLX's verify kernels give every row of a speculative window the exact arithmetic of a one-token decode, so a tuned server produces byte-identical text and its model time per token is a clean metric. Sweeping their launch constants on this 40-core M3 Max (model time per generated token, 12-prompt mix):

| setting | ms/token |
|---|---|
| stock (`_SHARED_ROWS_MIN_TILES = 2048`) | 6.98 |
| **share one weight pass across rows from 256 tiles (2,048 output columns)** | **6.73 (-3.6%)** |
| share always | 6.85 |
| + MoE down rows 2 / 8, gate+up rows 4, gate+up simdgroups 4 | 6.78-6.83 (no gain) |
| + PLE table resident instead of SSD-mapped | 6.60 (-2%, +23 GB RAM, not kept) |

`patches/omlx-m3max-row-sharing.patch` holds the one-line change; the stock value was tuned on a much wider GPU.

To see the verify pass per kernel, `patches/mlx-0.32.5-profile-labels.patch` adds `MLX_PROFILE_LABELS=1` to MLX: each command buffer is labelled with the ops it carries (custom kernels by name, plus output shapes). Run with `MLX_MAX_OPS_PER_BUFFER=0` and a Metal System Trace (`xcrun xctrace record --template 'Metal System Trace' --attach PID`), every GPU interval is one op. For a 4-token verify window: the 40 MoE layers take ~5.6 ms (gate+up ~80 us + down ~59 us per layer), the 248K-row vocabulary head 1.2 ms (~330 GB/s), the hyper-connection kernels ~1.6 ms. Real routing puts ~20 distinct experts in a 4-token window (61% of 32), and the window kernel already gets that reuse through the cache (140 us/layer, against 131 us when all rows share their experts and 187 us when none do), so an expert-deduplicating kernel would save only a few us per layer. The pass reads ~3.5 GB, a ~10.6 ms floor at the ~330 GB/s this chip sustains; it runs in ~14.5 ms.

### Four builds, one server

All three builds are served side by side (oMLX `model_alias`). The default is the 6-bit oQ6w (`qwen4`: 8-bit perplexity at nearly the speed of the 4/6/8 mix), with `qwen4-fast` = oQ6e4d6 and `qwen4-q8` = oQ8e. Same 12-prompt mix, back to back, all lossless speed-ups on:

| alias | code | prose | multilingual | quality vs 8-bit |
|---|---|---|---|---|
| `qwen4-fast` (4-bit expert gate/up, 6/8-bit rest) | 132.7 | 99.2 | 93.3 | ppl code -0.3%, prose +0.8% |
| **`qwen4` (oQ6w, default)** | 128.8 | 98.4 | 93.6 | ppl equal (code -0.2%, prose -0.1%) |
| `qwen4-q8` (oQ8e) | 115.1 | 83.3 | 80.5 | reference |

The 4-bit build (`VARIANTS=q4`, alias `qwen4-q4` next to a bigger default) is for 32-47 GB Macs. Measured back to back against `qwen4` on the M3 Max: code 149.5 vs 140.0 tok/s, prose 109.1 vs 108.0, multilingual 113.7 vs 101.8, at 20.1 GB instead of 30.8 GB. Rebuilt with the installer's tool (210 s, 13.6 GB peak) and served alone on the M3 Max, the 4-bit build with the default DFlash2 drafter runs 163-165 tok/s on the 600-token code answer (MTP head: 129-136), and on the 12-prompt mix 158-159 / 107-108 / 101-107 tok/s for code / prose / multilingual (MTP head: 133-135 / 104-105 / 110-112). On this build DFlash2 gains ~20% on code, ties on prose and is ~6% slower on Arabic/Kurdish/French; HumanEval stays 145/164 with either drafter.

HumanEval (all 164 problems, greedy, thinking off, oMLX's own prompt, extraction and grading in `omlx/eval/humaneval.py`) agrees with the perplexity numbers:

| alias | HumanEval pass@1 |
|---|---|
| `qwen4` (6-bit oQ6w) | 153/164 = 93.3% |
| `qwen4-q8` (8-bit oQ8e) | 151/164 = 92.1% |
| `qwen4-fast` (4/6/8) | 150/164 = 91.5% |
| `qwen4-q4` (4-bit oQ4w) | 145/164 = 88.4% |

Ten problems fail on all of 6-bit, 8-bit and 4/6/8; those three disagree on only six, in both directions, so their spread is noise rather than a quality ranking. The 4-bit build is a real step down: it differs from the 6-bit default on 14 problems, mostly losses.

The 8-bit model has no lossless speed-up left on this chip: re-sweeping the verify-kernel constants for it moved model time by at most 1.5% (9.02-9.24 ms/token), and its MoE kernels already stream at ~313-330 GB/s (gate+up 150 us, down 71 us per layer for a 4-token window). For 8-bit quality at higher speed, the 6-bit default gives the same perplexity at ~12-18% more tokens per second.

### DFlash2 block drafter (the default since 2026-12-18)

oMLX can replace the model's own MTP head with a DFlash2 block drafter ([incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2), Apache-2.0, 0.79 GB, a 5-layer model reading target layers 19-35, quantized to 4-bit at load; settings `dflash_enabled`, `dflash_draft_model`, `mtp_enabled: false`). It drafts a 4-token block in one pass and verifies with the same adaptive depth controller. Same 6-bit model, alternating runs, evening of 2026-12-18:

| workload | MTP head | DFlash2 |
|---|---|---|
| 12-prompt mix, code | 137.8 / 141.2 tok/s | **157.3 / 156.7** |
| prose | 107.0 / 108.5 | **114.9 / 115.8** |
| Arabic/Kurdish/French | 100.7 / 102.9 | **104.8 / 106.4** |
| same mix sampled (T 0.7, top-p 0.95): code / prose / multilingual | 136-137 / 100-108 / 97-100 | **140-149 / 109-110 / 100-102** |
| whole-file edits | 220.1 / 225.0 | **233.4 / 227.0** |
| long-context decode at 0.9K / 8K / 28K | 133-144 / 121 / 118-119 | 130-136 / 110-129 / 122-124 |
| parallel streams, total: 2 / 4 | 153-164 / 178-187 | **175 / 186-194** |
| HumanEval (greedy) | 93.3% | 93.3% |
| 5 Claude Code tasks (`qwen4-fast`, end to end) | 118 / 143 s | 103 / 114 / 125 / 155 s |

Both are lossless: whole-file edits come out byte-identical, and HumanEval passes the same 153 of 164. Long context and agent tasks are a tie (agent time depends far more on how many turns the model takes than on decode speed). The first batched requests after a server start are slower (2 streams: 130 tok/s total) while the depth controller measures costs; it settles within a few requests.

An earlier measurement on a busier Mac had DFlash2 behind on long context (1K: 129 vs 140 tok/s) and on agent turns; alternating runs did not reproduce that. `DRAFTER=mtp ./install.sh` keeps the MTP head.

### Abliteration does not cost MTP acceptance

Huihui's abliterated checkpoint also changes the MTP head (dequantized weights differ from stock by 0.9-1.75%, against ~0.1% quantization noise on untouched layers), and keeps it consistent with the edited backbone: on the 12-prompt mix the stock and abliterated oQ8e models accept the same share of drafts (tokens per cycle 2.34 vs 2.32; first draft position 73.6% vs 74.7%) at the same speed. Re-training the MTP head on the abliterated backbone would not buy anything.

### Parallel requests

Several agents or subagents at once share the GPU. Distinct code prompts, 400 tokens each, `qwen4` (6-bit):

| concurrent streams | total | per stream |
|---|---|---|
| 1 | 135 tok/s | 135 tok/s |
| 2 | 158 tok/s | 79 tok/s |
| 4 | 184 tok/s | 48 tok/s |
| 8 | 213 tok/s | 28 tok/s |

oMLX keeps MTP on for two streams and parks it from four up (its controller measured plain batched decoding faster there: verifying drafts for several sequences multiplies the expert rows each step reads). A single agent gets the full speed; parallel subagents trade per-stream speed for ~1.2-1.6x total throughput. Forcing MTP to stay on measured slower (8 streams: 191-203 vs 230-238 tok/s total with the controller parking it), so the controller's choice stands.

At agent context sizes this reverses, so the installer sets oMLX to run one request at a time (`max_concurrent_requests: 1`). In a real Claude Code session on `qwen4`, with the main conversation at 50K-110K tokens and Qwen4 starting several subagents at once, oMLX's own decode rate for replies of 300+ tokens was:

| requests at once | replies | decode per reply (median) |
|---|---|---|
| up to 8 (oMLX default) | 113 | 25 tok/s (middle half 17-34) |
| 1 | 11 | 83 tok/s (middle half 78-90), at 95K-229K tokens of context |

Total output per busy second stayed about the same (62 tok/s batched; 50 queued, or 66 without one request that re-read a 216K-token prompt from scratch), so the gain is that each reply arrives about 3x sooner instead of all of them crawling together. Queued requests wait (SSE keepalives hold the connection open) and then run at full speed. If your workload is many short independent prompts, the table above still applies; switch back with `curl -X POST -H 'Authorization: Bearer local-qwen' -H 'Content-Type: application/json' -d '{"max_concurrent_requests": 8}' http://127.0.0.1:11435/admin/api/global-settings`.

### Where an agent turn's time goes

A `claude-qwen -p` bug-fix task (5 model turns, 22 s end to end) spent ~8 s prefilling and ~8 s generating: each turn adds a tool result and the previous reply (0.8-3.3K tokens) to a ~20K-token cached context, prefilled at ~850-950 tok/s, against ~2,000 tok/s for one long cold prompt (more tokens per expert per launch). A Metal System Trace of a 1,060-token turn on a 15.5K-token context: the GPU is busy 92% of the prefill (so host overhead is small), with the routed-expert GEMMs at ~8 TFLOPS (4.3 + 2.3 ms per layer, ~30%), the dense projections ~11 TFLOPS, and the 10 sparse-attention (QSA) layers ~12 ms each (~14%: top-512 keys per query gathered from the whole context). Two costs remain above the hardware: the QSA prefill kernel, and re-prefilling the model's previous reply every turn (oMLX stores a hybrid model's state at the end of the prompt, not after the generated tokens, because speculative decoding leaves the live recurrent state off the emitted count).

The second is bigger than it looks: logging token ids on the server showed that Claude Code sends every reply back verbatim (prompt plus all generated tokens, thinking included, matched the next prompt in 21 of 22 turns), and the previous reply is 38-69% of each later turn's new tokens. A background prefill of prompt + reply after each tool-call turn does make the next turn resume after the reply, but Claude Code's tools return so fast that the next request arrives ~0.1 s after that pass ends: it sits on the critical path, its fixed cost (~0.4 s: restore, one decode step, snapshot store) cancels the saving, and client-side time to first token did not improve (0.79-1.08 s vs 0.68-1.20 s per later turn, 3 tasks x 2 runs through a timing proxy). The fix that pays is storing the state the decode loop already holds: at the end of every Claude Code turn the live cache offset of every layer equals prompt + reply exactly, and oMLX already snapshots that state, but only when the count lands on a 4,096-token block and only up to the generation prompt (because a new user turn strips reasoning). `patches/omlx-reply-tail.patch` (`OMLX_REPLY_TAIL=1`) keeps the snapshot as a tail when the reply ends in a tool call, where the template keeps the reply verbatim. No extra GPU work; the next turn prefills only the tool result. Time to first token per later turn, client side, 3 agent tasks x 2 runs each, all tests passing:

| | t2 spec | t4 log script | t1 cart |
|---|---|---|---|
| stock | 0.83 / 1.33 s | 0.98 / 0.95 s | 1.08 / 1.18 s |
| reply tail | 0.74 / 0.76 s | 0.78 / 0.78 s | 0.79 / 0.80 s |

About 27% less wait per tool round trip (1.06 s to 0.78 s on average); every run with the patch beat every run without it. Greedy outputs are unchanged: an 8-turn tool-calling replay and a 6-turn thinking-mode replay (twice each) produced token-identical replies with and without the patch. Upstream, [oMLX #5944](https://github.com/jundot/omlx/pull/5944) (open) snapshots the decode end in general but skips templates whose generation prompt does not persist after a user turn, which includes Qwen4's; the tool-call case here is the one agents hit, since a tool result, not a user turn, follows the reply. The same tails work for Codex (Responses API) and Goose-style OpenAI tool calls: each turn stores prompt + reply and the next prefills only the tool output.

Each turn also restores ~0.5 GB of cache blocks from oMLX's SSD cache. An 8 GB in-memory hot tier (`--hot-cache-max-size 8GB`, set by `install.sh` on 64 GB+ Macs) cut a 7-turn tool-calling replay from 5.47/5.50 s to 5.26/5.15 s of time to first token over turns 2-7 (~40 ms per turn). (One run of same-folder sessions with it on resumed nothing past the system prefix; instrumenting the shared-tail store showed the cause was the MCP start-up race, each session branching at a different token, not the hot tier: with it on again, sessions resumed at 17,679 and 19,931.) With reply tails, a later Claude Code turn is ~0.1 s of request handling (template, tokenizing ~25K tokens, cache lookup), ~0.05 s loading the restored cache, then prefill of the new tool output at ~1,100 tok/s: a 69-token tool result answers in 0.37 s, a 3,400-token file read in ~3 s. Skipping the per-layer sync in oMLX's capacity reserve changed nothing (59 vs 58 ms), so what is left is prefill compute.

### Agent edits: copying is already fast

When an agent rewrites a file with a few changes, most of the output repeats the prompt. oMLX drafts those tokens by copying from the context and verifies up to 16 at once (`omlx/patches/mlx_lm_mtp/context_copy.py`), so a whole-file edit decodes at ~210 tok/s, against ~135 tok/s for fresh code (3 edits of 150-200-line Python files, 1,760-2,190 output tokens each, `qwen4`, greedy):

| | tokens per verify | ms per verify | tok/s |
|---|---|---|---|
| copy windows up to 16 rows (default) | 13.3 | 59 | ~210 |
| copy windows capped at 8 rows | 7.6 | 33 | ~212 |

A 16-row verify costs about as much per token as an 8-row one, so wider windows would not help. In a Metal System Trace of the 16-row pass, per layer: routed+shared experts gate/up 435 us, down 196 us, the DeltaNet input projection (2048 to 12352) 334 us, hyper-connections 86 us. The time scales with rows even when every row uses the same 8 experts (595 vs 609 us per layer for the MoE pair at 16 rows), so these row-exact kernels are limited by per-row arithmetic, not by weight reads. Tried and measured, all byte-identical output: sharing weight passes across more rows in the dense projections (slower: register pressure), MoE down rows 2 or 8 (no change), and an expert-grouped gate/up kernel that unpacks each expert's weights once for all rows routed to it (gate/up 408 to 365 us per layer at 16 rows, no gain at 4 rows: about 3% on copy-heavy output).

### Upstream oMLX moves fast

The installer pins oMLX v0.8.7 (`70b48f6`, Dec 19). Mistral 5 Nano support arrived in v0.8.6, and v0.8.7 fixes how its `reasoning_effort` is mapped and how its prefill state is stored. All eight patches apply to it unchanged, and re-running `install.sh` on an older install takes them back out before moving to the new pin. On Qwen4 it matches `77373c9` within run-to-run noise. Two rounds alternating between the two servers (`bench/bench_api.py`, 3 runs each), gave code at 134-151 tok/s on `77373c9` and 140-151 tok/s on v0.8.7, and prose at 106-116 tok/s and 113-116 tok/s.

The earlier move, from `cfb5c53` (Dec 13) to `77373c9` (Dec 17), also took the patches unchanged and made long-context decode faster on the same 6-bit model (upstream's new Qwen4 QSA verify path), plus a Qwen tool-calling fix for agents:

| prompt length | `cfb5c53` | `77373c9` |
|---|---|---|
| ~1K tokens | 109.6 tok/s | 118.4 tok/s |
| ~10.6K tokens | 97.3 tok/s | 102.0 tok/s |
| ~36K tokens | 87.5 tok/s | 93.1 tok/s |

### Prefill is compute-bound

A 20K-token cold prompt reads at ~1,300-1,400 tok/s. Per-op profiling of a 4,096-token prefill chunk shows the routed-expert `gather_qmm` (gate+up 11.3 ms, down 6.9 ms per layer-chunk) running at ~10-12 TFLOPS, close to what this GPU sustains, so the knobs that look tempting do not move it: prefill chunk 2,048 / 4,096 / 8,192 tokens and a resident (not SSD-mapped) PLE table all landed within 2%. oMLX's ANE (Neural Engine) hybrid prefill is blocked by the macOS 27.2 beta shared-event limit (see above), but it would add little here: it splits *dense* Qwen MLPs (each layer's `mlp` with `gate_proj`/`up_proj`/`down_proj`) and the DeltaNet z projection between the ANEs and the GPU, and Qwen4-35B-A3B's MLPs are MoE blocks, so only the z projection qualifies.

### Claude Code: fast session starts

Within a session every turn reuses the prompt cache, but each new session started with 8-15 s of prefill. Rendering the requests oMLX actually receives showed why: of the ~15-20K-token opening prompt, Claude Code puts per-session text early (the per-project memory path in the system prompt, then a second system message after the user turn that starts with the working directory and lists MCP connection state that changes with server start-up timing), so everything after it was unique to one session. `patches/omlx-anthropic-cache-friendly.patch` (`OMLX_ANTHROPIC_CACHE_FRIENDLY=1`) moves those sections (`# Memory`, the working-directory part of `# Environment`, `gitStatus:`, MCP connection-state paragraphs, `# MCP Server Instructions`) to the start of the first user message as a `<system-reminder>`, sorts the deferred-tool name list, and places the opening system messages before the user turn. The system prefix is then identical across sessions and oMLX restores it exactly: a new session in a new folder re-prefills ~950 tokens instead of 6.7-11K, and its first reply comes in 1.9 s. A real bug-fix task went from 28-31 s to 19 s end to end.

Claude Code 2.1.337 sends its first request before all MCP servers have connected, so the MCP instructions and the deferred-tool list (~1.7K tokens with ~30 servers configured) can differ between sessions: of five sessions started in one folder, one still had a slow database server connecting, so its tools were missing from the list. The patch sorts the deferred-tool names, ends the working-directory cut at the last bullet so the tool list that follows it is sorted too, and orders the moved text with the MCP text first and the per-directory sections (`# Memory`, working directory, `gitStatus:`) last. Two sessions in different folders then render identically up to token 19,094 of 19,903 (with the per-directory text first: 16,568). oMLX resumes a hybrid model only at a 4096-token boundary or a stored tail, and stores a tail where a new prompt leaves a recent one. Measured with `claude-qwen -p` on this Mac (~30 MCP servers):

| session start | reused from cache | re-prefilled | time to first token |
|---|---|---|---|
| any new session, before the reorder | 16,551 | ~3,400 | 2.5-2.8 s |
| same folder, 5 sessions | 19,941-19,947 (4 of 5); 17,358 (1, a server still connecting) | 4; 2,567 | 0.2 s; 2.2 s |
| new folder, MCP text matching a stored session | 19,101 | 816 | 1.1 s |
| new folder, the 5 agent tasks | 16,551-19,101 | 2,424 on average (per-directory text first: 3,319) | 2.3 s on average (was 2.7 s) |

With no MCP servers, or servers that connect before the first request (`claude-qwen --strict-mcp-config` turns them off), the MCP text is the same in every session, and a session in a new folder re-prefills only its ~800 per-directory tokens.

### Claude Code's side requests: no thinking unless asked

Interactive Claude Code sends a session-title request next to the first message of every session: no tools, a JSON schema for the title, `output_config.effort: high`, and no `thinking` field. In the Anthropic API a request without `thinking` gets no extended thinking, but oMLX kept Qwen4's template default, so the title request reasoned for 84-196 tokens (1.6-3.1 s) while sharing the GPU with the first real turn. `patches/omlx-anthropic-thinking-opt-in.patch` (`OMLX_ANTHROPIC_THINKING_OPT_IN=1`) turns thinking off for Anthropic requests without a `thinking` field and drops their effort setting (Qwen4's template rejects `enable_thinking=false` together with `reasoning_effort=high`, and oMLX then fell back to thinking). The title request now takes 0.46-0.51 s (5-6 tokens) and still returns valid JSON. Claude Code's main requests always send `thinking: {type: adaptive}` and keep thinking; the 5 agent tasks pass as before.

### Pruned draft vocabulary (lossless, +7.6% on code)

oMLX drafts with a 3-bit copy of the 248K-row output head and re-scores its top 64 candidates exactly. `patches/omlx-mtp-draft-vocab.patch` lets that coarse head cover only a list of likely tokens (`OMLX_MTP_DRAFT_VOCAB=data/qwen4-draft-vocab.txt OMLX_MTP_DRAFT_VOCAB_N=60000`, 4 bits): 61 MB read per draft step instead of 207 MB. The target model still verifies every draft against the full vocabulary, so outputs are unchanged (checked byte for byte with greedy decoding).

The list matters. A list ranked on code alone made Arabic 9% and Kurdish 14% slower than no pruning: their tokens could never be drafted, acceptance fell to 4-14% and MTP parked itself. `data/qwen4-draft-vocab.txt` (64K ids) is built by `tools/build_draft_vocab.py` from public sources: oMLX's calibration set, the llama.cpp/oMLX/MLX source trees, and 160 samples the model itself wrote (`tools/gen_code_samples.py`: 20 programming languages; `tools/gen_text_samples.py`: Arabic, Iraqi Arabic, Kurdish Sorani/Badini/Kurmanji, Persian, Turkish, English). Interleaved A/B against no pruning: code 131.7 -> 141.7 tok/s, prose, Arabic, Kurdish and Turkish unchanged within noise (prose drafts mostly one token per cycle, so it saves less).

Also turn on `qwen4_ple_ssd_offload` for the model: the 23 GB per-layer n-gram table is then read through mmap instead of being held in memory, which cut resident memory from 65 to 41 GB (8-bit) at a measured cost of 0-1.5% decode speed.

## Path B: llama.cpp

If you need llama.cpp or GGUF, the patches below take Qwen4 from 81 to 105-111 tok/s on code and from 54 to 70-73 tok/s on prose, all lossless. Copying or editing existing code (n-gram drafts hit) runs at ~320 tok/s.

### What changed in llama.cpp, and why it helps

Profiling showed two things: decoding on Metal is limited by the ~1400 dependent GPU steps per token (removing every barrier would give 86 tok/s instead of 57 for plain decoding), and in speculative decoding a quarter of the time went into the MTP draft passes, most of it not model compute.

1. **Pruned MTP draft head (lossless).** The MTP head scored all 248,320 tokens for every draft token (1.47 ms). A 32,768-token draft vocabulary ranked on a code corpus covers 99.88% of tokens; the draft head now costs 0.21 ms. The target model still verifies every token with the full vocabulary, so outputs do not change. `tools/add_draft_head.py` adds the pruned head to a GGUF.
2. **Faster draft sampling.** Metal TOP_K ran one threadgroup per row: a top-10 over 248K logits took 325 us per draft token. Splitting long rows across threadgroups takes it to ~25-40 us (9-11x).
3. **Fused hyper-connection mix.** Qwen4's hyper-connections run a chain of 6 small dependent ops twice per layer. Two new ops (`DSV4_HC_MIX` for 1 token, `DSV4_HC_GATE` for 2-8 tokens) cut it to 2-3 GPU steps. Plus exact rewrites: the 1/4 scale moves into the norm weight (power of two), the shared expert is added inside the residual combine, and graph build order lets independent matmuls run together.
4. **Tiled SSM convolution.** The DeltaNet conv kernel used 8192 threadgroups of 1 thread for one token, and transposed writes with a 32 KB stride in prefill. A tiled kernel: 9.2 -> 3.4 us per layer for decode.
5. **Q8_0 matvec tuning** for the 5-token verify batch (+13.7%).
6. **Prompt-cache fix for Claude Code.** Claude Code puts a per-session hash in the first system block, which defeats llama-server's prefix cache for DeltaNet models. `CLAUDE_CODE_ATTRIBUTION_HEADER=0` halves the first-prompt latency of a new session (22 s -> 11 s).

Tried and rejected in llama.cpp (measured): DFlash2 drafter (in llama.cpp; in oMLX it is the default), Q6_K/Q5_K requants, q8 KV cache, indexer top-k reduction, deeper drafts (n=5/6), a grouped MoE kernel, level scheduling of the graph, resource-scoped and serial-encoder barriers, a separate 0.8B draft model.

### Reproduce (llama.cpp)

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

### Switches (llama.cpp)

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

The generic llama.cpp parts are offered upstream one PR at a time: Metal TOP_K split for long rows ([ggml-org/llama.cpp#34938](https://github.com/ggml-org/llama.cpp/pull/34938)), then the tiled SSM_CONV kernel (+4-5% decode on Qwen3.5-style hybrid models).
