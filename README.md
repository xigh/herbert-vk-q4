# Herbert Vulkan Q4

Vulkan inference server with SPIR-V kernels generated at runtime. The G31 release candidate uses the original Gemma 4 26B-A4B IT QAT checkpoint and packs its text projections into G32 Q4 weights with FP16 scales at load time. The CPU counterpart is [Herbert JIT Q4](https://github.com/xigh/herbert-jit-q4).

## Qwen4 35B-A3B on Radeon 780M

[Build, reproduce the measurements and inspect the SPIR-V kernels](bench/780m/README.md). The Q4 + paired KV8 profile reached 47.08 decode tokens/s with multi-token prediction on three short Python tasks, up from 36.83 with ordinary decoding. The timing includes only decode steps. See the report for full request times, context limits and [license notices](NOTICE.md).

## Build

```sh
cargo build --locked --release --features serve --bin herbert-vk-llama-serve
```

A Vulkan runtime and a working driver are required on the machine that runs the server. The checkout includes the shared HTTP and chat crates.

## Gemma 4 26B-A4B IT QAT on Intel G31

Use the half-precision Safetensors checkpoint `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`. Point the server at the checkpoint directory containing its configuration, tokenizer, and shards.

```sh
export HERBERT_Q4R_SLMBAR=1 HERBERT_Q4R_ASW=1 HERBERT_Q4R_XASW=1
export HERBERT_Q4R_XASWP=1 HERBERT_Q4R_XASWN=1 HERBERT_Q4R_XASWG=2

target/release/herbert-vk-llama-serve \
  /path/to/gemma-4-26B-A4B-it-qat-q4_0-unquantized \
  --device intel --ctx 8192 --host 127.0.0.1 --port 8000 \
  --tune gemma.decode=pair --tune weights.q4cvt=1 --tune weights.drop=0 \
  --tune sdpa.direct=1 --tune sdpa.vt=1 --tune sdpa.qt=1 --tune sdpa.hg=64 \
  --tune sdpa.drhd=512 --tune sdpa.g=1 --tune sdpa.dr=8 --tune sdpa.dro=4 \
  --tune prefill.last=2 --tune gemm.coopq4mf=1 --tune gemm.coopq4d=1 \
  --tune gemm.coopq4r=4442 --tune gemm.coopq4rf=1 --tune gemm.coopq4rt=1
```

This command reproduces the measured G31 profile. It retains FP16 copies of some projections for prefill (`weights.drop=0`): the server holds 22.71 GiB on the device after loading, against about 14 GiB for llama.cpp with a Q4_0 GGUF of the same model. The path without these copies degraded quality and is not qualified.

Measured on the Arc BMG G31 against llama.cpp b13171, all layers on the GPU:

| Build | Decode, tokens/s | KL divergence (mean / median) | Top-1 vs BF16 |
| --- | ---: | ---: | ---: |
| Herbert Vulkan, this profile | 106.17 | 0.0593 / 0.0090 | 89.91% |
| Unsloth QAT GGUF (Q4_0), llama.cpp Vulkan | 60.40 | 0.0541 / 0.0107 | 89.26% |
| Unsloth QAT GGUF (Q4_0), llama.cpp SYCL | 46.46 | | |
| Google Q4_0 GGUF, llama.cpp SYCL | 45.29 | 0.3153 / 0.1909 | 71.77% |
| Google Q4_0 GGUF, llama.cpp Vulkan | 32.92 | 0.3171 / 0.1925 | 71.72% |
| Q4_K_M made from the same checkpoint, llama.cpp Vulkan | 26.15 | 0.2761 / 0.1621 | 73.62% |

Decode is the median of three 256-token code requests after warmup. Quality uses 48 raw WikiText windows of 256 tokens (6,096 scored positions, identical token IDs) against llama.cpp BF16 with mixed CPU/GPU placement. The mean KL difference between Herbert and the Unsloth GGUF is +0.0051 ± 0.0135 (standard error over windows): they cannot be told apart on this sample. Herbert is lower on 37 of 48 windows, and one window (the 11th) accounts for its higher mean; its cause is still open. Prompt processing is slower than llama.cpp SYCL: 1,925 against 2,084 tokens/s on a 4,156-token prompt.

## HTTP endpoints

The Gemma 4 26B-A4B checkpoint is used with `/v1/chat/completions`. The same server binary exposes `/v1/embeddings` when launched with an embedding checkpoint and `/v1/rerank` when launched with a reranker checkpoint. Embedding and reranker QAT checkpoints and Intel G31 performance are pending qualification.

## G31 candidate for long prompts

The optimized profile retains the checkpoint and tuning above. Enable the following switches before starting the server:

```sh
export HERBERT_G31_MOE_COMPACT=1 HERBERT_G31_MOE_GATHER_PARALLEL=1 HERBERT_G31_MOE_DIRECT_MAP=1
export HERBERT_G31_SDPA_DIRECT_P=1 HERBERT_G31_SDPA_TILED_P=1
```

Append `--tune prefill.block=2048 --tune sdpa.dr=16 --tune sdpa.qreg=1` to the launch command and use `--ctx 17408` for the tested context. On the G31, the candidate took 1.882, 4.076, and 9.629 seconds respectively to prefill 4,096, 8,192, and 16,384 tokens. The test used matching WikiText token IDs and an empty prefix cache, with the median of three measured requests after warmup. The control used the same prototype binary, the same prompt and context, an upper block size of 2,048, and eight P·V slices. The control took 1.928, 4.310, and 11.215 seconds.

The FP16 logits at the last prompt position matched byte for byte at 8k and 16k with a fixed block size of 2,048. A separate replay of 8,190 WikiText positions reproduced both the recorded distributions and exact negative log-likelihoods. The 106.17 tokens/s decode result above comes from the earlier Vulkan build.

## Article

These measurements are discussed (in French) in [On descend d'un cran : #009 ce que quatre bits ne disent pas](https://philippe-anel.fr/fr/blog/2026/12/15/on-descend-9-quatre-bits/).

## Experimental MXFP4 command-line tools

The standalone binaries read local checkpoints. The HTTP server keeps its existing model selection.
Build the two tools with `cargo build --release --locked --bin herbert-gpt-oss-vulkan --bin herbert-nemochonk`.

For GPT-OSS-20B, pass a Vulkan device name fragment, comma-separated token IDs, context capacity and generation length. Use `@prompt.txt` in place of the IDs for a raw text file. An optional final argument names a file for FP32 logits.

```sh
target/release/herbert-gpt-oss-vulkan "$GPT_OSS_DIR" nvidia 1,2,3 256 16
```

For Mistral NemoChonk Nano 95B-A7B, point the tool at the native MXFP4 shards and Tekken tokenizer. Expert weights are streamed on demand. The host needs enough memory and storage for the checkpoint. Use `--slots` to adjust the GPU expert cache. Image input and multi-token prediction can be exercised separately.

```sh
target/release/herbert-nemochonk "$NANO_DIR" --prompt "What is 12 times 7?" --max-tokens 32
target/release/herbert-nemochonk "$NANO_DIR" --prompt "Describe this picture." --image image.png --max-tokens 64
target/release/herbert-nemochonk "$NANO_DIR" --prompt "Count to ten." --mtp --max-tokens 32
```
