# Herbert Vulkan Q4

Vulkan inference server with SPIR-V kernels generated at runtime. The G31 release candidate uses the original Gemma 4 26B-A4B IT QAT checkpoint and packs its text projections into G32 Q4 weights with FP16 scales at load time. The CPU counterpart is [Herbert JIT Q4](https://github.com/xigh/herbert-jit-q4).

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

## Olala mini 7A1B on Vulkan

The `herbert-vk-olala` command takes a BF16 checkpoint and a JSON array of prompt IDs. It packs weights at load time. The flags below apply to this command only. They leave the Gemma server unchanged.

```sh
cargo build --locked --release --bin herbert-vk-olala
bin=target/release/herbert-vk-olala
"$bin" "$MODEL" --device amd --ids prompt.json --block 512 --gen 128 --q8 --q8-group 16
families=in_proj,in_proj_dyn,c_q,W_B_k,W_B_v,gate_proj,mixer_proj,down_proj,up_proj,experts,output_experts,fc_1,fc_2
"$bin" "$MODEL" --device amd --ids prompt.json --block 512 --gen 128 \
  --q4 --q4-all --q8-for "$families" --q8-group 16
```

The first example uses signed Q8 for all 14 candidate weight families. The second keeps only the output head (`lm_head`) in Q4 among these families. Each group of 16, 32 or 64 weights shares one FP32 scale equal to the maximum absolute value divided by 127. The default group size is 64. Embeddings, routing, recurrent states and the KV cache retain their original formats.

* Omit quantization flags for the BF16 reference. The existing `--q4` preset protects four families in BF16. Explicit `--q8-for` selections take priority over that preset. A family cannot also appear in `--q4-keep`.
* Select `in_proj,in_proj_dyn` together. The same applies to `c_q,W_B_k,W_B_v,gate_proj`. Each set shares one packed matrix.
* Use `--q4-source FILE` to read a full `--q4 --q4-all --q4-cache FILE` cache without rewriting it. A mismatched checkpoint fails validation.
* Q8 uses SIMT by default. Set `HERBERT_VK_OLALA_Q8_CM=1` for experimental scaled FP16 cooperative prefill with FP32 accumulation, group 32 or 64 and a supported 16×16×16 tile. Rounding can affect routing and logits. Check against the reference on the target device.
* For paired comparisons pass the same `--force continuation.json` and distinct `--logits FILE` paths to both commands. Each file contains one FP32 vector over the full vocabulary per position.

Run the GPU checks with `HERBERT_VK_DEVICE=780M cargo test --locked --release --lib olala_tests -- --nocapture --test-threads=1`. Set the device substring to match your GPU. Check the output for skipped tests.

## Strix Halo

[Protocole HP Z2 Mini G1a](bench/strix-halo/README.md) pour Qwen4, Muse Glimmer et Mistral Nano, avec reprise des microbenchmarks du Radeon 780M.
