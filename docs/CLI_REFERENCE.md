# MLX-LM CLI Reference

**Complete guide to all command-line interface entrypoints**

Last Updated: 2025-11-15

---

## Table of Contents

1. [Overview](#overview)
2. [Installation](#installation)
3. [Generation & Inference](#generation--inference)
4. [Training & Fine-Tuning](#training--fine-tuning)
5. [Model Management](#model-management)
6. [Quantization](#quantization)
7. [Evaluation & Benchmarking](#evaluation--benchmarking)
8. [Server & API](#server--api)
9. [Utilities](#utilities)
10. [Quick Reference](#quick-reference)

---

## Overview

MLX-LM provides a unified CLI interface through the `mlx_lm` command with multiple subcommands. All commands follow the pattern:

```bash
mlx_lm <subcommand> [options]
# or
python -m mlx_lm <subcommand> [options]
```

### Available Subcommands

```mermaid
graph TD
    A[mlx_lm] --> B[Generation]
    A --> C[Training]
    A --> D[Management]
    A --> E[Quantization]
    A --> F[Evaluation]
    A --> G[Server]
    A --> H[Utilities]

    B --> B1[generate<br/>Single-shot generation]
    B --> B2[chat<br/>Interactive chat]

    C --> C1[lora<br/>LoRA/DoRA/QLoRA]
    C --> C2[fuse<br/>Merge adapters]

    D --> D1[convert<br/>HF to MLX]
    D --> D2[manage<br/>Cache management]
    D --> D3[upload<br/>Upload to HF Hub]

    E --> E1[quant.gptq<br/>GPTQ quantization]
    E --> E2[quant.awq<br/>AWQ quantization]
    E --> E3[quant.dwq<br/>DWQ quantization]
    E --> E4[quant.dynamic_quant<br/>Dynamic quantization]

    F --> F1[evaluate<br/>lm-eval-harness]
    F --> F2[perplexity<br/>PPL evaluation]
    F --> F3[benchmark<br/>Speed benchmarks]

    G --> G1[server<br/>OpenAI-compatible API]

    H --> H1[cache_prompt<br/>Save prompt cache]

    style A fill:#e1f5ff
    style B fill:#ffe1e1
    style C fill:#e1ffe1
    style D fill:#ffe1f5
    style E fill:#fff5e1
    style F fill:#f5e1ff
    style G fill:#e1fff5
    style H fill:#fffae1
```

---

## Installation

```bash
# Basic installation
pip install mlx-lm

# With training dependencies
pip install "mlx-lm[train]"

# With evaluation dependencies
pip install "mlx-lm[eval]"

# Check version
mlx_lm --version
```

---

## Generation & Inference

### `generate` - Single-Shot Text Generation

Generate text from a prompt using any supported model.

```bash
mlx_lm generate [options]
```

#### Key Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | `mlx-community/Llama-3.2-3B-Instruct-4bit` | Model path or HF repo |
| `--prompt`, `-p` | str | `"hello"` | Input prompt (use `-` for stdin) |
| `--max-tokens`, `-m` | int | `100` | Max tokens to generate |
| `--temp` | float | `0.0` | Sampling temperature (0=greedy) |
| `--top-p` | float | `1.0` | Nucleus sampling threshold |
| `--min-p` | float | `0.0` | Minimum probability threshold |
| `--top-k` | int | `0` | Top-k sampling (0=disabled) |
| `--seed` | int | `None` | Random seed for reproducibility |
| `--adapter-path` | str | `None` | Path to LoRA adapters |
| `--trust-remote-code` | flag | `False` | Trust remote code for tokenizer |

#### Advanced Sampling

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--xtc-probability` | float | `0.0` | XTC sampling probability |
| `--xtc-threshold` | float | `0.0` | XTC threshold |
| `--min-tokens-to-keep` | int | `1` | Min tokens for min-p |
| `--repetition-penalty` | float | `1.0` | Repetition penalty |
| `--repetition-context-size` | int | `20` | Context for penalty |

#### Cache & Performance

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--max-kv-size` | int | `None` | Max KV cache size |
| `--prompt-cache-file` | str | `None` | Pre-cached prompt file |
| `--kv-bits` | int | `None` | KV cache quantization bits |
| `--kv-group-size` | int | `64` | KV cache group size |
| `--quantized-kv-start` | int | `5000` | When to start KV quantization |

#### Chat Templates

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--system-prompt` | str | `None` | System prompt for chat |
| `--prefill-response` | str | `None` | Prefill assistant response |
| `--ignore-chat-template` | flag | `False` | Use raw prompt |
| `--use-default-chat-template` | flag | `False` | Force default template |

#### Examples

```bash
# Basic generation
mlx_lm generate --model meta-llama/Llama-3-8B --prompt "Explain quantum computing"

# From stdin
echo "Write a haiku about AI" | mlx_lm generate --prompt -

# With LoRA adapter
mlx_lm generate --model llama-base --adapter-path ./my-adapter --prompt "Hello"

# High-quality sampling
mlx_lm generate --temp 0.7 --top-p 0.9 --repetition-penalty 1.1 \
    --prompt "Once upon a time"

# With KV cache quantization
mlx_lm generate --kv-bits 4 --quantized-kv-start 1000 \
    --prompt "Long story..."

# Using cached prompt
mlx_lm generate --prompt-cache-file cached_system.safetensors \
    --prompt "User query here"
```

---

### `chat` - Interactive Chat Session

Start an interactive chat session with a model.

```bash
mlx_lm chat [options]
```

#### Key Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | `mlx-community/Llama-3.2-3B-Instruct-4bit` | Model to chat with |
| `--max-tokens`, `-m` | int | `256` | Max tokens per response |
| `--temp` | float | `0.0` | Sampling temperature |
| `--top-p` | float | `1.0` | Nucleus sampling |
| `--system-prompt` | str | `None` | System prompt |
| `--max-kv-size` | int | `None` | Max KV cache size |
| `--adapter-path` | str | `None` | LoRA adapter path |

#### Interactive Commands

Once in chat mode:
- `q` - Quit the session
- `r` - Reset the chat (clear history)
- `h` - Display help

#### Examples

```bash
# Start chat with default model
mlx_lm chat

# Chat with specific model
mlx_lm chat --model Qwen/Qwen3-1.5B-Instruct

# With system prompt
mlx_lm chat --system-prompt "You are a helpful coding assistant" \
    --model meta-llama/Llama-3-8B-Instruct

# With adapter
mlx_lm chat --model base-model --adapter-path ./medical-adapter

# Higher temperature for creative responses
mlx_lm chat --temp 0.8 --top-p 0.95
```

---

## Training & Fine-Tuning

### `lora` - LoRA/DoRA/QLoRA Fine-Tuning

Fine-tune models with Low-Rank Adaptation.

```bash
mlx_lm lora [options]
```

#### Training Modes

| Option | Description |
|--------|-------------|
| `--fine-tune-type lora` | Standard LoRA (default) |
| `--fine-tune-type dora` | Weight-Decomposed LoRA |
| `--fine-tune-type full` | Full fine-tuning |

#### Core Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | Required | Model to fine-tune |
| `--data` | str | Required | Dataset path or HF repo |
| `--train` | flag | `False` | Enable training |
| `--test` | flag | `False` | Enable testing |
| `--config`, `-c` | str | `None` | YAML config file |

#### Training Parameters

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--batch-size` | int | `4` | Training batch size |
| `--iters` | int | `1000` | Training iterations |
| `--learning-rate` | float | `1e-5` | Learning rate |
| `--num-layers` | int | `16` | Layers to fine-tune (-1=all) |
| `--optimizer` | str | `adam` | Optimizer (adam/adamw/muon/sgd/adafactor) |
| `--seed` | int | `0` | Random seed |

#### LoRA Parameters

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--lora-rank` | int | `8` | LoRA rank |
| `--lora-scale` | float | `20.0` | LoRA scaling factor |
| `--lora-dropout` | float | `0.0` | LoRA dropout |

#### Advanced Training

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--grad-checkpoint` | flag | `False` | Gradient checkpointing |
| `--grad-accumulation-steps` | int | `1` | Gradient accumulation |
| `--max-seq-length` | int | `2048` | Max sequence length |
| `--mask-prompt` | flag | `False` | Mask prompt in loss |
| `--lr-schedule` | str | `None` | LR schedule config |

#### Validation & Saving

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--val-batches` | int | `25` | Validation batches |
| `--steps-per-report` | int | `10` | Report interval |
| `--steps-per-eval` | int | `200` | Evaluation interval |
| `--save-every` | int | `100` | Save checkpoint interval |
| `--adapter-path` | str | `adapters/` | Save path for adapters |
| `--resume-adapter-file` | str | `None` | Resume from checkpoint |

#### Logging

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--report-to` | str | `None` | Logging service (wandb/swanlab) |
| `--project-name` | str | `None` | Project name for logging |

#### Examples

```bash
# Basic LoRA fine-tuning
mlx_lm lora \
    --model meta-llama/Llama-3-8B \
    --train \
    --data mlx-community/wikisql \
    --iters 1000

# DoRA with custom parameters
mlx_lm lora \
    --model Qwen/Qwen3-1.5B \
    --fine-tune-type dora \
    --train \
    --data ./my_data \
    --lora-rank 16 \
    --lora-scale 10.0 \
    --learning-rate 2e-5

# Full fine-tuning (last 4 layers)
mlx_lm lora \
    --model small-model \
    --fine-tune-type full \
    --num-layers 4 \
    --train \
    --data ./data

# QLoRA (automatic with quantized model)
mlx_lm lora \
    --model mlx-community/Mixtral-8x7B-4bit \
    --train \
    --data ./data \
    --batch-size 1 \
    --grad-checkpoint

# Memory-efficient training
mlx_lm lora \
    --model large-model \
    --train \
    --data ./data \
    --batch-size 1 \
    --grad-accumulation-steps 4 \
    --grad-checkpoint \
    --num-layers 8

# With YAML config
mlx_lm lora --config config.yaml

# With logging
mlx_lm lora \
    --model meta-llama/Llama-3-8B \
    --train \
    --data ./data \
    --report-to wandb \
    --project-name my-finetuning

# Resume training
mlx_lm lora \
    --model meta-llama/Llama-3-8B \
    --train \
    --data ./data \
    --resume-adapter-file adapters/adapters.safetensors
```

---

### `fuse` - Merge LoRA Adapters

Fuse LoRA adapters into the base model.

```bash
mlx_lm fuse [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | `mlx_model` | Base model path |
| `--adapter-path` | str | `adapters` | Adapter weights path |
| `--save-path` | str | `fused_model` | Output path |
| `--dequantize` | flag | `False` | Dequantize to FP16 |
| `--upload-repo` | str | `None` | Upload to HF Hub |
| `--export-gguf` | flag | `False` | Export to GGUF format |
| `--gguf-path` | str | `ggml-model-f16.gguf` | GGUF output path |

#### Examples

```bash
# Basic fusion
mlx_lm fuse --model meta-llama/Llama-3-8B

# Custom paths
mlx_lm fuse \
    --model ./base-model \
    --adapter-path ./my-adapters \
    --save-path ./final-model

# Dequantize during fusion
mlx_lm fuse --model quantized-model --dequantize

# Fuse and upload
mlx_lm fuse \
    --model meta-llama/Llama-3-8B \
    --upload-repo my-org/my-finetuned-llama

# Export to GGUF
mlx_lm fuse \
    --model mistralai/Mixtral-8x7B-v0.1 \
    --export-gguf \
    --gguf-path mixtral-fused.gguf
```

---

## Model Management

### `convert` - Convert Models to MLX Format

Convert Hugging Face models to MLX format with optional quantization.

```bash
mlx_lm convert [options]
```

#### Core Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--hf-path` | str | Required | HF model repo or path |
| `--mlx-path` | str | `mlx_model` | Output path |
| `--dtype` | str | Auto | Data type (float16/bfloat16/float32) |
| `--revision` | str | `None` | HF model revision |
| `--trust-remote-code` | flag | `False` | Trust remote code |

#### Quantization Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--quantize`, `-q` | flag | `False` | Enable quantization |
| `--q-bits` | int | `4` | Quantization bits (2/4/8) |
| `--q-group-size` | int | `64` | Group size |
| `--q-mode` | str | `affine` | Mode (affine/symmetric) |
| `--dequantize` | flag | `False` | Dequantize model |

#### Mixed Quantization

| Option | Type | Description |
|--------|------|-------------|
| `--quant-recipe` | str | Mixed quant recipe |

Available recipes:
- `mixed_2_6` - 2-bit / 6-bit mixed
- `mixed_3_4` - 3-bit / 4-bit mixed
- `mixed_3_6` - 3-bit / 6-bit mixed
- `mixed_4_6` - 4-bit / 6-bit mixed

#### Upload

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--upload-repo` | str | `None` | Upload to HF Hub |

#### Examples

```bash
# Basic conversion
mlx_lm convert --hf-path meta-llama/Llama-3-8B

# With quantization
mlx_lm convert \
    --hf-path meta-llama/Llama-3-8B \
    --quantize \
    --q-bits 4 \
    --q-group-size 64

# Mixed quantization
mlx_lm convert \
    --hf-path meta-llama/Llama-3-8B \
    --quantize \
    --quant-recipe mixed_4_6

# Custom dtype
mlx_lm convert \
    --hf-path model-name \
    --dtype bfloat16

# Convert and upload
mlx_lm convert \
    --hf-path meta-llama/Llama-3-8B \
    --quantize \
    --upload-repo my-org/llama-3-8b-mlx-4bit

# Dequantize
mlx_lm convert \
    --hf-path mlx-community/Llama-3-8B-4bit \
    --dequantize
```

---

### `manage` - Cache Management

Manage Hugging Face cache for MLX models.

```bash
mlx_lm manage [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--scan` | flag | `False` | Scan HF cache |
| `--delete` | flag | `False` | Delete models |
| `--pattern` | str | `mlx` | Filter pattern |

#### Examples

```bash
# Scan cache for MLX models
mlx_lm manage --scan

# Scan with custom pattern
mlx_lm manage --scan --pattern "llama"

# Delete models matching pattern
mlx_lm manage --delete --pattern "old-model"

# View all cached models
mlx_lm manage --scan --pattern ""
```

---

### `upload` - Upload to Hugging Face Hub

Upload MLX models to Hugging Face Hub.

```bash
mlx_lm upload [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--path` | str | `mlx_model` | Model directory path |
| `--upload-repo` | str | Required | HF repo name |

#### Examples

```bash
# Upload model
mlx_lm upload \
    --path ./my-model \
    --upload-repo my-org/my-model-mlx

# Upload converted model
mlx_lm upload \
    --path ./mlx_model \
    --upload-repo my-username/model-name
```

---

## Quantization

### `quant.gptq` - GPTQ Quantization

Learned quantization using GPTQ algorithm.

```bash
mlx_lm quant.gptq [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | Required | Model to quantize |
| `--bits` | int | `4` | Quantization bits |
| `--group-size` | int | `64` | Group size |
| `--fallback-bits` | int | `8` | Fallback bits for critical layers |
| `--fallback-group-size` | int | `128` | Fallback group size |
| `--data` | str | `wikitext` | Calibration dataset |
| `--num-samples` | int | `512` | Calibration samples |
| `--batch-size` | int | `8` | Batch size |
| `--save-path` | str | `gptq_model` | Output path |

#### Examples

```bash
# Basic GPTQ
mlx_lm quant.gptq \
    --model meta-llama/Llama-3-8B \
    --bits 4 \
    --group-size 64

# With custom dataset
mlx_lm quant.gptq \
    --model model-name \
    --data c4 \
    --num-samples 1024

# Mixed precision
mlx_lm quant.gptq \
    --model model-name \
    --bits 4 \
    --fallback-bits 8
```

---

### `quant.awq` - AWQ Quantization

Activation-aware Weight Quantization.

```bash
mlx_lm quant.awq [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | Required | Model to quantize |
| `--bits` | int | `4` | Quantization bits |
| `--group-size` | int | `64` | Group size |
| `--data` | str | `wikitext` | Calibration dataset |
| `--num-samples` | int | `512` | Calibration samples |
| `--save-path` | str | `awq_model` | Output path |

#### Examples

```bash
# Basic AWQ
mlx_lm quant.awq \
    --model meta-llama/Llama-3-8B \
    --bits 4

# Custom calibration
mlx_lm quant.awq \
    --model model-name \
    --data c4 \
    --num-samples 1024 \
    --group-size 128
```

---

### `quant.dwq` - DWQ Quantization

Differentiable Weight Quantization (for very large models with pipeline parallelism).

```bash
mlx_lm quant.dwq [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | Required | Model to quantize |
| `--bits` | int | `4` | Quantization bits |
| `--group-size` | int | `64` | Group size |
| `--data` | str | Required | Training dataset |
| `--iters` | int | `1000` | Training iterations |
| `--batch-size` | int | `4` | Batch size |
| `--learning-rate` | float | `1e-4` | Learning rate |
| `--temperature` | float | `2.0` | Distillation temperature |
| `--save-path` | str | `dwq_model` | Output path |

#### Examples

```bash
# DWQ for large models
mlx_lm quant.dwq \
    --model deepseek-ai/DeepSeek-V3 \
    --data wikitext \
    --bits 4 \
    --iters 500
```

---

### `quant.dynamic_quant` - Dynamic Quantization

Dynamic quantization without calibration.

```bash
mlx_lm quant.dynamic_quant [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | Required | Model to quantize |
| `--bits` | int | `4` | Quantization bits |
| `--group-size` | int | `64` | Group size |
| `--save-path` | str | `quantized_model` | Output path |

#### Examples

```bash
# Quick dynamic quantization
mlx_lm quant.dynamic_quant \
    --model meta-llama/Llama-3-8B \
    --bits 4
```

---

## Evaluation & Benchmarking

### `evaluate` - lm-eval-harness Integration

Evaluate models using lm-evaluation-harness.

```bash
mlx_lm evaluate [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | Required | Model to evaluate |
| `--tasks` | str | Required | Evaluation tasks (comma-separated) |
| `--num-fewshot` | int | `0` | Few-shot examples |
| `--batch-size` | int | `8` | Batch size |
| `--trust-remote-code` | flag | `False` | Trust remote code |

#### Common Tasks

- `hellaswag` - Common sense reasoning
- `mmlu` - Massive Multitask Language Understanding
- `arc_challenge` - ARC Challenge
- `truthfulqa` - TruthfulQA
- `winogrande` - Winogrande
- `gsm8k` - Grade school math

#### Examples

```bash
# Single task
mlx_lm evaluate \
    --model meta-llama/Llama-3-8B \
    --tasks hellaswag

# Multiple tasks
mlx_lm evaluate \
    --model model-name \
    --tasks hellaswag,mmlu,arc_challenge \
    --num-fewshot 5

# With batch processing
mlx_lm evaluate \
    --model model-name \
    --tasks mmlu \
    --batch-size 16
```

---

### `perplexity` - Perplexity Evaluation

Calculate perplexity on datasets.

```bash
mlx_lm perplexity [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | Required | Model to evaluate |
| `--data` | str | `wikitext` | Dataset |
| `--num-samples` | int | `-1` | Number of samples (-1=all) |
| `--sequence-length` | int | `2048` | Sequence length |
| `--batch-size` | int | `8` | Batch size |

#### Examples

```bash
# Basic perplexity
mlx_lm perplexity \
    --model meta-llama/Llama-3-8B

# Custom dataset
mlx_lm perplexity \
    --model model-name \
    --data c4 \
    --num-samples 1000

# Long sequences
mlx_lm perplexity \
    --model model-name \
    --sequence-length 4096 \
    --batch-size 4
```

---

### `benchmark` - Speed Benchmarking

Benchmark generation speed and throughput.

```bash
mlx_lm benchmark [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | Auto | Model to benchmark |
| `--prompt-tokens`, `-p` | int | `512` | Prompt length |
| `--generation-tokens`, `-g` | int | `1024` | Generation length |
| `--batch-size`, `-b` | int | `1` | Batch size |
| `--num-trials`, `-n` | int | `5` | Number of trials |

#### Examples

```bash
# Basic benchmark
mlx_lm benchmark --model meta-llama/Llama-3-8B

# Custom configuration
mlx_lm benchmark \
    --model model-name \
    --prompt-tokens 1024 \
    --generation-tokens 2048 \
    --batch-size 4 \
    --num-trials 10

# Quick benchmark
mlx_lm benchmark -p 256 -g 512 -n 3
```

---

## Server & API

### `server` - OpenAI-Compatible API Server

Run an OpenAI-compatible API server.

```bash
mlx_lm server [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | Required | Model to serve |
| `--adapter-path` | str | `None` | LoRA adapter path |
| `--host` | str | `127.0.0.1` | Server host |
| `--port` | int | `8080` | Server port |
| `--trust-remote-code` | flag | `False` | Trust remote code |
| `--log-level` | str | `INFO` | Logging level |

#### Examples

```bash
# Start server
mlx_lm server --model meta-llama/Llama-3-8B

# Custom host/port
mlx_lm server \
    --model model-name \
    --host 0.0.0.0 \
    --port 8000

# With adapter
mlx_lm server \
    --model base-model \
    --adapter-path ./adapters
```

#### API Usage

```bash
# Chat completions
curl http://localhost:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "messages": [{"role": "user", "content": "Hello!"}],
        "temperature": 0.7,
        "max_tokens": 100
    }'

# Text completions
curl http://localhost:8080/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "prompt": "Once upon a time",
        "temperature": 0.7,
        "max_tokens": 100
    }'

# Model info
curl http://localhost:8080/v1/models
```

---

## Utilities

### `cache_prompt` - Save Prompt Cache

Pre-compute and save prompt cache for reuse.

```bash
mlx_lm cache_prompt [options]
```

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--model` | str | `mlx_model` | Model path |
| `--prompt` | str | Required | Prompt to cache |
| `--prompt-cache-file` | str | Required | Output file (.safetensors) |
| `--kv-bits` | int | `None` | KV cache quantization |
| `--kv-group-size` | int | `64` | KV cache group size |
| `--max-kv-size` | int | `None` | Max KV cache size |
| `--ignore-chat-template` | flag | `False` | Raw prompt |

#### Examples

```bash
# Cache system prompt
mlx_lm cache_prompt \
    --model meta-llama/Llama-3-8B \
    --prompt "You are a helpful assistant." \
    --prompt-cache-file system.safetensors

# With quantization
mlx_lm cache_prompt \
    --model model-name \
    --prompt "Long instruction..." \
    --prompt-cache-file instruction.safetensors \
    --kv-bits 4

# From file
mlx_lm cache_prompt \
    --model model-name \
    --prompt "$(cat prompt.txt)" \
    --prompt-cache-file cached.safetensors
```

---

## Quick Reference

### Common Workflows

#### 1. Convert & Quantize Model

```bash
# Download and quantize
mlx_lm convert \
    --hf-path meta-llama/Llama-3-8B \
    --quantize \
    --q-bits 4 \
    --upload-repo my-org/llama-3-8b-mlx-4bit
```

#### 2. Fine-Tune with LoRA

```bash
# Train
mlx_lm lora \
    --model meta-llama/Llama-3-8B \
    --train \
    --data ./data \
    --iters 1000 \
    --adapter-path ./adapters

# Fuse
mlx_lm fuse \
    --model meta-llama/Llama-3-8B \
    --adapter-path ./adapters \
    --save-path ./finetuned-model
```

#### 3. Evaluate Model

```bash
# Perplexity
mlx_lm perplexity --model model-name

# Benchmarks
mlx_lm evaluate --model model-name --tasks hellaswag,mmlu

# Speed
mlx_lm benchmark --model model-name
```

#### 4. Serve Model

```bash
# Start server
mlx_lm server --model model-name --port 8080

# Use with OpenAI SDK
export OPENAI_API_KEY="dummy"
export OPENAI_BASE_URL="http://localhost:8080/v1"

# Python client
from openai import OpenAI
client = OpenAI(
    api_key="dummy",
    base_url="http://localhost:8080/v1"
)
response = client.chat.completions.create(
    model="model-name",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### Command Cheat Sheet

| Task | Command |
|------|---------|
| Generate text | `mlx_lm generate --prompt "..."` |
| Chat | `mlx_lm chat` |
| Convert model | `mlx_lm convert --hf-path model-name` |
| Quantize (GPTQ) | `mlx_lm quant.gptq --model model-name` |
| Train LoRA | `mlx_lm lora --model model-name --train --data ./data` |
| Fuse adapter | `mlx_lm fuse --model model-name` |
| Evaluate | `mlx_lm evaluate --model model-name --tasks task-name` |
| Benchmark | `mlx_lm benchmark --model model-name` |
| Start server | `mlx_lm server --model model-name` |
| Manage cache | `mlx_lm manage --scan` |

### Getting Help

```bash
# General help
mlx_lm --help

# Subcommand help
mlx_lm generate --help
mlx_lm lora --help
mlx_lm server --help

# Version
mlx_lm --version
```

---

## Environment Variables

Useful environment variables:

```bash
# Tokenizer parallelism
export TOKENIZERS_PARALLELISM=true

# HuggingFace cache
export HF_HOME=/path/to/cache

# MLX device
export MLX_DEVICE=gpu  # or cpu

# Logging
export MLX_LM_LOG_LEVEL=DEBUG
```

---

## Configuration Files

### LoRA YAML Config Example

```yaml
# config.yaml
model: "meta-llama/Llama-3-8B"
train: true
data: "mlx-community/wikisql"
batch_size: 4
iters: 1000
learning_rate: 1e-5
num_layers: 16
fine_tune_type: "lora"

lora_parameters:
  rank: 8
  dropout: 0.0
  scale: 20.0

optimizer: "adamw"
optimizer_config:
  adamw:
    weight_decay: 0.01

lr_schedule:
  name: "cosine_decay"
  arguments: [1e-5, 1000]
  warmup: 100
  warmup_init: 0.0

adapter_path: "adapters"
save_every: 100
steps_per_report: 10
steps_per_eval: 200
grad_checkpoint: true
```

Usage:
```bash
mlx_lm lora --config config.yaml
```

---

## Best Practices

### Memory Management

1. **Use Quantization**: 4-bit quantization reduces memory by ~75%
   ```bash
   mlx_lm convert --hf-path model --quantize --q-bits 4
   ```

2. **Gradient Checkpointing**: Trade compute for memory
   ```bash
   mlx_lm lora --train --grad-checkpoint
   ```

3. **Batch Size**: Reduce if OOM
   ```bash
   mlx_lm lora --train --batch-size 1 --grad-accumulation-steps 4
   ```

4. **KV Cache Quantization**: For long sequences
   ```bash
   mlx_lm generate --kv-bits 4
   ```

### Performance Optimization

1. **Batch Generation**: Use batch mode for throughput
   ```bash
   mlx_lm benchmark --batch-size 4
   ```

2. **Prompt Caching**: Cache system prompts
   ```bash
   mlx_lm cache_prompt --prompt "System prompt" --prompt-cache-file cache.safetensors
   mlx_lm generate --prompt-cache-file cache.safetensors --prompt "User query"
   ```

3. **Warm-up**: First run is slower due to compilation

### Model Selection

- **Small tasks**: Llama-3.2-3B, Qwen-0.5B
- **General use**: Llama-3-8B, Qwen3-7B
- **Long context**: Llama-3 (128K), Qwen2 (32K+)
- **Code**: StarCoder2, DeepSeek-Coder
- **Math**: DeepSeek-Math, Qwen-Math
- **MoE**: Mixtral-8x7B, Qwen-MoE, DeepSeek-V2

---

**For more information**, see:
- [MODEL_ARCHITECTURES.md](models/MODEL_ARCHITECTURES.md) - Architecture details
- [LORA.md](../mlx_lm/LORA.md) - Fine-tuning guide
- [SERVER.md](../mlx_lm/SERVER.md) - API server documentation
- [GitHub Issues](https://github.com/ml-explore/mlx-lm/issues) - Report bugs

---

*Generated for MLX-LM - Apple's Machine Learning Framework for LLMs on Apple Silicon*
