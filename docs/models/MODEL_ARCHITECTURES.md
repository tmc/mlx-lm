# MLX-LM Model Architectures

**Comprehensive documentation of all model architectures, their relationships, features, and evolution**

Last Updated: 2025-11-15

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture Timeline](#architecture-timeline)
3. [Training & Fine-Tuning](#training--fine-tuning)
4. [Infrastructure Components](#infrastructure-components)
5. [Model Architecture Families](#model-architecture-families)
6. [Feature Matrix](#feature-matrix)
7. [Architecture Relationships](#architecture-relationships)
8. [Technical Deep Dives](#technical-deep-dives)
9. [Implementation Guidelines](#implementation-guidelines)

---

## Overview

MLX-LM supports **98 model architecture files** implementing support for over 50+ distinct model families. The architectures range from classic transformers (GPT-2) to cutting-edge hybrid models combining attention and state space models (Jamba, Griffin), and include advanced features like Mixture of Experts (MoE), Multi-Head Latent Attention (MLA), and extreme quantization (BitNet).

### Architecture Categories

```mermaid
graph TD
    A[MLX-LM Models] --> B[Pure Transformer]
    A --> C[Mixture of Experts]
    A --> D[State Space Models]
    A --> E[Hybrid SSM+Attention]
    A --> F[Specialized]

    B --> B1[Decoder-Only LLMs]
    B --> B2[Vision-Language]

    C --> C1[Sparse MoE]
    C --> C2[Dense+Sparse Hybrid]

    D --> D1[Pure SSM]
    D --> D2[Recurrent Units]

    E --> E1[Attention+Mamba]
    E --> E2[Attention+RG-LRU]

    F --> F1[BitNet 1.58-bit]
    F --> F2[Multi-Head Latent Attention]
    F --> F3[Blocksparse]

    style A fill:#e1f5ff
    style B fill:#ffe1e1
    style C fill:#e1ffe1
    style D fill:#ffe1f5
    style E fill:#f5e1ff
    style F fill:#fff5e1
```

### Statistics

- **Total Files**: 98 Python files
- **Model Families**: 50+ distinct architectures
- **First Model Added**: 2024-01-12 (Llama, Phi-2, Base infrastructure)
- **Latest Additions**: 2025-11 (Kimi Linear, Pipeline parallelism, Bailing MoE Linear)
- **Infrastructure Components**: 8 core files
- **Architecture Files**: 88+ model implementations
- **Total Lines of Code**: ~70,000+ lines

---

## Architecture Timeline

### Evolution Timeline (2024-2025)

```mermaid
timeline
    title MLX-LM Architecture Evolution (2024-2025)

    2024-01 : Base Infrastructure (Llama, Phi-2)
            : Mixtral (First MoE)
            : Qwen, PLaMo, StableLM

    2024-02 : Qwen2, OLMo
            : Phixtral Hybrid
            : Gemma

    2024-03 : StarCoder2
            : Cohere Command-R
            : DBRX (Fine-grained MoE)

    2024-04 : Qwen2-MoE
            : Phi-3 (LongRoPE)
            : MiniCPM, OpenELM

    2024-05 : Switch Layers Infrastructure
            : GPT-BigCode, InternLM2
            : Phi-3 Small (Blocksparse)

    2024-06 : GPT-2, SuScaled RoPE
            : OpenLM
            : Gemma2 (Sliding window)

    2024-07 : Griffin (First Hybrid)
            : GPT-NeoX
            : DeepSeek-V2 (MLA + MoE)

    2024-08 : DeepSeek v1
            : Phi-3.5-MoE
            : Nemotron

    2024-09 : Mamba (Pure SSM)

    2024-10 : Cache System Upgrades

    2024-11 : Hunyuan MoE

    2024-12 : OLMo2
            : EXAONE + RoPE Utils
            : Cohere2

    2025-01 : DeepSeek-V3 (Pipeline Parallel)
            : InternLM3
            : Helium

    2025-02 : Granite
            : PLaMo2

    2025-03 : OLMoE
            : Gemma3 Family
            : MiniCPM3

    2025-04 : Llama4
            : Nemotron-NAS
            : GLM4, Baichuan M1
            : Qwen3 + Qwen3-MoE

    2025-05 : MiMo
            : Mistral3, Pixtral

    2025-06 : AFM7
            : Gemma3n (Griffin-based)

    2025-07 : DOTS
            : BitNet 1.58 (Ternary)
            : ERNIE 4.5 MoE, SmolLM3
            : LFM2, EXAONE4, GLM4-MoE

    2025-08 : GPT-OSS, Hunyuan Dense
            : Bailing MoE
            : LFM2-VL, SEED-OSS
            : Qwen2-VL

    2025-09 : Granite MoE Family
            : Apertus, Nemotron-H
            : Klear, Lille-130M
            : SSM Optimizations
            : Qwen3-Next, GLM
            : Llama4 Text
            : Mamba2 (SSD), Gated-Delta
            : Falcon-H1

    2025-10 : OLMo3
            : Pipeline Parallelism
            : Qwen3-VL MoE
            : Jamba (Hybrid)
            : Nanochat, Minimax-M2

    2025-11 : Bailing MoE Linear
            : Kimi Linear
            : DWQ Large Models
```

### Key Milestones Timeline

```mermaid
gantt
    title Major Architecture Milestones
    dateFormat YYYY-MM-DD

    section Foundation
    Base Infrastructure           :milestone, 2024-01-12, 0d
    First MoE (Mixtral)          :milestone, 2024-01-15, 0d

    section MoE Evolution
    DBRX Fine-grained            :milestone, 2024-03-28, 0d
    Switch Layers                :milestone, 2024-05-21, 0d
    DeepSeek-V2 (MLA)           :milestone, 2024-07-18, 0d

    section SSM & Hybrid
    Griffin (First Hybrid)       :milestone, 2024-07-07, 0d
    Mamba (Pure SSM)            :milestone, 2024-09-28, 0d
    Mamba2 (SSD)                :milestone, 2025-09-17, 0d
    Jamba (Triple Hybrid)       :milestone, 2025-10-14, 0d

    section Long Context
    SuScaled RoPE               :milestone, 2024-06-11, 0d
    RoPE Utils Unified          :milestone, 2024-12-09, 0d

    section Efficiency
    Cache Improvements          :milestone, 2024-10-07, 0d
    BitNet 1.58                 :milestone, 2025-07-03, 0d

    section Scale
    Pipeline Parallelism        :milestone, 2025-01-09, 0d
    DWQ Large Models            :milestone, 2025-11-07, 0d
```

### Architecture Category Timeline

```mermaid
gantt
    title Architecture Categories Over Time
    dateFormat YYYY-MM
    axisFormat %Y-%m

    section Pure Transformers
    Llama Family                 :2024-01, 2025-09
    Gemma Family                 :2024-02, 2025-06
    Qwen Family                  :2024-01, 2025-10
    Phi Family                   :2024-01, 2024-08
    GPT Family                   :2024-05, 2025-08
    Cohere Family                :2024-03, 2024-12

    section MoE Models
    Mixtral                      :2024-01, 2024-01
    Qwen MoE                     :2024-04, 2025-10
    DeepSeek MoE                 :2024-07, 2025-01
    Phi MoE                      :2024-05, 2024-08
    Granite MoE                  :2025-02, 2025-09

    section SSM & Hybrid
    Griffin                      :2024-07, 2024-07
    Mamba                        :2024-09, 2024-09
    Mamba2                       :2025-09, 2025-09
    Jamba                        :2025-10, 2025-10

    section Infrastructure
    Base Components              :2024-01, 2024-01
    Switch Layers                :2024-05, 2024-05
    RoPE Utils                   :2024-06, 2024-12
    Cache System                 :2024-01, 2024-10
    SSM Operations               :2024-09, 2025-09
    BitLinear                    :2025-07, 2025-07
    Pipeline                     :2025-01, 2025-11
```

---

## Training & Fine-Tuning

MLX-LM provides comprehensive training and fine-tuning capabilities across all supported architectures.

### Training Support Overview

```mermaid
graph TD
    A[Training Methods] --> B[LoRA]
    A --> C[DoRA]
    A --> D[QLoRA]
    A --> E[Full Fine-Tuning]

    B --> B1[Low-Rank Adaptation<br/>Default: rank=8]
    B --> B2[Works with all models]
    B --> B3[Memory efficient]

    C --> C1[Weight-Decomposed LoRA<br/>Better quality]
    C --> C2[Not for SwitchLinear yet]

    D --> D1[Quantized LoRA<br/>4-bit/8-bit base]
    D --> D2[Automatic when base quantized]
    D --> D3[Works with MoE]

    E --> E1[Full model weights<br/>--fine-tune-type full]
    E --> E2[Highest quality]
    E --> E3[Most memory intensive]

    style A fill:#e1f5ff
    style B fill:#ffe1e1
    style C fill:#e1ffe1
    style D fill:#ffe1f5
    style E fill:#fff5e1
```

### Universal LoRA Support

**All models support LoRA/DoRA/QLoRA** through automatic layer wrapping:

```mermaid
graph LR
    A[Model Layers] --> B{Layer Type}

    B --> C[nn.Linear]
    B --> D[nn.QuantizedLinear]
    B --> E[nn.Embedding]
    B --> F[nn.QuantizedEmbedding]
    B --> G[SwitchLinear]
    B --> H[QuantizedSwitchLinear]

    C --> I[LoRALinear]
    D --> I
    E --> J[LoRAEmbedding]
    F --> J
    G --> K[LoRASwitchLinear]
    H --> K

    I --> L[Trainable Adapters]
    J --> L
    K --> L

    style A fill:#e1f5ff
    style L fill:#ffe1e1
```

### MoE-Specific LoRA

**Mixture of Experts models** get specialized treatment:

```python
# LoRASwitchLinear: Per-expert LoRA weights
class LoRASwitchLinear:
    lora_a: shape = (num_experts, r, input_dims)
    lora_b: shape = (num_experts, output_dims, r)

    # Efficient expert routing with gather_mm
    # Only active experts' LoRA weights computed
```

**MoE Models with LoRA Support**:
- Mixtral (8 experts, top-2)
- Qwen2-MoE / Qwen3-MoE / Qwen3-VL-MoE
- DeepSeek-V2 / DeepSeek-V3 (shared + routed experts)
- Phi-MoE / Phi3Small (blocksparse)
- DBRX (16 experts, top-4)
- Jamba (MoE + Mamba + Attention)
- Granite MoE / Granite MoE Hybrid
- OLMoE
- GLM4-MoE
- ERNIE 4.5 MoE
- Bailing MoE / Bailing MoE Linear
- Hunyuan MoE
- LFM2-MoE

### Officially Supported Model Families

According to `LORA.md`, these families have explicit LoRA support:

| Family | LoRA | DoRA | QLoRA | Notes |
|--------|------|------|-------|-------|
| **Llama** | ✅ | ✅ | ✅ | All variants |
| **Mistral/Mixtral** | ✅ | ✅ | ✅ | Including MoE |
| **Phi** | ✅ | ✅ | ✅ | Phi-2, Phi-3 family |
| **Qwen** | ✅ | ✅ | ✅ | Qwen2/3, MoE, VL |
| **Gemma** | ✅ | ✅ | ✅ | Gemma 1/2/3 |
| **OLMo** | ✅ | ✅ | ✅ | OLMo, OLMo2, OLMoE |
| **MiniCPM** | ✅ | ✅ | ✅ | MiniCPM, MiniCPM3 |
| **InternLM** | ✅ | ✅ | ✅ | InternLM2/3 |

**In practice**, nearly all models work due to universal layer wrapping.

### Custom LoRA Implementations

Some models implement custom `to_lora()` methods for specialized handling:

| Model | Custom LoRA | Reason |
|-------|-------------|---------|
| `afm7.py` | ✅ | Custom attention structure |
| `deepseek_v2.py` | ✅ | Multi-Head Latent Attention (MLA) |
| `deepseek_v3.py` | ✅ | Enhanced MLA + Pipeline |
| `kimi_linear.py` | ✅ | Linear attention variant |
| `kimi_vl.py` | ✅ | Vision-language |
| `longcat_flash.py` | ✅ | Flash attention optimizations |
| `minicpm3.py` | ✅ | QK normalization |

### Training Features

```mermaid
graph TD
    A[Training Features] --> B[Memory Optimization]
    A --> C[Data Formats]
    A --> D[Advanced Options]

    B --> B1[Gradient Checkpointing<br/>--grad-checkpoint]
    B --> B2[Gradient Accumulation<br/>--grad-accumulation-steps]
    B --> B3[Partial Layer Training<br/>--num-layers]
    B --> B4[QLoRA<br/>Automatic w/ quantized base]

    C --> C1[Chat Format<br/>Multi-turn conversations]
    C --> C2[Completions<br/>Prompt + completion]
    C --> C3[Text Format<br/>Raw text]
    C --> C4[Tools Format<br/>Function calling]

    D --> D1[Prompt Masking<br/>--mask-prompt]
    D --> D2[Learning Rate Schedules<br/>--lr-schedule]
    D --> D3[Multiple Optimizers<br/>Adam/AdamW/Muon/SGD]
    D --> D4[Logging<br/>WandB, SwanLab]

    style A fill:#e1f5ff
    style B fill:#ffe1e1
    style C fill:#e1ffe1
    style D fill:#ffe1f5
```

### Quick Start Examples

#### Basic LoRA Fine-Tuning

```bash
# Fine-tune Llama with LoRA
mlx_lm.lora \
    --model meta-llama/Llama-3-8B \
    --train \
    --data mlx-community/wikisql \
    --batch-size 4 \
    --iters 1000 \
    --learning-rate 1e-5
```

#### MoE Model Fine-Tuning

```bash
# Fine-tune Mixtral (8 experts)
mlx_lm.lora \
    --model mistralai/Mixtral-8x7B-v0.1 \
    --train \
    --data your_data/ \
    --batch-size 2 \
    --num-layers 8 \
    --iters 600

# Fine-tune DeepSeek-V3 (shared + routed experts)
mlx_lm.lora \
    --model deepseek-ai/DeepSeek-V3 \
    --train \
    --data your_data/ \
    --batch-size 1 \
    --grad-checkpoint \
    --num-layers 4
```

#### QLoRA (Quantized LoRA)

```bash
# Automatically uses QLoRA if base model is quantized
mlx_lm.lora \
    --model mlx-community/Mixtral-8x7B-4bit \
    --train \
    --data your_data/ \
    --batch-size 4
```

#### DoRA (Weight-Decomposed LoRA)

```bash
# Use DoRA for better quality
mlx_lm.lora \
    --model meta-llama/Llama-3-8B \
    --fine-tune-type dora \
    --train \
    --data your_data/
```

#### Full Fine-Tuning

```bash
# Fine-tune entire model (not just adapters)
mlx_lm.lora \
    --model Qwen/Qwen3-0.6b \
    --fine-tune-type full \
    --train \
    --data your_data/ \
    --num-layers 4  # Only last 4 layers
```

### Memory Optimization Strategies

```mermaid
graph LR
    A[Memory Issues?] --> B{Choose Strategy}

    B --> C[QLoRA<br/>4-bit base model]
    B --> D[Smaller Batch<br/>--batch-size 1]
    B --> E[Fewer Layers<br/>--num-layers 4]
    B --> F[Grad Checkpoint<br/>--grad-checkpoint]
    B --> G[Grad Accumulation<br/>Multiple steps]

    C --> H[8x reduction]
    D --> H
    E --> H[Less backprop]
    F --> H[Trade compute<br/>for memory]
    G --> H[Effective larger<br/>batch]

    style A fill:#e1f5ff
    style H fill:#ffe1e1
```

### Adapter Fusion

```bash
# Fuse LoRA weights into base model
mlx_lm.fuse \
    --model meta-llama/Llama-3-8B \
    --adapter-path adapters/ \
    --save-path fused_model/

# Fuse and upload to Hugging Face
mlx_lm.fuse \
    --model meta-llama/Llama-3-8B \
    --upload-repo your-username/my-finetuned-llama

# Fuse and export to GGUF (Llama/Mistral/Mixtral only)
mlx_lm.fuse \
    --model mistralai/Mixtral-8x7B-v0.1 \
    --export-gguf \
    --gguf-path model.gguf
```

### Training Performance

**Typical speeds on Apple Silicon**:

| Model | Size | Batch | Layers | Tokens/sec | Memory |
|-------|------|-------|--------|------------|--------|
| Llama-3-8B | 8B | 4 | 16 | ~350 | 24GB |
| Mixtral-8x7B | 47B | 1 | 8 | ~80 | 64GB |
| Qwen-0.6B | 0.6B | 8 | -1 | ~800 | 16GB |
| Phi-3-3.8B | 3.8B | 4 | 16 | ~400 | 20GB |

*M2 Ultra with 192GB unified memory

### Special Cases

**SSM Models (Mamba/Mamba2)**:
- LoRA applies to input/output projection layers
- SSM parameters (A, B, C, dt) not typically adapted
- Works but may have limited effectiveness

**Hybrid Models (Jamba, Griffin)**:
- LoRA on attention layers: Standard behavior
- LoRA on SSM projections: Supported
- LoRA on MoE experts (Jamba): Full `LoRASwitchLinear` support

**BitNet**:
- Uses `BitLinear` (ternary weights)
- LoRA infrastructure compatible but untested
- May require special handling for 1.58-bit weights

**Vision-Language Models**:
- Text components: Full LoRA support
- Vision encoders: Model-dependent
- Cross-attention: Supported where applicable

---

## Infrastructure Components

### 1. Base (`base.py`)

**Added**: 2024-01-12 (v560de60)

Core infrastructure for all models.

**Key Components**:
```python
class BaseModelArgs:
    """Base configuration with from_dict() helper"""

def create_causal_mask(N, offset, window_size, padding_mask):
    """Causal masks with sliding window support"""

def create_attention_mask(h, cache):
    """High-level mask creation with cache"""

def scaled_dot_product_attention(q, k, v, scale, mask, cache):
    """Quantization-aware SDPA"""
```

**Features**:
- Sliding window attention support
- Left/right padding for batched sequences
- Quantized attention paths
- Cache-aware masking

---

### 2. Cache System (`cache.py`)

**Added**: 2024-01-12 (v560de60)
**Major Update**: 2024-10-07 (v0c8e878) - Quantization & improvements

Advanced caching system for efficient inference.

**Cache Types**:

```mermaid
graph TD
    A[Cache Types] --> B[KVCache]
    A --> C[QuantizedKVCache]
    A --> D[RotatingKVCache]
    A --> E[BatchKVCache]
    A --> F[ChunkedKVCache]
    A --> G[MambaCache]
    A --> H[CacheList]

    B --> B1[Dynamic growth<br/>step=256]
    C --> C1[4/8-bit quantization<br/>group_size=64]
    D --> D1[Fixed size<br/>rotation]
    E --> E1[Batched sequences<br/>left padding]
    F --> F1[Fixed chunks<br/>sliding window]
    G --> G1[SSM states<br/>conv+state]
    H --> H1[Multiple caches<br/>hybrid models]

    style A fill:#e1f5ff
    style B fill:#ffe1e1
    style C fill:#e1ffe1
    style D fill:#ffe1f5
```

**Capabilities**:
- **Dynamic Growth**: Step-based allocation (default 256 tokens)
- **Quantization**: 4-bit/8-bit with affine or symmetric modes
- **Rotation**: Fixed-size with attention sinks (`keep` parameter)
- **Batching**: Per-sequence offsets for batch processing
- **Trimming**: Prompt cache management
- **Persistence**: Save/load to `.safetensors`
- **Hybrid**: Mix cache types for different layers

**Usage Example**:
```python
# Standard KV cache with dynamic growth
cache = KVCache(head_dim=128, n_kv_heads=8)

# Quantized cache for memory efficiency
qcache = QuantizedKVCache(head_dim=128, n_kv_heads=8,
                          bits=4, group_size=64)

# Rotating cache for infinite context
rcache = RotatingKVCache(head_dim=128, n_kv_heads=8,
                         max_size=4096, keep=4)

# Batch cache for parallel processing
bcache = BatchKVCache(head_dim=128, n_kv_heads=8, batch_size=4)
```

---

### 3. RoPE Utilities (`rope_utils.py`)

**Added**: 2024-12-09 (v2d5258a)

Unified Rotary Position Embedding implementations.

```mermaid
graph LR
    A[RoPE Variants] --> B[Default/Linear]
    A --> C[Llama3RoPE]
    A --> D[YarnRoPE]
    A --> E[SuScaledRoPE]
    A --> F[mRoPE]

    B --> B1[Basic RoPE<br/>Linear scaling]
    C --> C1[Wavelength interp<br/>Low/high freq factors]
    D --> D1[NTK-aware<br/>Beta fast/slow<br/>mscale]
    E --> E1[Long context<br/>Short/long factors<br/>LongRoPE]
    F --> F1[Multi-resolution<br/>Experimental]

    style A fill:#e1f5ff
```

**RoPE Scaling Methods**:

1. **Default/Linear**: Simple scaling
   - `theta *= scaling_factor`

2. **Llama3RoPE**: Wavelength-based interpolation
   - Smooth transition between low/high frequency factors
   - Formula: `wavelen = 2π / freq`
   - Low wavelengths: factor close to 1
   - High wavelengths: factor = original_max / new_max

3. **YarnRoPE**: NTK-aware interpolation
   - Beta parameters for fast/slow dimensions
   - mscale correction for attention magnitude
   - Correction range for partial application

4. **SuScaledRoPE (LongRoPE)**: Long context extension
   - Short factor for < original context
   - Long factor for > original context
   - Smooth interpolation between factors
   - mscale support

5. **mRoPE**: Multi-resolution (experimental)
   - Different RoPE bases per dimension

**Factory Function**:
```python
def initialize_rope(rope_scaling, dims, traditional, base, max_position_embeddings):
    """
    Returns appropriate RoPE implementation

    rope_scaling format:
    {
        "type": "linear" | "llama3" | "yarn" | "longrope",
        "factor": 8.0,  # scaling factor
        # Type-specific parameters...
    }
    """
```

---

### 4. Switch Layers (`switch_layers.py`)

**Added**: 2024-05-21 (v37398a0)

Mixture of Experts infrastructure with efficient routing.

**Components**:

```mermaid
graph TD
    A[Switch Layers] --> B[SwitchLinear]
    A --> C[QuantizedSwitchLinear]
    A --> D[SwitchGLU]
    A --> E[SwitchMLP]

    B --> B1[gather_mm<br/>Expert routing]
    C --> C1[gather_qmm<br/>Quantized experts]
    D --> D1[Gated Linear Unit<br/>gate+up+down per expert]
    E --> E1[Standard MLP<br/>fc1+fc2 per expert]

    style A fill:#e1f5ff
    style B fill:#ffe1e1
    style C fill:#e1ffe1
    style D fill:#ffe1f5
    style E fill:#fff5e1
```

**Features**:
- **gather_mm**: Efficient expert gathering for matmul
- **Sorted Routing**: Automatic sorting for >64 tokens
- **Quantization**: 4-bit/8-bit expert weights
- **SwiGLU**: Compiled activation for GLU variant

**Usage Pattern**:
```python
# In MoE layer
router_logits = self.gate(x)  # [batch, seq, num_experts]
top_k_indices = argpartition(-router_logits, kth=topk-1, axis=-1)[:, :, :topk]
top_k_scores = softmax(gather(router_logits, top_k_indices), axis=-1)

# SwitchGLU handles the rest
output = self.experts(x, top_k_indices, top_k_scores)
```

---

### 5. SSM Operations (`ssm.py`)

**Added**: 2024-09-12 (v80c217f)

State Space Model primitives for Mamba/Mamba2.

**Key Functions**:

```python
def ssm_attn(x, dt, A, B, C, D=None, dt_bias=None, step=256, mask=None):
    """
    Attention-like SSM for prefill (chunked processing)

    Args:
        x: Input [batch, seq_len, dim]
        dt, A, B, C: SSM parameters
        step: Chunk size (default 256)

    Returns:
        y: Output [batch, seq_len, dim]
        final_state: For next chunk
    """

def ssm_update_kernel(x_group, dt_group, A_group, B_group, C_group, ...):
    """
    Custom Metal kernel for single-token SSM update

    Optimized for inference (seq_len=1)
    Uses SIMD and threadgroup optimization
    """

def ssm_update(x, conv_cache, ssm_cache, dt, A, B, C, D):
    """
    Dispatcher: kernel for single token, attention mode for prefill
    """
```

**Metal Kernel Features**:
- SIMD reduction for parallel computation
- Threadgroup memory optimization
- Templated for different dtypes (float32, float16, bfloat16)
- Grouped operations for multi-head SSM

**Utilities**:
```python
def segsum(x, mask=None):
    """Segmented cumulative sum (triangular pattern)"""

def compute_dt(dt, dt_bias=None, time_step_limit=None):
    """Delta time computation with softplus and clipping"""
```

---

### 6. BitLinear Layers (`bitlinear_layers.py`)

**Added**: 2025-07-03 (v5fa62eb)

Extreme quantization with ternary weights (-1, 0, 1).

**Architecture**:

```mermaid
graph LR
    A[BitLinear] --> B[Weight Packing]
    A --> C[Metal Kernel]
    A --> D[Quantization]

    B --> B1[4 values per uint8<br/>2-bit representation]
    C --> C1[Custom matmul<br/>SIMD optimization]
    D --> D1[Ternary weights<br/>-1, 0, 1]

    style A fill:#e1f5ff
```

**Implementation**:
```python
class BitLinear(nn.Module):
    def __init__(self, in_features, out_features, invert_scale=False):
        # Packed weights: [out_features, (in_features + 3) // 4]
        # 4 ternary values per byte

    def __call__(self, x):
        # Custom Metal kernel for unpacking and matmul
        # Applies weight scale (multiply or divide mode)
```

**Metal Kernel**:
- Unpacks 2-bit weights to ternary values on-the-fly
- SIMD groups (32 threads) for parallel processing
- Scale application (multiply or divide mode)
- Batch-aware processing

**Conversion**:
```python
def bitnet_quantize(model):
    """Convert nn.Linear layers to BitLinear"""
```

---

### 7. Pipeline Support (`pipeline.py`)

**Added**: 2025-10-05 (vccbdc47)
**Enhanced**: 2025-11-07 (v6c1a459) - DWQ for very large models

Model parallelism for multi-GPU inference.

**PipelineMixin**:
```python
class PipelineMixin:
    """
    Layer distribution across ranks

    Rank ordering: Reverse (rank 0 = last layers)
    Communication: Hooks for inter-process messaging
    """

    def init_pipeline(self, rank, world_size):
        # Determine layer splits
        # Set up communication hooks
```

**Usage** (DeepSeek-V3):
```python
class DeepseekV3Model(PipelineMixin, nn.Module):
    def __init__(self, args):
        super().__init__()
        self.init_pipeline(rank, world_size)

        # Only instantiate layers for this rank
        self.layers = [
            DeepseekV3DecoderLayer(args)
            for i in self.layer_indices
        ]
```

---

## Model Architecture Families

### Transformer Architectures

#### Llama Family

**Core Architecture**: Decoder-only transformer with RoPE, RMSNorm, and SwiGLU

```mermaid
graph TD
    A[Llama Base] --> B[llama.py]
    A --> C[llama4.py]
    A --> D[llama4_text.py]

    B --> B1[RoPE<br/>RMSNorm<br/>SiLU]
    B --> B2[GQA/MQA<br/>Gated FFN]
    B --> B3[Sliding window<br/>option]

    C --> C1[Llama 4<br/>Latest features]
    D --> D1[Text-only<br/>variant]

    style A fill:#e1f5ff
    style B fill:#ffe1e1
```

**Files**:
- `llama.py` (2024-01-12) - Base implementation
- `llama4.py` (2025-04-05) - Llama 4
- `llama4_text.py` (2025-09-16) - Text-only Llama 4

**Architecture Details**:
- **Attention**: Multi-Query or Grouped-Query with RoPE
- **Normalization**: RMSNorm (pre-norm)
- **Activation**: SiLU (Swish)
- **Position**: RoPE (configurable base, scaling support)
- **MLP**: Gated FFN (gate_proj + up_proj + down_proj)

**Special Features**:
- Configurable attention types per layer (full/sliding)
- RotatingKVCache for sliding window attention
- Tie word embeddings option
- Attention/MLP bias configurability
- Support for all RoPE scaling methods

**Configuration Example**:
```python
ModelArgs(
    hidden_size=4096,
    num_hidden_layers=32,
    intermediate_size=11008,
    num_attention_heads=32,
    num_key_value_heads=8,  # GQA
    rms_norm_eps=1e-5,
    rope_theta=10000.0,
    rope_scaling={"type": "linear", "factor": 8.0},
    attention_bias=False,
    sliding_window=4096,  # optional
)
```

---

#### Gemma Family

**Evolution**: From standard transformer to hybrid SSM+Attention

```mermaid
graph LR
    A[Gemma Family] --> B[gemma.py<br/>2024-02-21]
    A --> C[gemma2.py<br/>2024-06-27]
    A --> D[gemma3_text.py<br/>2025-03-13]
    A --> E[gemma3.py<br/>2025-03-17]
    A --> F[gemma3n.py<br/>2025-06-30]

    B --> B1[Standard<br/>GELU<br/>Custom RMSNorm]
    C --> C1[Sliding window<br/>Soft-capping<br/>Pre/post norm]
    D --> D1[MH Latent Attn<br/>Query prescale<br/>Logit soft-cap]
    E --> E1[Router to<br/>text/vision]
    F --> F1[Griffin-based<br/>RG-LRU + Attn]

    style A fill:#e1f5ff
```

**gemma.py** (2024-02-21):
- Custom RMSNorm: `1.0 + weight * x_normed`
- Embedding scaling by sqrt(hidden_size)
- GELU activation
- Tied embeddings

**gemma2.py** (2024-06-27):
- Sliding window local attention (alternating)
- Pre-attention and post-attention RMSNorm
- Soft-capping for logits and attention scores
- Query pre-attention scalar

**gemma3_text.py** (2025-03-13):
- Multi-head latent attention
- Final logit soft-capping
- Enhanced stability

**gemma3n.py** (2025-06-30):
- Griffin-based hybrid (see Griffin section)
- Combines RG-LRU recurrent blocks with local attention

---

#### Qwen Family

**Comprehensive ecosystem with dense, MoE, and vision-language variants**

```mermaid
graph TD
    A[Qwen Family] --> B[Dense Models]
    A --> C[MoE Models]
    A --> D[Vision-Language]

    B --> B1[qwen.py<br/>2024-01-22]
    B --> B2[qwen2.py<br/>2024-02-05]
    B --> B3[qwen3.py<br/>2025-04-28]
    B --> B4[qwen3_next.py<br/>2025-09-13]

    C --> C1[qwen2_moe.py<br/>2024-04-02]
    C --> C2[qwen3_moe.py<br/>2025-04-28]
    C --> C3[qwen3_vl_moe.py<br/>2025-10-10]

    D --> D1[qwen2_vl.py<br/>2025-08-25]
    D --> D2[qwen3_vl.py<br/>2025-10-14]

    style A fill:#e1f5ff
    style B fill:#ffe1e1
    style C fill:#e1ffe1
    style D fill:#ffe1f5
```

**Key Characteristics**:
- **High rope_theta**: 1,000,000 (1M) default for long context
- **RoPE Scaling**: Extensive support for all scaling methods
- **GQA**: Grouped-Query Attention
- **Bias Patterns**: Q/K/V with bias, O without bias

**qwen3_next.py** Features:
- Gated-Delta fused kernel for efficiency
- Advanced optimization

---

#### Phi Family

**Microsoft's efficient small models**

```mermaid
graph TD
    A[Phi Family] --> B[phi2.py<br/>2024-01-12]
    A --> C[phi3.py<br/>2024-04-23]
    A --> D[phi3small.py<br/>2024-05-31]
    A --> E[phimoe.py<br/>2024-08-24]
    A --> F[phixtral.py<br/>2024-02-12]

    B --> B1[Standard<br/>transformer]
    C --> C1[SuScaledRoPE<br/>Partial RoPE<br/>Fused gate_up]
    D --> D1[Blocksparse MoE<br/>MuP scaling<br/>GeGLU]
    E --> E1[MoE variant]
    F --> F1[Phi+Mixtral<br/>hybrid]

    style A fill:#e1f5ff
```

**phi3.py** Features:
- **Partial RoPE**: `partial_rotary_factor < 1.0`
- **LongRoPE**: SuScaledRoPE for long context (up to 131K)
- **Fused Projections**: `gate_up_proj` for efficiency
- **RMSNorm**: Pre-norm architecture

**phi3small.py** Innovations:
- Blocksparse MoE with custom patterns
- MuP (Maximal Update Parameterization) for learning rate scaling
- GeGLU activation

---

#### GPT Family

**From classic transformers to modern MoE hybrid models**

```mermaid
graph TD
    A[GPT Family] --> B[gpt2.py<br/>2024-06-02]
    A --> C[gpt_bigcode.py<br/>2024-05-22]
    A --> D[gpt_neox.py<br/>2024-07-11]
    A --> E[gpt_oss.py<br/>2025-08-05]

    B --> B1[Learned pos emb<br/>LayerNorm<br/>GELU<br/>Classic arch]
    C --> C1[MQA<br/>Large context<br/>Code generation]
    D --> D1[Parallel attn+MLP<br/>RoPE<br/>RMS/LayerNorm]
    E --> E1[MoE Hybrid<br/>128 experts, top-4<br/>Sliding+Full window<br/>Attention sinks]

    style A fill:#e1f5ff
    style E fill:#ffe1e1
```

**gpt2.py** - Classic Architecture:
- **Position Encoding**: Learned absolute embeddings (wpe)
- **Normalization**: LayerNorm (pre-norm)
- **Activation**: GELU (approximate)
- **Attention**: Standard multi-head (no RoPE)
- **Unique**: Fused QKV projection (c_attn)

**gpt_neox.py** - Modern Variant:
- Parallel attention and MLP (single residual stream)
- RoPE positioning
- RMSNorm or LayerNorm option
- More efficient than sequential

**gpt_oss.py** - Advanced MoE Hybrid Architecture:

**File**: `gpt_oss.py` (2025-08-05)

**Model Type**: Community-driven MoE hybrid with innovative features

```mermaid
graph TB
    subgraph "GPT-OSS Architecture"
        A[Input Tokens] --> B[Embedding<br/>201K vocab]
        B --> C{Layer Type}

        C -->|Alternating| D[Sliding Window<br/>Attention]
        C -->|Alternating| E[Full<br/>Attention]

        D --> F[MoE MLP<br/>128 experts, top-4]
        E --> F

        F --> G[RMSNorm]
        G --> H[LM Head]
    end

    subgraph "Attention Mechanism"
        D --> D1[RotatingKVCache<br/>window=128]
        E --> E1[Standard KVCache]

        D1 --> D2[Attention Sinks<br/>Learned per head]
        E1 --> E2[GQA: 64 heads<br/>8 KV heads]
    end

    subgraph "MoE Layer"
        F --> F1[Router<br/>Linear 2880→128]
        F1 --> F2[Top-4 Selection<br/>Softmax weights]
        F2 --> F3[SwitchGLU<br/>Custom SwiGLU]
        F3 --> F4[Expert aggregation]
    end

    style A fill:#e1f5ff
    style F fill:#ffe1e1
    style D fill:#e1ffe1
    style E fill:#ffe1f5
```

**Key Architecture Details**:

1. **Hybrid Attention Pattern**:
   ```python
   layer_types = [
       "sliding_attention",  # Layer 0
       "full_attention",     # Layer 1
       "sliding_attention",  # Layer 2
       "full_attention",     # Layer 3
       # ... alternating for 36 layers
   ]
   ```

2. **Attention Configuration**:
   - **Heads**: 64 query heads, 8 KV heads (8:1 GQA ratio)
   - **Head Dimension**: 64
   - **Sliding Window**: 128 tokens
   - **RoPE**: Base theta 150,000 (high for better extrapolation)
   - **Attention Sinks**: Learnable per-head sinks for stability

3. **MoE Configuration**:
   - **Experts**: 128 local experts
   - **Top-K**: 4 experts per token
   - **Router**: Simple linear projection with bias
   - **Activation**: Custom SwiGLU with clipping and scaling

4. **Unique Features**:

**Attention Sinks**:
```python
class AttentionBlock(nn.Module):
    def __init__(self, config):
        # Learnable sinks for each attention head
        self.sinks = mx.zeros((config.num_attention_heads,))

    def __call__(self, x, mask, cache):
        # Sinks help maintain attention stability
        # over very long sequences
        v_hat = scaled_dot_product_attention(
            q, k, v, cache, self.sm_scale,
            mask=mask,
            sinks=self.sinks  # Per-head learned offsets
        )
```

**Custom SwiGLU with Clipping**:
```python
@mx.compile(shapeless=True)
def swiglu(x_linear, x_glu, alpha=1.702, limit=7.0):
    # Clamp inputs for numerical stability
    x_glu = mx.clip(x_glu, a_min=None, a_max=limit)
    x_linear = mx.clip(x_linear, a_min=-limit, a_max=limit)

    glu_scaled = alpha * x_glu
    sig = mx.sigmoid(glu_scaled)
    out_glu = x_glu * sig

    # Additional bias of 1 to linear component
    return out_glu * (x_linear + 1)
```

**Mixed Cache Strategy**:
```python
def make_cache(self):
    caches = []
    for layer_type in self.model.layer_types:
        if layer_type == "full_attention":
            caches.append(KVCache())  # Dynamic growth
        else:  # sliding_attention
            caches.append(
                RotatingKVCache(max_size=self.args.sliding_window)
            )
    return caches
```

**Configuration**:
```python
ModelArgs(
    model_type="gpt_oss",
    num_hidden_layers=36,
    num_local_experts=128,       # Large expert count
    num_experts_per_tok=4,       # Higher than typical top-2
    vocab_size=201088,           # Extended vocabulary
    hidden_size=2880,
    intermediate_size=2880,      # Same as hidden
    head_dim=64,
    num_attention_heads=64,
    num_key_value_heads=8,       # 8:1 GQA ratio
    sliding_window=128,          # Compact window
    rope_theta=150000,           # High theta
    rms_norm_eps=1e-05,
)
```

**Architectural Innovations**:

1. **Alternating Attention Windows**:
   - Sliding window layers: Local context (128 tokens)
   - Full attention layers: Global context
   - Pattern allows both efficiency and global reasoning

2. **High Expert Count with Top-4**:
   - 128 experts (vs typical 8-16)
   - Top-4 selection (vs typical top-2)
   - More specialized expert capacity

3. **Attention Sinks**:
   - Per-head learnable parameters
   - Helps maintain attention distribution
   - Improves stability on long sequences

4. **Compact Intermediate Size**:
   - `intermediate_size == hidden_size`
   - All capacity in expert routing, not expansion
   - Different from typical 4x expansion

**Forward Pass Flow**:

```mermaid
sequenceDiagram
    participant Input
    participant Embedding
    participant Layer0 as Layer 0 (Sliding)
    participant Layer1 as Layer 1 (Full)
    participant MoE
    participant Output

    Input->>Embedding: Token IDs [B, L]
    Embedding->>Layer0: Embeddings [B, L, 2880]

    Note over Layer0: Sliding Window Attn<br/>RotatingKVCache(128)
    Layer0->>Layer0: RMSNorm
    Layer0->>Layer0: Attention + RoPE
    Layer0->>Layer0: Residual
    Layer0->>MoE: [B, L, 2880]

    Note over MoE: 128 Experts, Top-4
    MoE->>MoE: Router: score all experts
    MoE->>MoE: Select top-4 indices
    MoE->>MoE: Softmax weights
    MoE->>MoE: SwitchGLU per expert
    MoE->>MoE: Weighted sum
    MoE->>Layer0: [B, L, 2880]

    Layer0->>Layer0: Residual
    Layer0->>Layer1: [B, L, 2880]

    Note over Layer1: Full Attention<br/>Standard KVCache
    Layer1->>Layer1: Similar flow...

    Layer1->>Output: Final RMSNorm
    Output->>Output: LM Head [B, L, 201K]
```

**Memory & Performance**:

| Aspect | Value | Notes |
|--------|-------|-------|
| Parameters | ~21B (estimated) | 36 layers × 128 experts |
| Active params/token | ~2.5B | 4 experts per token |
| KV cache (sliding) | 128 × 8 × 64 = 65K per layer | Compact |
| KV cache (full) | Grows with sequence | Dynamic |
| Vocab size | 201,088 | Extended tokenizer |

**Quantization Strategy**:
```python
@property
def quant_predicate(self):
    def predicate(path, _):
        if path.endswith("router"):
            # Use 8-bit for router (critical for MoE)
            return {"group_size": 64, "bits": 8}
        # 4-bit for everything else
        return True
    return predicate
```

**Use Cases**:
- Long-context understanding (hybrid windows)
- Efficient inference (sliding window + MoE)
- Code generation (large vocab, specialized experts)
- Community models requiring flexibility

---

#### Cohere

**Command models with advanced features**

```mermaid
graph LR
    A[Cohere] --> B[cohere.py<br/>2024-03-13]
    A --> C[cohere2.py<br/>2024-12-16]

    B --> B1[Parallel attn+FFN<br/>QK normalization<br/>Logit scaling]
    B --> B2[High rope_theta<br/>8M default]

    C --> C1[Command R<br/>updates]

    style A fill:#e1f5ff
```

**Key Features**:
- **Parallel Architecture**: Single residual stream for attention + FFN
- **QK Normalization**: LayerNorm2D for query/key
- **Logit Scaling**: Output scaling for stability
- **High rope_theta**: 8,000,000 (8M) for very long context
- **Traditional RoPE**: `traditional=True` flag

---

#### DeepSeek Family

**Innovations in efficiency and scale**

```mermaid
graph TD
    A[DeepSeek] --> B[deepseek.py<br/>2024-08-17]
    A --> C[deepseek_v2.py<br/>2024-07-18]
    A --> D[deepseek_v3.py<br/>2025-01-09]

    B --> B1[Standard<br/>transformer]

    C --> C1[MLA<br/>Multi-Head Latent<br/>Attention]
    C --> C2[MoE<br/>Shared+Routed<br/>Experts]
    C --> C3[YarnRoPE<br/>Long context]

    D --> D1[Pipeline<br/>parallelism]
    D --> D2[Enhanced<br/>MLA+MoE]

    style A fill:#e1f5ff
    style C fill:#ffe1e1
```

**deepseek_v2.py** - Revolutionary Architecture:

**Multi-Head Latent Attention (MLA)**:
```python
# Low-rank KV compression
kv_a_proj_with_mqa: [hidden_size, kv_lora_rank + qk_rope_head_dim]
kv_b_proj: [num_heads, kv_lora_rank, head_dim]

# Low-rank Q projection
q_a_proj: [hidden_size, q_lora_rank]
q_b_proj: [num_heads, q_lora_rank, head_dim]

# Split: RoPE and non-RoPE components
qk_rope_head_dim: Dimensions for RoPE
qk_nope_head_dim: Dimensions without RoPE
```

**Benefits**:
- Massive KV cache reduction (8-32x compression)
- Maintains model quality
- Enables longer context at same memory

**MoE Architecture**:
- Shared experts (always active)
- Routed experts (top-K selection)
- Group-limited greedy routing
- Routed scaling factor

**deepseek_v3.py** Enhancements:
- Pipeline parallelism via PipelineMixin
- Enhanced MLA formulation
- Improved expert routing

---

### Mixture of Experts (MoE) Architectures

```mermaid
graph TD
    A[MoE Models] --> B[Sparse MoE]
    A --> C[Dense+Sparse Hybrid]
    A --> D[Fine-grained MoE]

    B --> B1[Mixtral<br/>8 experts, top-2]
    B --> B2[Qwen MoE<br/>Multiple variants]
    B --> B3[Phi MoE<br/>Blocksparse]

    C --> C1[DeepSeek V2/V3<br/>Shared+Routed]
    C --> C2[Jamba<br/>MoE+SSM]

    D --> D1[DBRX<br/>16 experts, top-4]
    D --> D2[Granite MoE Hybrid<br/>Advanced routing]

    style A fill:#e1f5ff
    style B fill:#ffe1e1
    style C fill:#e1ffe1
    style D fill:#ffe1f5
```

#### Mixtral

**File**: `mixtral.py` (2024-01-15)

**Architecture**:
- **Base**: Llama-like with RoPE, RMSNorm, SiLU
- **MoE Layer**: `MixtralSparseMoeBlock`
  - 8 experts (SwitchGLU)
  - Top-2 selection
  - Softmax-based gating
  - Expert consolidation in `sanitize()`

**Code Structure**:
```python
class MixtralSparseMoeBlock(nn.Module):
    def __init__(self, args):
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = SwitchGLU(
            hidden_size, intermediate_size, num_experts
        )

    def __call__(self, x):
        gates = self.gate(x)  # [batch, seq, num_experts]
        k = 2  # top-k
        inds = stop_gradient(argpartition(-gates, kth=k-1, axis=-1)[..., :k])
        scores = softmax(take_along_axis(gates, inds, axis=-1), axis=-1)

        return self.experts(x, inds, scores)
```

---

#### DBRX

**File**: `dbrx.py` (2024-03-28)

**Fine-grained MoE**:
- 16 experts
- Top-4 selection
- More granular expert specialization
- GLU variants in experts

---

#### OLMoE

**File**: `olmoe.py` (2025-03-05)

Allen AI's MoE architecture with custom routing.

---

#### Granite MoE Hybrid

**File**: `granitemoehybrid.py` (2025-09-10)

**Advanced Features**:
- Hybrid dense/MoE layers
- Sophisticated routing mechanisms
- IBM Research innovations

---

### State Space Model (SSM) Architectures

```mermaid
graph TD
    A[SSM Models] --> B[Pure SSM]
    A --> C[Hybrid SSM+Attention]

    B --> B1[Mamba<br/>Selective SSM]
    B --> B2[Mamba2<br/>SSD]

    C --> C1[Jamba<br/>Mamba+Attn+MoE]
    C --> C2[Griffin<br/>RG-LRU+LocalAttn]
    C --> C3[Falcon-H1<br/>Hybrid]

    style A fill:#e1f5ff
    style B fill:#ffe1e1
    style C fill:#e1ffe1
```

#### Mamba

**File**: `mamba.py` (2024-09-28)

**Selective State Space Model**:

```python
class MambaBlock(nn.Module):
    """
    Selective SSM with data-dependent parameters

    Components:
    - Conv1d: Temporal mixing
    - Selective scan: dt, B, C parameters
    - State space: A (state transition), D (skip)
    """

    def __init__(self, args):
        self.in_proj = nn.Linear(d_model, 2 * d_inner)
        self.conv1d = nn.Conv1d(d_inner, d_inner,
                                kernel_size=conv_kernel,
                                groups=d_inner)

        # SSM parameters
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * state_size)
        self.dt_proj = nn.Linear(dt_rank, d_inner)

        # State space
        self.A_log = mx.zeros((d_inner, state_size))
        self.D = mx.ones((d_inner,))

        # Optional normalization
        if use_bcdt_rms:
            self.dt_layernorm = RMSNorm(dt_rank)
            self.b_layernorm = RMSNorm(state_size)
            self.c_layernorm = RMSNorm(state_size)
```

**Forward Pass**:
```python
def __call__(self, x, cache=None):
    # Project to 2x for gating
    z, x = self.in_proj(x).split(indices_or_sections=2, axis=-1)

    # Conv1d temporal mixing
    x = self.conv1d(x, cache=cache)
    x = silu(x)

    # Compute dt, B, C
    dt, B, C = self.x_proj(x).split([dt_rank, state_size, state_size], axis=-1)
    dt = self.dt_proj(dt)
    dt = compute_dt(dt, dt_bias, time_step_limit)

    # Selective SSM
    A = -exp(self.A_log)
    y = ssm_update(x, dt, A, B, C, D=self.D, cache=cache)

    # Gate and output
    y = y * silu(z)
    return self.out_proj(y)
```

**Key Features**:
- Data-dependent parameters (dt, B, C)
- Efficient sequence modeling without attention
- MambaCache for conv and state
- Softplus on delta for stability

---

#### Mamba2

**File**: `mamba2.py` (2025-09-17)

**Structured State Space Duality (SSD)**:

```python
class Mamba2Block(nn.Module):
    """
    SSD: Attention-like formulation of SSM

    Advantages:
    - Multi-head SSM (parallel heads)
    - Custom Metal kernel for inference
    - Chunked processing for prefill
    """

    def __init__(self, args):
        # Multi-head setup
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.n_groups = n_groups  # for grouped SSM

        # Projections
        self.in_proj = nn.Linear(d_model, 2 * d_inner + 2 * n_groups * d_state + num_heads)
        self.conv1d = nn.Conv1d(...)

        # SSM parameters
        self.A_log = mx.zeros((num_heads,))
        self.D = mx.ones((num_heads,))
        self.dt_bias = mx.zeros((num_heads,))

        # Gated normalization
        self.norm = MambaRMSNormGated(d_inner)
```

**Chunked Processing**:
```python
def __call__(self, x, cache=None):
    # ... projections and conv ...

    if seq_len == 1:  # Inference
        # Use custom Metal kernel
        y = ssm_update_kernel(x, dt, A, B, C, D, cache)
    else:  # Prefill
        # Use attention-like chunked processing
        y, state = ssm_attn(x, dt, A, B, C, D,
                           dt_bias=self.dt_bias,
                           step=256,  # chunk size
                           mask=mask)

    # Gated normalization
    return self.norm(y, gate)
```

**Advantages over Mamba**:
- Faster inference via Metal kernel
- Better parallelization (multi-head)
- Maintains SSM efficiency

---

#### Jamba (Mamba + Attention + MoE)

**File**: `jamba.py` (2025-10-14)

**Hybrid Architecture**:

```mermaid
graph LR
    A[Jamba Layer] --> B{Layer Type}
    B --> C[Mamba Layer]
    B --> D[Attention Layer]

    C --> C1[MambaMixer]
    C --> C2[Optional MoE]

    D --> D1[Standard Attn]
    D --> D2[Optional MoE]

    style A fill:#e1f5ff
    style C fill:#ffe1e1
    style D fill:#e1ffe1
```

**Configuration**:
```python
ModelArgs(
    # Layer pattern
    attn_layer_period=8,      # Attention every 8 layers
    expert_layer_period=2,     # MoE every 2 layers

    # Mamba config
    mamba_d_state=16,
    mamba_d_conv=4,
    mamba_expand=2,

    # MoE config
    num_experts=16,
    num_experts_per_tok=2,
)
```

**Layer Selection**:
```python
def __init__(self, layer_idx, args):
    is_attn = (layer_idx - args.attn_layer_offset) % args.attn_layer_period == 0
    is_expert = layer_idx % args.expert_layer_period == 0

    if is_attn:
        self.self_attn = JambaAttention(args)
    else:
        self.mamba = JambaMambaMixer(args)

    if is_expert:
        self.moe = JambaSparseMoeBlock(args)
    else:
        self.feed_forward = JambaMLP(args)
```

**Key Insight**: Mamba provides positional information, so attention layers don't need RoPE!

**Cache Management**:
```python
def make_cache(self):
    """Mixed cache for different layer types"""
    return [
        MambaCache() if isinstance(layer.mamba) else KVCache()
        for layer in self.layers
    ]
```

---

#### Griffin (RecurrentGemma)

**File**: `recurrent_gemma.py` (2024-07-07)

**RG-LRU: Real-Gated Linear Recurrent Unit**

```mermaid
graph LR
    A[Griffin Layer] --> B{Block Type}
    B --> C[RecurrentBlock<br/>RG-LRU]
    B --> D[LocalAttentionBlock<br/>Sliding Window]

    C --> C1[Conv1d<br/>Temporal]
    C --> C2[Block-diagonal<br/>gating]
    C --> C3[RNN scan]

    D --> D1[RotatingKVCache<br/>Fixed window]
    D --> D2[Partial RoPE<br/>head_dim/2]

    style A fill:#e1f5ff
    style C fill:#ffe1e1
    style D fill:#e1ffe1
```

**RG-LRU Implementation**:
```python
class RGLRU(nn.Module):
    """
    Real-Gated Linear Recurrent Unit

    Key features:
    - Block-diagonal state transitions
    - Learned gates for selectivity
    - Efficient RNN scan
    """

    def __call__(self, x, cache=None):
        # Conv1d temporal mixing
        y = self.conv_1d(x, cache=cache)
        y = mx.reshape(y, (*x.shape[:-1], -1))

        # Compute gates
        y, gate = mx.split(y, 2, axis=-1)
        gate = mx.sigmoid(gate)

        if cache is None:  # Prefill
            # RNN scan with block-diagonal A
            A = -mx.exp(self.recurrent_param * self.recurrent_scale)
            # ... scan implementation ...
        else:  # Inference
            # Single-step update
            # ...

        return gate * y
```

**Advantages**:
- Simpler than Mamba (no selective mechanism)
- Efficient RNN formulation
- Good with local attention

---

### Specialized Architectures

#### BitNet 1.58

**File**: `bitnet.py` (2025-07-03)

**Extreme Quantization**:

```mermaid
graph TD
    A[BitNet] --> B[Ternary Weights]
    A --> C[Custom Kernel]
    A --> D[Sub-layer Norm]

    B --> B1[-1, 0, 1<br/>2-bit packed]
    C --> C1[Metal matmul<br/>SIMD optimized]
    D --> D1[attn_sub_norm<br/>ffn_sub_norm]

    style A fill:#e1f5ff
```

**Architecture**:
- Based on Llama structure
- All linear layers → BitLinear
- **Activation**: ReLU² (squared ReLU) instead of SiLU
- **Normalization**: Additional sub-layer norms after projections

**Memory Savings**:
- Standard FP16: 16 bits per weight
- BitNet: 2 bits per weight (packed)
- **Compression**: 8x smaller models

**Performance**:
- Custom Metal kernel competitive with FP16
- Slight accuracy trade-off for massive size reduction

---

#### OpenELM

**File**: `openelm.py` (2024-04-26)

**Layer-wise Scaling**:

```python
ModelArgs(
    num_attention_heads=[8, 12, 16, 20, ...],  # Varies per layer
    intermediate_size=[2048, 3072, 4096, ...],  # Varies per layer
)
```

**Motivation**: Different layers need different capacities

---

#### StableLM

**File**: `stablelm_epoch.py` (2024-01-26)

**Features**:
- Partial rotary embeddings
- Parallel attention + MLP (GPT-J style)

---

#### Cohere with QK Normalization

**LayerNorm2D** for query/key:
```python
class LayerNorm2D(nn.Module):
    """2D normalization for multi-head attention"""

    def __call__(self, x):
        # x: [batch, seq, n_heads, head_dim]
        # Normalize across head_dim for each head independently
        return layer_norm(x, weight, bias, eps, axis=-1)
```

Stabilizes attention, especially important for long context.

---

## Feature Matrix

### Attention Mechanisms

| Model | Attention Type | KV Heads | Position Encoding | Special Features |
|-------|----------------|----------|-------------------|------------------|
| Llama | GQA/MQA | Configurable | RoPE | Sliding window option |
| Gemma | MQA | 1 or config | RoPE | - |
| Gemma2 | GQA | Config | RoPE | Sliding window, soft-capping |
| Gemma3 | MH Latent | Config | RoPE | Query pre-scale, logit soft-cap |
| Qwen2/3 | GQA | Config | RoPE (1M theta) | High rope_theta |
| Phi-3 | GQA | Config | SuScaledRoPE | Partial RoPE, LongRoPE |
| GPT-2 | MHA | None (all heads) | Learned Absolute | Classic architecture |
| Cohere | GQA | Config | RoPE (8M theta) | QK LayerNorm2D, parallel arch |
| DeepSeek-V2 | MLA | Compressed | YarnRoPE | Low-rank KV compression |
| Mixtral | GQA | Config | RoPE | Sparse MoE |
| DBRX | GQA | Config | RoPE | Fine-grained MoE |
| Jamba | MQA/GQA | Config | None | Mamba provides position |
| Griffin | - | - | Partial RoPE (local attn) | RG-LRU recurrent |
| Mamba | - | - | - | Pure SSM |
| Mamba2 | - | - | - | Multi-head SSM |

### Normalization Methods

| Model | Pre-norm | Post-norm | Type | Special |
|-------|----------|-----------|------|---------|
| Llama | ✓ | - | RMSNorm | - |
| Gemma | ✓ | - | Custom RMSNorm | 1.0 + weight formula |
| Gemma2 | ✓ | ✓ | RMSNorm | Pre and post attention |
| GPT-2 | ✓ | - | LayerNorm | - |
| Cohere | ✓ | - | LayerNorm | Optional bias, QK LayerNorm2D |
| DeepSeek-V2 | ✓ | - | RMSNorm | On compressed representations |
| BitNet | ✓ | ✓ | RMSNorm | Sub-layer norms |
| Mamba | ✓ | - | RMSNorm | Optional bcdt_rms |
| Mamba2 | ✓ | - | MambaRMSNormGated | Gated variant |

### Activation Functions

| Model | MLP Activation | Gating | Type |
|-------|----------------|--------|------|
| Llama | SiLU | ✓ | Gated FFN |
| Gemma | GELU | ✓ | Gated FFN |
| Qwen | SiLU | ✓ | Gated FFN |
| Phi-3 | SiLU | ✓ | Gated FFN (fused) |
| Phi-3 Small | GeGLU | ✓ | GeGLU variant |
| GPT-2 | GELU | - | Standard FFN |
| Cohere | SiLU | ✓ | Gated FFN |
| BitNet | ReLU² | ✓ | Gated FFN |
| Mamba | SiLU | ✓ | Gating in SSM |
| Griffin | GELU | ✓ | Gated FFN |

### MoE Configurations

| Model | Experts | Top-K | Routing | Special Features |
|-------|---------|-------|---------|------------------|
| Mixtral | 8 | 2 | Softmax | SwitchGLU |
| Qwen2-MoE | Varies | Varies | Softmax | - |
| Phi-3-MoE | Varies | Varies | Softmax | Blocksparse |
| DBRX | 16 | 4 | Softmax | Fine-grained |
| DeepSeek-V2 | Shared+Routed | Config | Group-limited greedy | Hybrid dense/sparse |
| Jamba | 16 | 2 | Softmax | Per-layer MoE option |
| OLMoE | Varies | Varies | Custom | Allen AI routing |
| Granite MoE Hybrid | Varies | Varies | Advanced | Sophisticated routing |

### Cache Support

| Model | Cache Type | Special Features |
|-------|------------|------------------|
| Llama | KVCache, RotatingKVCache | Sliding window |
| All Transformers | KVCache, QuantizedKVCache | 4/8-bit quantization |
| Mamba | MambaCache | Conv + state |
| Mamba2 | MambaCache | Metal kernel |
| Jamba | KVCache + MambaCache | Mixed per layer |
| Griffin | RotatingKVCache + MambaCache | Local attention |
| Batch Models | BatchKVCache | Left-padded batches |

### Quantization Support

| Model | Weight Quant | KV Quant | Special |
|-------|--------------|----------|---------|
| All Models | ✓ (via MLX) | ✓ (4/8-bit) | Standard |
| BitNet | ✓ (Ternary) | ✓ | Custom 1.58-bit |
| MoE Models | ✓ (QuantizedSwitchLinear) | ✓ | Expert quantization |

### Long Context Support

| Model | Max Context | Method | Features |
|-------|-------------|--------|----------|
| Phi-3 | 131K | SuScaledRoPE | Long/short factors |
| Qwen | Very long | RoPE (1M theta) | High base frequency |
| Cohere | Very long | RoPE (8M theta) | Extremely high base |
| DeepSeek-V2 | Long | YarnRoPE | NTK-aware |
| Llama3 | Long | Llama3RoPE | Wavelength interpolation |
| Gemma2 | Long | Sliding window | Local attention |
| LongCat Flash | Long | Custom | Specialized |

---

## Architecture Relationships

### Inheritance Hierarchy

```mermaid
graph TD
    A[nn.Module] --> B[BaseModelArgs]

    B --> C[Llama Family]
    B --> D[Gemma Family]
    B --> E[Qwen Family]
    B --> F[GPT Family]
    B --> G[MoE Models]
    B --> H[SSM Models]

    C --> C1[Llama]
    C --> C2[Llama4]
    C --> C3[Many others<br/>Llama-based]

    D --> D1[Gemma]
    D --> D2[Gemma2]
    D --> D3[Gemma3]
    D --> D4[Gemma3n<br/>Griffin]

    E --> E1[Qwen]
    E --> E2[Qwen2]
    E --> E3[Qwen3]
    E --> E4[Qwen MoE variants]

    F --> F1[GPT-2]
    F --> F2[GPT-BigCode]
    F --> F3[GPT-NeoX]

    G --> G1[Mixtral]
    G --> G2[DeepSeek-V2/V3]
    G --> G3[DBRX]
    G --> G4[Jamba]

    H --> H1[Mamba]
    H --> H2[Mamba2]
    H --> H3[Jamba<br/>hybrid]
    H --> H4[Griffin<br/>hybrid]

    style A fill:#e1f5ff
    style B fill:#ffe1e1
    style G fill:#e1ffe1
    style H fill:#ffe1f5
```

### Component Reuse

```mermaid
graph LR
    A[Infrastructure] --> B[base.py]
    A --> C[cache.py]
    A --> D[rope_utils.py]
    A --> E[switch_layers.py]
    A --> F[ssm.py]
    A --> G[bitlinear_layers.py]
    A --> H[pipeline.py]

    B --> B1[All models]
    C --> C1[All transformers]
    C --> C2[SSM models]
    D --> D1[Most transformers]
    E --> E1[All MoE models]
    F --> F1[Mamba]
    F --> F2[Mamba2]
    F --> F3[Jamba]
    G --> G1[BitNet]
    H --> H1[DeepSeek-V3]
    H --> H2[Large models]

    style A fill:#e1f5ff
```

### Architectural Influences

```mermaid
graph TD
    A[GPT-2<br/>2024-06-02] --> B[GPT Family]

    C[Llama<br/>2024-01-12] --> D[Most Modern<br/>Transformers]

    D --> E[Mixtral<br/>2024-01-15]
    D --> F[Qwen Family]
    D --> G[Phi Family]
    D --> H[Gemma Family]

    E --> I[DBRX<br/>Fine-grained MoE]
    E --> J[DeepSeek-V2<br/>MLA + MoE]

    K[Mamba<br/>2024-09-28] --> L[Mamba2<br/>2025-09-17]
    K --> M[Jamba<br/>2025-10-14]

    N[Gemma<br/>2024-02-21] --> O[Gemma2<br/>2024-06-27]
    O --> P[Griffin<br/>2024-07-07]
    P --> Q[Gemma3n<br/>2025-06-30]

    style A fill:#ffe1e1
    style C fill:#e1f5ff
    style K fill:#ffe1f5
    style N fill:#e1ffe1
```

---

## Technical Deep Dives

### 1. Multi-Head Latent Attention (MLA)

**Used in**: DeepSeek-V2/V3, Gemma3

**Problem**: KV cache grows linearly with sequence length and number of heads, limiting long context.

**Solution**: Low-rank compression of K and V representations.

#### Standard Attention

```python
Q = x @ W_q  # [batch, seq, num_heads * head_dim]
K = x @ W_k  # [batch, seq, num_heads * head_dim]
V = x @ W_v  # [batch, seq, num_heads * head_dim]

# Cache grows: [batch, seq, num_heads, head_dim]
```

#### MLA Approach

```python
# Compress to low-rank
kv_compressed = x @ W_kv_a  # [batch, seq, kv_lora_rank]

# Cache compressed representation (much smaller!)
# [batch, seq, kv_lora_rank] instead of [batch, seq, num_heads * head_dim]

# Expand per-head at computation time
K = kv_compressed @ W_k_b  # [batch, seq, num_heads, head_dim]
V = kv_compressed @ W_v_b  # [batch, seq, num_heads, head_dim]
```

**Compression Ratio**:
- Standard: `num_heads * head_dim` (e.g., 32 * 128 = 4096)
- MLA: `kv_lora_rank` (e.g., 512)
- **Savings**: 8x reduction

**Additional Complexity**: RoPE and non-RoPE split
```python
# DeepSeek-V2
kv_a_proj_with_mqa: [hidden_size, kv_lora_rank + qk_rope_head_dim]

# Split output
compressed = kv_a_proj_with_mqa(x)
kv_compressed = compressed[..., :kv_lora_rank]
rope_component = compressed[..., kv_lora_rank:]

# RoPE only on rope_component
```

---

### 2. Selective State Space Models (Mamba)

**Problem**: Standard SSMs have fixed dynamics (time-invariant), limiting expressiveness.

**Solution**: Make A, B, C data-dependent (selective).

#### Standard SSM (S4)

```python
# Fixed parameters
A = constant  # State transition
B = constant  # Input projection
C = constant  # Output projection

# Recurrence
h[t] = A @ h[t-1] + B @ x[t]
y[t] = C @ h[t]
```

#### Selective SSM (Mamba)

```python
# Data-dependent parameters
dt, B, C = compute_from_input(x)  # Functions of x!

# Recurrence with selectivity
h[t] = exp(dt * A) @ h[t-1] + (dt * B) @ x[t]
y[t] = C @ h[t]
```

**Benefits**:
- Context-aware dynamics
- Better long-range dependencies
- No attention needed

**Implementation**:
```python
class MambaBlock(nn.Module):
    def __call__(self, x):
        # Project input
        x_proj = self.x_proj(x)
        dt, B, C = split(x_proj)

        # Compute delta
        dt = softplus(self.dt_proj(dt))

        # Fixed state transition
        A = -exp(self.A_log)

        # Selective scan
        y = ssm_update(x, dt, A, B, C, D=self.D)
        return y
```

---

### 3. Structured State Space Duality (SSD - Mamba2)

**Insight**: SSMs can be formulated like attention!

**Standard Attention**:
```python
# Compute attention weights
QK = Q @ K.T
weights = softmax(QK / sqrt(d))
output = weights @ V
```

**SSD Formulation**:
```python
# SSM as attention
# Compute "attention weights" from SSM parameters
ssm_weights = compute_ssm_attention(dt, A, B)
output = ssm_weights @ (C * V)
```

**Advantages**:
- Can use chunked processing (like attention)
- Hardware-friendly (Metal kernels)
- Multi-head formulation

**Chunked Processing**:
```python
def ssm_attn(x, dt, A, B, C, step=256):
    chunks = split_into_chunks(x, step)
    outputs = []
    state = initial_state

    for chunk in chunks:
        # Process chunk with current state
        chunk_output, state = process_chunk(chunk, dt, A, B, C, state)
        outputs.append(chunk_output)

    return concat(outputs)
```

---

### 4. Hybrid Architectures

**Motivation**: Combine strengths of attention and SSMs/RNNs.

#### Jamba: Mamba + Attention + MoE

```python
layers = []
for i in range(num_layers):
    if i % attn_layer_period == 0:
        layer = AttentionLayer()
    else:
        layer = MambaLayer()

    if i % expert_layer_period == 0:
        ffn = MoELayer()
    else:
        ffn = MLPLayer()

    layers.append((layer, ffn))
```

**Synergy**:
- Mamba: Efficient sequential processing, provides position info
- Attention: Global context, precise token interactions
- MoE: Increased capacity without proportional compute

#### Griffin: RG-LRU + Local Attention

```python
layers = []
for i in range(num_layers):
    if block_types[i] == "recurrent":
        layer = RGLRUBlock()  # RNN-like
    else:
        layer = LocalAttentionBlock()  # Sliding window
    layers.append(layer)
```

**Synergy**:
- RG-LRU: Efficient, captures sequential patterns
- Local Attention: Precise local interactions
- Together: Sublinear in sequence length

---

### 5. Extreme Quantization (BitNet)

**1.58-bit Quantization**: Not 1-bit (binary), not 2-bit (quaternary), but ternary!

**Weight Values**: {-1, 0, 1}

**Why 1.58 bits?**
```
Entropy = -sum(p_i * log2(p_i))
For uniform {-1, 0, 1}: p = 1/3 each
Entropy = -3 * (1/3 * log2(1/3)) = log2(3) ≈ 1.58 bits
```

**Packing**:
```python
# 2 bits per weight to encode 3 values
# Use 2 bits: 00 = -1, 01 = 0, 10 = 1, 11 = unused
# Pack 4 weights per byte

weights = [-1, 0, 1, -1]  # Example
packed = (0b00 << 6) | (0b01 << 4) | (0b10 << 2) | (0b00)
# packed = 0b00011000 = 0x18
```

**Metal Kernel**:
```c++
// Unpack on-the-fly during matmul
uint8_t packed = weights[i/4];
int shift = (i % 4) * 2;
int code = (packed >> shift) & 0b11;

float weight;
switch(code) {
    case 0b00: weight = -scale; break;  // -1
    case 0b01: weight = 0.0; break;     // 0
    case 0b10: weight = scale; break;   // 1
}

// Continue matmul...
```

**Trade-offs**:
- **Storage**: 8x reduction vs FP16
- **Speed**: Custom kernel competitive
- **Accuracy**: Slight degradation (1-3% typically)
- **Training**: Requires special techniques (STE, scaled init)

---

### 6. Pipeline Parallelism

**Problem**: Very large models don't fit on single GPU.

**Solution**: Split layers across GPUs, pipeline execution.

#### Layer Distribution

```python
class PipelineMixin:
    def init_pipeline(self, rank, world_size):
        total_layers = self.num_layers
        layers_per_rank = total_layers // world_size

        # Reverse ordering: rank 0 = last layers
        start_layer = (world_size - rank - 1) * layers_per_rank
        end_layer = start_layer + layers_per_rank

        self.layer_indices = range(start_layer, end_layer)
```

**Why Reverse Ordering?**
- Rank 0 typically has more memory (hosts embeddings, etc.)
- Last layers often smaller (no subsequent cache growth)

#### Communication Pattern

```
Rank 2: [Embedding] -> [Layers 0-10] -> send to Rank 1
Rank 1: receive -> [Layers 11-21] -> send to Rank 0
Rank 0: receive -> [Layers 22-32] -> [LM Head] -> output
```

**Microbatching** (future enhancement):
```python
# Process multiple micro-batches in pipeline
for micro_batch in split_batch(batch):
    # Each rank processes while others work on different micro-batches
    # Increases GPU utilization
```

---

### 7. RoPE Scaling Methods

**Problem**: RoPE trained on max_len=2K struggles with 128K context.

**Naive Scaling**: Just interpolate positions
```python
# Original: pos in [0, 2048]
# Want: pos in [0, 131072]
# Scale: pos_scaled = pos * (2048 / 131072)
```
**Problem**: All frequencies scaled equally, distorts patterns.

#### Llama3RoPE: Wavelength-based

**Insight**: Different frequencies represent different scales of patterns.

```python
def llama3_scaling(freq, original_max, new_max):
    wavelen = 2 * pi / freq

    if wavelen < low_freq_wavelen:
        # High frequency: keep original (local patterns)
        return 1.0
    elif wavelen > high_freq_wavelen:
        # Low frequency: scale fully (long-range)
        return original_max / new_max
    else:
        # Middle: smooth interpolation
        smooth = (wavelen - low_freq_wavelen) / (high_freq_wavelen - low_freq_wavelen)
        return 1.0 + smooth * (original_max / new_max - 1.0)
```

#### YarnRoPE: NTK-aware

**Neural Tangent Kernel insight**: Frequency scaling affects model behavior.

```python
def yarn_scaling(dims, original_max, new_max):
    # Compute NTK-aware scaling
    scale = new_max / original_max
    alpha = compute_alpha(scale)  # NTK formula

    # Beta fast/slow for different dimensions
    for d in range(dims):
        if d < dims * beta_fast:
            freq[d] *= alpha ** (d / (dims * beta_fast))
        else:
            freq[d] *= alpha

    # mscale: Attention magnitude correction
    if mscale:
        attn_scale = compute_mscale(scale)
```

#### SuScaledRoPE (LongRoPE): Dual scaling

**Insight**: Different scaling for different context regions.

```python
def suscaled_rope(pos, original_max):
    if pos < original_max:
        # Short context: minimal scaling
        factor = short_factor
    else:
        # Long context: aggressive scaling
        factor = long_factor

    # Smooth interpolation between regions
    rope_freq = base_freq * interpolate(factor, pos, original_max)
```

---

### 8. Attention Mechanisms in Detail

MLX-LM implements several attention variants, each with different compute/memory trade-offs.

#### Multi-Head Attention (MHA)

**Standard attention** where each head has independent Q, K, V parameters.

```mermaid
graph TB
    subgraph "Multi-Head Attention (MHA)"
        X[Input<br/>B × L × D] --> QProj[Q Projection<br/>D → n_heads × head_dim]
        X --> KProj[K Projection<br/>D → n_heads × head_dim]
        X --> VProj[V Projection<br/>D → n_heads × head_dim]

        QProj --> Q[Q: B × L × n_heads × head_dim]
        KProj --> K[K: B × L × n_heads × head_dim]
        VProj --> V[V: B × L × n_heads × head_dim]

        Q --> RoPE1[RoPE]
        K --> RoPE2[RoPE]
        RoPE1 --> Q2[Q rotated]
        RoPE2 --> K2[K rotated]

        Q2 --> Attn[Attention<br/>softmax QK^T / √d × V]
        K2 --> Attn
        V --> Attn

        Attn --> Out[Output<br/>B × L × n_heads × head_dim]
        Out --> Concat[Concat heads<br/>B × L × D]
        Concat --> OProj[O Projection<br/>D → D]
        OProj --> Result[Result<br/>B × L × D]
    end

    style X fill:#e1f5ff
    style Result fill:#e1ffe1
```

**Parameters**:
```python
# GPT-2 style: all heads independent
num_attention_heads = 32
num_key_value_heads = 32  # Same as attention heads
head_dim = hidden_size // num_attention_heads

# Total parameters
q_params = hidden_size * (num_attention_heads * head_dim)
k_params = hidden_size * (num_attention_heads * head_dim)
v_params = hidden_size * (num_attention_heads * head_dim)
o_params = (num_attention_heads * head_dim) * hidden_size

total = q_params + k_params + v_params + o_params
# = 4 * hidden_size^2
```

**Cache Size**: `[batch, seq_len, num_attention_heads, head_dim]` for both K and V

---

#### Multi-Query Attention (MQA)

**Single K/V set** shared across all query heads.

```mermaid
graph TB
    subgraph "Multi-Query Attention (MQA)"
        X[Input<br/>B × L × D] --> QProj[Q Projection<br/>D → n_heads × head_dim]
        X --> KProj[K Projection<br/>D → 1 × head_dim]
        X --> VProj[V Projection<br/>D → 1 × head_dim]

        QProj --> Q[Q: B × L × n_heads × head_dim]
        KProj --> K[K: B × L × 1 × head_dim]
        VProj --> V[V: B × L × 1 × head_dim]

        Q --> Attn[Each Q head<br/>attends to same K/V]
        K --> Expand[Broadcast K/V<br/>to all heads]
        V --> Expand
        Expand --> Attn

        Attn --> Out[Output<br/>B × L × n_heads × head_dim]
        Out --> Result[...]
    end

    style K fill:#ffe1e1
    style V fill:#ffe1e1
```

**Benefits**:
- **Parameters**: K/V projections 32x smaller (1 head vs 32 heads)
- **Cache**: 32x smaller (critical for long context!)
- **Speed**: Faster inference (less data movement)

**Trade-off**: Reduced expressiveness (all Q heads share K/V)

**Used in**: Gemma (some variants), Falcon

---

#### Grouped-Query Attention (GQA)

**Middle ground**: Multiple KV head groups, each serving multiple Q heads.

```mermaid
graph TB
    subgraph "Grouped-Query Attention (GQA)"
        X[Input] --> QProj[Q Projection<br/>32 heads]
        X --> KProj[K Projection<br/>8 KV heads]
        X --> VProj[V Projection<br/>8 KV heads]

        QProj --> Q1[Q heads 0-3]
        QProj --> Q2[Q heads 4-7]
        QProj --> Q3[Q heads 8-11]
        QProj --> Q8[Q heads 28-31]

        KProj --> KV1[KV head 0]
        KProj --> KV2[KV head 1]
        KProj --> KV3[KV head 2]
        KProj --> KV8[KV head 7]

        Q1 --> Attn1[Attention Group 0]
        KV1 --> Attn1

        Q2 --> Attn2[Attention Group 1]
        KV2 --> Attn2

        Q3 --> Attn3[Attention Group 2]
        KV3 --> Attn3

        Q8 --> Attn8[Attention Group 7]
        KV8 --> Attn8

        Attn1 --> Concat[Concat all groups]
        Attn2 --> Concat
        Attn3 --> Concat
        Attn8 --> Concat
    end

    style X fill:#e1f5ff
    style Concat fill:#e1ffe1
```

**Configuration**:
```python
# Llama 3.1 8B example
num_attention_heads = 32
num_key_value_heads = 8
num_groups = num_attention_heads // num_key_value_heads  # = 4

# Group assignment
for head_idx in range(num_attention_heads):
    kv_head = head_idx // num_groups  # 0-3 → 0, 4-7 → 1, etc.
```

**Benefits**:
- **Cache**: 4x smaller than MHA (8 KV heads vs 32)
- **Quality**: Better than MQA (multiple KV groups)
- **Flexibility**: Adjustable num_key_value_heads

**Used in**: Llama 3+, Qwen2+, Phi-3+, Gemma2+

---

#### Multi-Head Latent Attention (MLA)

**Low-rank compression** of KV representations to reduce cache size.

```mermaid
graph TB
    subgraph "Multi-Head Latent Attention (MLA)"
        X[Input<br/>B × L × D] --> QProj[Q Projection<br/>Standard]
        X --> KVCompress[KV Down-projection<br/>D → kv_lora_rank]

        QProj --> Q[Q: B × L × n_heads × head_dim]

        KVCompress --> Compressed[Compressed KV<br/>B × L × kv_lora_rank<br/>512 instead of 4096!]

        Compressed --> Cache[(Cache<br/>8x smaller)]

        Cache --> KExpand[K Up-projection<br/>kv_lora_rank → n_kv_heads × head_dim]
        Cache --> VExpand[V Up-projection<br/>kv_lora_rank → n_kv_heads × head_dim]

        Q --> Split1[Split RoPE/non-RoPE]
        Split1 --> QRoPE[Q RoPE component]
        Split1 --> QNonRoPE[Q non-RoPE]

        KExpand --> K[K: B × L × n_kv_heads × head_dim]
        VExpand --> V[V: B × L × n_kv_heads × head_dim]

        QRoPE --> RoPE1[Apply RoPE]
        K --> Split2[Split RoPE/non-RoPE]
        Split2 --> KRoPE[K RoPE component]
        Split2 --> KNonRoPE[K non-RoPE]
        KRoPE --> RoPE2[Apply RoPE]

        RoPE1 --> QFinal[Q final]
        RoPE2 --> KFinal[K final]
        QNonRoPE --> QFinal
        KNonRoPE --> KFinal

        QFinal --> Attn[Attention]
        KFinal --> Attn
        V --> Attn

        Attn --> Result[Output]
    end

    style Compressed fill:#ffe1e1
    style Cache fill:#ffe1e1
```

**Implementation** (DeepSeek-V2):
```python
class MLAAttention(nn.Module):
    def __init__(self, config):
        self.kv_lora_rank = 512  # Compressed dimension
        self.qk_rope_head_dim = 64  # RoPE component size

        # Down-project to compressed representation
        self.kv_a_proj_with_mqa = nn.Linear(
            hidden_size,
            kv_lora_rank + qk_rope_head_dim,  # Compressed + RoPE
            bias=False
        )

        # Up-project per-head K and V
        self.kv_b_proj = nn.Linear(kv_lora_rank, num_heads * head_dim, bias=False)

    def __call__(self, x, cache=None):
        # Compress K/V
        compressed = self.kv_a_proj_with_mqa(x)
        kv_compressed = compressed[..., :self.kv_lora_rank]
        rope_component = compressed[..., self.kv_lora_rank:]

        # Cache compressed (8x smaller!)
        if cache is not None:
            kv_compressed, rope_component = cache.update(kv_compressed, rope_component)

        # Expand to full K/V at compute time
        k = self.kv_b_proj(kv_compressed)
        v = self.kv_b_proj(kv_compressed)

        # Apply RoPE to components
        k_rope = apply_rope(rope_component)
        k = k + k_rope  # Combine

        # Standard attention
        output = scaled_dot_product_attention(q, k, v, scale)
        return output
```

**Cache Savings**:
```python
# Standard GQA cache (Llama 3 8B)
standard_cache_size = batch * seq_len * num_kv_heads * head_dim
                    = 1 * 128K * 8 * 128 = 128M values

# MLA cache (DeepSeek-V2)
mla_cache_size = batch * seq_len * kv_lora_rank
               = 1 * 128K * 512 = 64M values

# Compression ratio: 2x (and more for higher head counts!)
```

**Used in**: DeepSeek-V2/V3, Gemma3

---

#### Sliding Window Attention

**Local attention** with fixed window size, reducing quadratic complexity.

```mermaid
graph LR
    subgraph "Sliding Window Attention"
        T1[Token 0] -.->|window=4| T1
        T1 -.-> T2
        T1 -.-> T3
        T1 -.-> T4

        T5[Token 4] -.-> T2[Token 1]
        T5 -.-> T3[Token 2]
        T5 -.-> T4[Token 3]
        T5 -.-> T5

        T8[Token 7] -.-> T5
        T8 -.-> T6[Token 5]
        T8 -.-> T7[Token 6]
        T8 -.-> T8

        T10[Token 9] -.-> T7
        T10 -.-> T8
        T10 -.-> T9[Token 8]
        T10 -.-> T10
    end

    style T1 fill:#e1f5ff
    style T5 fill:#ffe1e1
    style T8 fill:#e1ffe1
    style T10 fill:#fff5e1
```

**Mask Generation**:
```python
def create_sliding_window_mask(seq_len, window_size):
    # Create causal mask
    mask = mx.triu(mx.full((seq_len, seq_len), -mx.inf), k=1)

    # Add sliding window constraint
    for i in range(seq_len):
        # Mask tokens beyond window
        window_start = max(0, i - window_size + 1)
        if window_start > 0:
            mask[i, :window_start] = -mx.inf

    return mask

# Example: window_size=4, seq_len=8
# Mask pattern (0 = attend, -inf = masked):
#     0  1  2  3  4  5  6  7
# 0 [ 0 -∞ -∞ -∞ -∞ -∞ -∞ -∞]  Token 0: sees only itself
# 1 [ 0  0 -∞ -∞ -∞ -∞ -∞ -∞]  Token 1: sees 0-1
# 2 [ 0  0  0 -∞ -∞ -∞ -∞ -∞]  Token 2: sees 0-2
# 3 [ 0  0  0  0 -∞ -∞ -∞ -∞]  Token 3: sees 0-3
# 4 [-∞  0  0  0  0 -∞ -∞ -∞]  Token 4: sees 1-4 (window!)
# 5 [-∞ -∞  0  0  0  0 -∞ -∞]  Token 5: sees 2-5
# 6 [-∞ -∞ -∞  0  0  0  0 -∞]  Token 6: sees 3-6
# 7 [-∞ -∞ -∞ -∞  0  0  0  0]  Token 7: sees 4-7
```

**Complexity**:
- Standard attention: O(L²)
- Sliding window: O(L × W) where W = window_size

**Used in**: Mistral, Gemma2, GPT-OSS (hybrid)

---

#### Attention Sinks

**Learned per-head offsets** to stabilize attention patterns (GPT-OSS feature).

```mermaid
graph TB
    subgraph "Attention with Sinks"
        QK[QK^T scores<br/>B × n_heads × L × L] --> Sinks[Add learned sinks<br/>per-head offset]

        Sinks --> Adjusted[Adjusted scores<br/>scores + sinks[head]]

        Adjusted --> Softmax[Softmax<br/>with temperature]

        Softmax --> Weights[Attention weights<br/>stable distribution]

        Weights --> MatV[Multiply by V]
        MatV --> Out[Output]
    end

    style Sinks fill:#ffe1e1
    style Weights fill:#e1ffe1
```

**Implementation**:
```python
class AttentionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Learnable per-head sinks (initialized to zeros)
        self.sinks = mx.zeros((config.num_attention_heads,))
        # ... other parameters ...

    def __call__(self, x, mask, cache):
        # Standard Q, K, V projections and RoPE
        q = self.rope(self.q_proj(x))
        k = self.rope(self.k_proj(x))
        v = self.v_proj(x)

        # Attention with sinks
        output = scaled_dot_product_attention(
            q, k, v, cache, self.sm_scale,
            mask=mask,
            sinks=self.sinks  # Per-head learned offsets
        )
        return self.o_proj(output)

# In scaled_dot_product_attention:
def scaled_dot_product_attention(q, k, v, cache, scale, mask=None, sinks=None):
    # Compute attention scores
    scores = (q @ k.transpose(0, 1, 3, 2)) * scale

    # Add per-head sinks if provided
    if sinks is not None:
        # sinks: [num_heads]
        # Broadcast to scores shape: [B, num_heads, L_q, L_k]
        scores = scores + sinks[None, :, None, None]

    # Apply mask
    if mask is not None:
        scores = scores + mask

    # Softmax
    weights = mx.softmax(scores, axis=-1, precise=True)

    # Apply to values
    return weights @ v
```

**Purpose**:
- Prevents attention collapse (all weights → 0)
- Stabilizes training for very deep models
- Each head learns optimal bias

**Used in**: GPT-OSS

---

### 9. Cache Designs in Detail

Caching key-value pairs is critical for efficient autoregressive generation. MLX-LM provides 7 cache types.

```mermaid
graph TB
    subgraph "Cache Type Overview"
        Input[Cache Type Selection] --> Q1{Model Type?}

        Q1 -->|Transformer| Q2{Batching?}
        Q1 -->|SSM Mamba| SSM[MambaCache]
        Q1 -->|Mixed| Mixed[CacheList]

        Q2 -->|Single seq| Q3{Memory constraint?}
        Q2 -->|Batch| Batch[BatchKVCache]

        Q3 -->|Low memory| Q4{Sliding window?}
        Q3 -->|Normal| Standard[KVCache]

        Q4 -->|Yes| Rotating[RotatingKVCache]
        Q4 -->|No| Quant[QuantizedKVCache]
    end

    style Standard fill:#e1f5ff
    style Rotating fill:#ffe1e1
    style Quant fill:#e1ffe1
    style Batch fill:#fff5e1
    style SSM fill:#f5e1ff
    style Mixed fill:#e1fff5
```

#### KVCache: Dynamic Growth

**Standard cache** that grows dynamically as sequence extends.

```python
class KVCache:
    def __init__(self):
        self.keys = None    # [batch, seq_len, num_heads, head_dim]
        self.values = None
        self.offset = 0     # Current sequence position

    def update_and_fetch(self, keys, values):
        """
        Update cache with new keys/values and return full sequence.

        Prefill: keys/values = [B, L, H, D] (full prompt)
        Generation: keys/values = [B, 1, H, D] (single token)
        """
        if self.keys is None:
            # First call (prefill)
            self.keys = keys
            self.values = values
        else:
            # Subsequent calls (generation)
            # Concatenate new token to existing cache
            self.keys = mx.concatenate([self.keys, keys], axis=1)
            self.values = mx.concatenate([self.values, values], axis=1)

        self.offset += keys.shape[1]  # Update position

        return self.keys, self.values  # Return full sequence

# Usage in attention:
def attention_with_cache(q, k, v, cache):
    if cache is not None:
        # Update cache and get full K, V
        k, v = cache.update_and_fetch(k, v)

    # Attention over full sequence
    output = scaled_dot_product_attention(q, k, v, scale)
    return output
```

**Growth Pattern**:
```
Prefill (L=10):
  keys: [1, 10, 32, 128]
  offset: 10

Generation step 1:
  new_keys: [1, 1, 32, 128]
  keys: [1, 11, 32, 128]  ← concatenated
  offset: 11

Generation step 2:
  new_keys: [1, 1, 32, 128]
  keys: [1, 12, 32, 128]
  offset: 12

... continues until max_tokens
```

**Memory**: O(L × H × D) grows linearly with sequence length

---

#### QuantizedKVCache: 4/8-bit Compression

**Quantized storage** to reduce memory by 2-4x.

```python
class QuantizedKVCache:
    def __init__(self, bits=4, group_size=64):
        self.bits = bits          # 4 or 8
        self.group_size = group_size
        self.keys_q = None        # Quantized keys
        self.values_q = None      # Quantized values
        self.keys_scales = None   # Dequantization scales
        self.values_scales = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        # Quantize new keys/values
        keys_q, keys_s = quantize(keys, self.bits, self.group_size)
        values_q, values_s = quantize(values, self.bits, self.group_size)

        if self.keys_q is None:
            self.keys_q = keys_q
            self.values_q = values_q
            self.keys_scales = keys_s
            self.values_scales = values_s
        else:
            # Concatenate quantized
            self.keys_q = mx.concatenate([self.keys_q, keys_q], axis=1)
            self.values_q = mx.concatenate([self.values_q, values_q], axis=1)
            self.keys_scales = mx.concatenate([self.keys_scales, keys_s], axis=1)
            self.values_scales = mx.concatenate([self.values_scales, values_s], axis=1)

        self.offset += keys.shape[1]

        # Dequantize for attention
        k = dequantize(self.keys_q, self.keys_scales, self.bits, self.group_size)
        v = dequantize(self.values_q, self.values_scales, self.bits, self.group_size)

        return k, v

def quantize(x, bits, group_size):
    """
    Quantize to 4 or 8 bits with group-wise scaling.

    Args:
        x: [B, L, H, D] float array
        bits: 4 or 8
        group_size: quantization group size (typically 64 or 128)

    Returns:
        x_q: quantized (uint4 or uint8)
        scales: per-group scales for dequantization
    """
    # Reshape to groups
    shape = x.shape
    x_grouped = x.reshape(*shape[:-1], -1, group_size)

    # Compute per-group scales
    max_val = mx.abs(x_grouped).max(axis=-1, keepdims=True)
    scales = max_val / (2 ** (bits - 1) - 1)

    # Quantize
    x_q = mx.round(x_grouped / scales).astype(f"uint{bits}")

    return x_q.reshape(shape), scales.reshape(*shape[:-1], -1)
```

**Memory Savings**:
```python
# Standard FP16 cache (Llama 3 8B, 128K context)
standard = batch * seq_len * num_kv_heads * head_dim * 2 bytes
         = 1 * 131072 * 8 * 128 * 2
         = 268 MB

# 4-bit quantized cache
quantized_4bit = standard / 4 = 67 MB  # 4x reduction

# 8-bit quantized cache
quantized_8bit = standard / 2 = 134 MB  # 2x reduction

# Plus small overhead for scales (negligible)
```

**Accuracy**: Minimal quality degradation (< 1% perplexity increase typically)

---

#### RotatingKVCache: Fixed-Size Sliding Window

**Fixed-size buffer** for sliding window attention with optional keep tokens.

```mermaid
graph LR
    subgraph "RotatingKVCache Operation"
        Step0[Initial<br/>max_size=4] --> Step1[Add tokens 0-3<br/>||||]
        Step1 --> Step2[Add token 4<br/>Drop oldest]
        Step2 --> Step3[Cache: |1|2|3|4|]
        Step3 --> Step4[Add token 5]
        Step4 --> Step5[Cache: |2|3|4|5|]
    end

    subgraph "With Keep Parameter"
        K0[keep=2<br/>max_size=6] --> K1[Tokens 0-7 added]
        K1 --> K2[Cache: |0|1|6|7| ]
        K2 --> K3[Keep first 2<br/>Rotate last 4]
    end

    style Step3 fill:#e1f5ff
    style Step5 fill:#ffe1e1
    style K2 fill:#e1ffe1
```

**Implementation**:
```python
class RotatingKVCache:
    def __init__(self, max_size, keep=0):
        self.max_size = max_size  # Maximum cache size
        self.keep = keep          # Number of initial tokens to always keep
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        """
        Maintain fixed-size cache by rotating out old entries.

        keep=0: Simple FIFO rotation
        keep>0: Keep first 'keep' tokens, rotate the rest
        """
        if self.keys is None:
            # Initial fill
            if keys.shape[1] <= self.max_size:
                self.keys = keys
                self.values = values
            else:
                # Truncate if initial sequence > max_size
                self.keys = keys[:, -self.max_size:]
                self.values = values[:, -self.max_size:]
        else:
            # Concatenate new
            self.keys = mx.concatenate([self.keys, keys], axis=1)
            self.values = mx.concatenate([self.values, values], axis=1)

            # Rotate if exceeds max_size
            current_size = self.keys.shape[1]
            if current_size > self.max_size:
                if self.keep == 0:
                    # Simple rotation: keep last max_size tokens
                    self.keys = self.keys[:, -self.max_size:]
                    self.values = self.values[:, -self.max_size:]
                else:
                    # Keep first 'keep' tokens + last (max_size - keep)
                    overflow = current_size - self.max_size
                    keep_tokens = self.keys[:, :self.keep]
                    recent_tokens = self.keys[:, self.keep + overflow:]
                    self.keys = mx.concatenate([keep_tokens, recent_tokens], axis=1)

                    keep_values = self.values[:, :self.keep]
                    recent_values = self.values[:, self.keep + overflow:]
                    self.values = mx.concatenate([keep_values, recent_values], axis=1)

        self.offset += keys.shape[1]
        return self.keys, self.values

# Example usage (GPT-OSS sliding window)
cache = RotatingKVCache(max_size=128, keep=0)

# After 200 tokens generated:
# cache.keys.shape = [1, 128, num_heads, head_dim]
# Contains tokens 72-199 (last 128)
```

**Memory**: Constant O(max_size × H × D), doesn't grow with sequence length!

**Use Cases**:
- Sliding window attention (Mistral, Gemma2)
- Long-running generation with memory constraints
- Griffin local attention layers

**Used in**: Models with sliding_window parameter, Griffin

---

#### BatchKVCache: Left-Padded Batching

**Per-sequence offsets** for batch processing with left-padding.

```python
class BatchKVCache:
    def __init__(self):
        self.keys = None
        self.values = None
        self.offsets = None  # Per-sequence offsets [batch_size]

    def update_and_fetch(self, keys, values):
        """
        Handle batched sequences with different lengths.

        Uses left-padding: shorter sequences padded on left.
        """
        B, L, H, D = keys.shape

        if self.keys is None:
            # Initialize with batch
            self.keys = keys
            self.values = values
            self.offsets = mx.array([L] * B)
        else:
            # Concatenate per sequence
            self.keys = mx.concatenate([self.keys, keys], axis=1)
            self.values = mx.concatenate([self.values, values], axis=1)
            self.offsets += L

        return self.keys, self.values, self.offsets

# Usage with masking:
def batched_attention(q, k, v, cache):
    k, v, offsets = cache.update_and_fetch(k, v)

    # Create per-sequence causal masks accounting for different lengths
    masks = create_batched_mask(offsets)

    output = scaled_dot_product_attention(q, k, v, scale, mask=masks)
    return output
```

**Batching Example**:
```python
# Batch of 3 sequences with different prompt lengths:
# Seq 0: "Hello" (5 tokens)
# Seq 1: "Hi there!" (10 tokens)
# Seq 2: "Greetings, how are you today?" (15 tokens)

# Left-padded input:
# [<pad><pad><pad><pad><pad><pad><pad><pad><pad><pad>Hello]  (15 total)
# [<pad><pad><pad><pad><pad>Hithere!             ]  (15 total)
# [Greetings,howareyoutoday?                      ]  (15 total)

# offsets = [5, 10, 15]  # Real lengths

# During generation, all sequences generate tokens simultaneously
# Cache grows in sync, but masks account for different real lengths
```

---

#### MambaCache: SSM State Storage

**Convolution + recurrent state** for Mamba/Mamba2 models.

```python
class MambaCache:
    def __init__(self):
        self.conv_state = None  # [B, intermediate_size, conv_kernel_size-1]
        self.ssm_state = None   # [B, intermediate_size, state_size]

    def update_and_fetch(self, conv_state, ssm_state):
        """
        Store both conv1d state and SSM recurrent state.

        conv_state: For temporal convolution (short context)
        ssm_state: For selective state space model (long context)
        """
        self.conv_state = conv_state
        self.ssm_state = ssm_state
        return self.conv_state, self.ssm_state

# Usage in Mamba layer:
class MambaBlock(nn.Module):
    def __call__(self, x, cache=None):
        # Project input
        x_proj = self.in_proj(x)

        # Conv1d for local context
        if cache is not None:
            x_conv, new_conv_state = self.conv1d_with_cache(x_proj, cache.conv_state)
        else:
            x_conv = self.conv1d(x_proj)
            new_conv_state = extract_conv_state(x_proj)

        # Selective SSM
        if cache is not None:
            y, new_ssm_state = self.ssm_scan_incremental(x_conv, cache.ssm_state)
        else:
            y = self.ssm_scan_parallel(x_conv)
            new_ssm_state = y[:, -1, :]  # Last state

        # Update cache
        if cache is not None:
            cache.update_and_fetch(new_conv_state, new_ssm_state)

        return self.out_proj(y)
```

**State Sizes**:
```python
# Mamba-2.8B configuration
intermediate_size = 2 * hidden_size = 5120
conv_kernel_size = 4
state_size = 16

# Conv state
conv_state_size = batch * intermediate_size * (conv_kernel_size - 1)
                = 1 * 5120 * 3 = 15,360 values

# SSM state
ssm_state_size = batch * intermediate_size * state_size
               = 1 * 5120 * 16 = 81,920 values

# Total: ~97K values (much smaller than transformer KV cache!)
```

**Benefits**:
- Constant size (doesn't grow with sequence length!)
- Enables true O(1) memory for generation
- Mamba2 uses optimized Metal kernels

---

#### ChunkedKVCache: Sliding Window with Chunks

**Chunked storage** for efficient sliding window with better memory layout.

```python
class ChunkedKVCache:
    def __init__(self, window_size, chunk_size=256):
        self.window_size = window_size
        self.chunk_size = chunk_size
        self.chunks = []  # List of [B, chunk_size, H, D] chunks
        self.offset = 0

    def update_and_fetch(self, keys, values):
        # Add to current chunk or create new
        # Keep only chunks within window
        # More efficient memory layout than RotatingKVCache

        num_chunks_to_keep = (self.window_size + self.chunk_size - 1) // self.chunk_size

        # ... implementation details ...

        return keys_windowed, values_windowed
```

**Benefit**: Better memory locality for sliding window attention

---

#### CacheList: Mixed Cache Types

**Heterogeneous caching** for hybrid models (Jamba, Griffin).

```python
class CacheList:
    def __init__(self, caches):
        self.caches = caches  # List of different cache types

    def __getitem__(self, idx):
        return self.caches[idx]

# Jamba example: mixed Mamba + Attention + MoE
def make_cache(model):
    caches = []
    for layer in model.layers:
        if hasattr(layer, 'mamba'):
            # Mamba layer: use MambaCache
            caches.append(MambaCache())
        elif hasattr(layer, 'self_attn'):
            # Attention layer: use KVCache
            caches.append(KVCache())
    return CacheList(caches)

# Usage in model:
def forward(self, x, cache=None):
    if cache is None:
        cache = self.make_cache()

    for i, layer in enumerate(self.layers):
        x = layer(x, cache=cache[i])  # Each layer gets appropriate cache type

    return x
```

**Use Cases**: Jamba, Griffin, any hybrid architecture

---

### 10. RoPE Methods in Detail

Rotary Position Embeddings (RoPE) encode position information through rotation matrices. Different scaling methods enable long-context extension.

#### RoPE Foundation

**Core Idea**: Encode position through rotation in 2D subspaces.

```mermaid
graph TB
    subgraph "RoPE Rotation"
        X[Input embedding<br/>head_dim dimensions] --> Split[Split into pairs<br/>d/2 pairs]

        Split --> Pair1[Pair 0: x₀, x₁]
        Split --> Pair2[Pair 1: x₂, x₃]
        Split --> PairN[Pair d/2-1]

        Pair1 --> Rot1[Rotate by θ₀·pos]
        Pair2 --> Rot2[Rotate by θ₁·pos]
        PairN --> RotN[Rotate by θ_{d/2-1}·pos]

        Rot1 --> Out1[x₀', x₁']
        Rot2 --> Out2[x₂', x₃']
        RotN --> OutN[...]

        Out1 --> Concat[Concatenate]
        Out2 --> Concat
        OutN --> Concat

        Concat --> Result[Rotated embedding]
    end

    style X fill:#e1f5ff
    style Result fill:#e1ffe1
```

**Mathematics**:
```python
# For each dimension pair (i, i+1):
θ_i = base^(-2i/d)  # Frequency decreases with dimension

# Rotation matrix at position 'pos':
R(pos, θ_i) = [cos(pos·θ_i)  -sin(pos·θ_i)]
              [sin(pos·θ_i)   cos(pos·θ_i)]

# Apply rotation:
[x'_i  ]   [cos(pos·θ_i)  -sin(pos·θ_i)] [x_i  ]
[x'_i+1] = [sin(pos·θ_i)   cos(pos·θ_i)] [x_i+1]
```

**Implementation**:
```python
def apply_rope(x, offset=0):
    """
    Apply RoPE to input tensor.

    Args:
        x: [batch, seq_len, num_heads, head_dim]
        offset: starting position (for cached generation)

    Returns:
        Rotated x with same shape
    """
    batch, seq_len, num_heads, head_dim = x.shape

    # Compute frequencies
    # θ_i = base^(-2i/d) for i in [0, d/2)
    inv_freq = 1.0 / (base ** (mx.arange(0, head_dim, 2) / head_dim))

    # Position indices
    positions = mx.arange(offset, offset + seq_len)

    # Compute angles: pos × θ
    # Shape: [seq_len, head_dim/2]
    angles = positions[:, None] * inv_freq[None, :]

    # Compute sin and cos
    cos = mx.cos(angles)
    sin = mx.sin(angles)

    # Rotate x
    # Split x into even and odd indices
    x_even = x[..., 0::2]  # [B, L, H, d/2]
    x_odd = x[..., 1::2]   # [B, L, H, d/2]

    # Apply rotation
    x_even_rot = x_even * cos - x_odd * sin
    x_odd_rot = x_even * sin + x_odd * cos

    # Interleave back
    x_rot = mx.stack([x_even_rot, x_odd_rot], axis=-1)
    x_rot = x_rot.reshape(batch, seq_len, num_heads, head_dim)

    return x_rot
```

**Key Properties**:
1. **Relative position encoding**: Dot product Q·K depends on relative distance
2. **Long-range decay**: Higher frequencies (low dimensions) encode local patterns, lower frequencies (high dimensions) encode global patterns
3. **Smooth interpolation**: Positions between trained values interpolate naturally

---

#### Default/Linear RoPE Scaling

**Simple frequency scaling** for modest context extension.

```python
class LinearRoPEScaling:
    def __init__(self, base=10000, scaling_factor=1.0):
        self.base = base
        self.scaling_factor = scaling_factor

    def get_frequencies(self, head_dim):
        # Standard frequencies
        inv_freq = 1.0 / (self.base ** (mx.arange(0, head_dim, 2) / head_dim))

        # Scale all frequencies uniformly
        inv_freq = inv_freq / self.scaling_factor

        return inv_freq

# Example:
# Trained on 2K context, want 8K
# scaling_factor = 8192 / 2048 = 4.0
# All frequencies divided by 4

# Problem: Distorts learned patterns!
# High frequencies (local patterns) shouldn't scale same as low frequencies
```

**Use Case**: 2-4x context extension with minimal quality loss

---

#### Llama3RoPE: Wavelength-Based Scaling

**Selective scaling** based on wavelength (frequency).

```mermaid
graph LR
    subgraph "Llama3RoPE Scaling"
        Freq[Frequency θᵢ] --> Wave[Compute wavelength<br/>λ = 2π/θ]

        Wave --> Check1{λ < low_threshold?}
        Check1 -->|Yes| Keep[Scale = 1.0<br/>Keep original]
        Check1 -->|No| Check2{λ > high_threshold?}

        Check2 -->|Yes| Scale[Scale = factor<br/>Full scaling]
        Check2 -->|No| Smooth[Smooth interpolation<br/>Between 1.0 and factor]

        Keep --> Result[Scaled frequency]
        Scale --> Result
        Smooth --> Result
    end

    style Keep fill:#e1ffe1
    style Scale fill:#ffe1e1
    style Smooth fill:#fff5e1
```

**Implementation**:
```python
class Llama3RoPEScaling:
    def __init__(self, base=10000, original_max_len=8192, new_max_len=131072,
                 low_freq_factor=1.0, high_freq_factor=4.0):
        self.base = base
        self.factor = new_max_len / original_max_len
        self.low_freq_factor = low_freq_factor
        self.high_freq_factor = high_freq_factor

        # Wavelength thresholds
        self.low_freq_wavelen = original_max_len / low_freq_factor
        self.high_freq_wavelen = original_max_len / high_freq_factor

    def get_frequencies(self, head_dim):
        # Compute base frequencies
        inv_freq = 1.0 / (self.base ** (mx.arange(0, head_dim, 2) / head_dim))

        # Compute wavelengths
        wavelens = 2 * mx.pi / inv_freq

        # Compute per-frequency scaling factors
        scales = mx.ones_like(inv_freq)

        for i, wavelen in enumerate(wavelens):
            if wavelen < self.low_freq_wavelen:
                # High frequency: keep original (local patterns)
                scales[i] = 1.0
            elif wavelen > self.high_freq_wavelen:
                # Low frequency: scale fully (long-range patterns)
                scales[i] = self.factor
            else:
                # Middle: smooth interpolation
                smooth = (wavelen - self.low_freq_wavelen) / \
                        (self.high_freq_wavelen - self.low_freq_wavelen)
                scales[i] = 1.0 + smooth * (self.factor - 1.0)

        # Apply scaling
        inv_freq_scaled = inv_freq / scales

        return inv_freq_scaled

# Llama 3.1 405B config:
rope_scaling = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 8192,
}

# Effect:
# Dimension 0-15 (high freq, wavelength < 8192/4 = 2048):  scale ≈ 1.0
# Dimension 16-47 (mid freq):                              scale ≈ 1.0-8.0 (smooth)
# Dimension 48-63 (low freq, wavelength > 8192/1 = 8192):  scale ≈ 8.0
```

**Benefits**:
- Preserves local attention patterns (high frequencies unchanged)
- Extends long-range context (low frequencies scaled)
- Smooth transition prevents discontinuities

**Used in**: Llama 3.1, Llama 4

---

#### YarnRoPE: NTK-Aware Scaling

**Neural Tangent Kernel-based** frequency adjustment with attention magnitude correction.

```python
class YarnRoPEScaling:
    def __init__(self, base=10000, original_max_len=2048, new_max_len=32768,
                 beta_fast=32, beta_slow=1, mscale=1.0):
        self.base = base
        self.scale = new_max_len / original_max_len
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.mscale = mscale

        # Compute NTK-aware alpha
        self.alpha = self.compute_alpha(self.scale)

    def compute_alpha(self, scale):
        """
        NTK scaling factor.

        Insight: To maintain model behavior under context extension,
        the base frequency should scale according to NTK formula.
        """
        return scale ** (1.0 / (1.0 + math.log2(scale)))

    def get_frequencies(self, head_dim):
        # Base frequencies
        dim_indices = mx.arange(0, head_dim, 2)
        inv_freq = 1.0 / (self.base ** (dim_indices / head_dim))

        # Apply NTK-aware scaling per dimension
        scales = mx.ones_like(inv_freq)

        for i in range(len(inv_freq)):
            # Normalize dimension index to [0, 1]
            dim_frac = i / (head_dim / 2)

            if dim_frac < self.beta_fast:
                # Fast-moving dimensions: interpolate
                ramp = dim_frac / self.beta_fast
                scales[i] = self.alpha ** ramp
            else:
                # Slow-moving dimensions: full NTK scaling
                scales[i] = self.alpha

        # Adjust base frequency
        inv_freq_scaled = inv_freq / scales

        # mscale: Correct attention magnitude
        if self.mscale > 1.0:
            # Attention logits get smaller with extended context
            # mscale compensates by scaling queries/keys
            mscale_factor = self.compute_mscale(self.scale)
            # Applied during attention, not here

        return inv_freq_scaled

    def compute_mscale(self, scale):
        """
        Attention magnitude correction factor.

        As context extends, attention patterns become sparser,
        leading to smaller logits. mscale compensates.
        """
        if scale <= 1.0:
            return 1.0
        return 0.1 * math.log(scale) + 1.0

# DeepSeek-V2 config:
rope_scaling = {
    "rope_type": "yarn",
    "factor": 4.0,  # 2K → 8K
    "original_max_position_embeddings": 2048,
    "beta_fast": 32,
    "beta_slow": 1,
    "mscale": 0.707,  # sqrt(0.5)
    "mscale_all_dim": 0.707,
}
```

**Advanced Features**:
1. **NTK-aware alpha**: Base frequency adjustment preserves model behavior
2. **Beta fast/slow**: Different scaling for different dimension ranges
3. **mscale**: Attention magnitude correction prevents logit shrinking

**Trade-off**: More complex than Llama3RoPE, but better quality at high extension factors

**Used in**: DeepSeek-V2/V3, some Qwen variants

---

#### SuScaledRoPE (LongRoPE): Dual Short/Long Factors

**Separate scaling** for short and long context regions (Phi-3 long context).

```mermaid
graph TB
    subgraph "SuScaledRoPE Dual Scaling"
        Pos[Position index] --> Check{pos < original_max?}

        Check -->|Yes<br/>Short context| Short[Apply short_factor<br/>Minimal scaling]
        Check -->|No<br/>Long context| Long[Apply long_factor<br/>Aggressive scaling]

        Short --> Interp1[Smooth interpolation<br/>Near boundary]
        Long --> Interp2[Smooth interpolation<br/>Near boundary]

        Interp1 --> Freq[Final frequencies]
        Interp2 --> Freq
    end

    style Short fill:#e1ffe1
    style Long fill:#ffe1e1
    style Freq fill:#e1f5ff
```

**Implementation**:
```python
class SuScaledRoPE:
    def __init__(self, base=10000, original_max_len=4096,
                 short_factor=[1.0] * 48, long_factor=[1.0] * 48):
        """
        Args:
            short_factor: Per-dimension scaling for positions < original_max_len
            long_factor: Per-dimension scaling for positions >= original_max_len
        """
        self.base = base
        self.original_max_len = original_max_len
        self.short_factor = mx.array(short_factor)
        self.long_factor = mx.array(long_factor)

    def get_frequencies(self, head_dim, max_position):
        # Base frequencies
        inv_freq = 1.0 / (self.base ** (mx.arange(0, head_dim, 2) / head_dim))

        if max_position <= self.original_max_len:
            # Short context: use short_factor
            inv_freq_scaled = inv_freq / self.short_factor[:head_dim//2]
        else:
            # Long context: use long_factor
            inv_freq_scaled = inv_freq / self.long_factor[:head_dim//2]

        return inv_freq_scaled

    def apply_with_interpolation(self, x, positions):
        """
        Apply RoPE with smooth transition at original_max_len boundary.
        """
        batch, seq_len, num_heads, head_dim = x.shape

        # Compute both short and long frequencies
        inv_freq_short = self.get_freq_short(head_dim)
        inv_freq_long = self.get_freq_long(head_dim)

        # For each position, interpolate between short/long
        for pos_idx, pos in enumerate(positions):
            if pos < self.original_max_len - 1024:
                # Clearly in short range
                freq = inv_freq_short
            elif pos >= self.original_max_len + 1024:
                # Clearly in long range
                freq = inv_freq_long
            else:
                # Transition region: smooth interpolation
                alpha = (pos - (self.original_max_len - 1024)) / 2048
                freq = (1 - alpha) * inv_freq_short + alpha * inv_freq_long

            # Apply rotation with interpolated frequency
            # ... rotation code ...

# Phi-3-medium-128k config:
rope_scaling = {
    "rope_type": "su",
    "short_factor": [
        1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 1.1, 1.1,  # Dims 0-7: minimal
        1.2, 1.2, 1.2, 1.2, 1.3, 1.3, 1.4, 1.4,  # Dims 8-15: moderate
        # ... (48 values total for 96-dim heads)
    ],
    "long_factor": [
        1.0, 1.0, 1.0, 1.1, 1.1, 1.2, 1.3, 1.4,  # Dims 0-7
        1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2, 3.7,  # Dims 8-15: aggressive
        # ... higher scaling for long context
    ],
    "original_max_position_embeddings": 4096,
}
```

**Benefits**:
- **No quality loss on short sequences**: short_factor ≈ 1.0
- **Extreme long context**: long_factor can be much higher (4x-8x per dim)
- **Per-dimension control**: Fine-grained adjustment

**Use Case**: Phi-3 with 128K context (32x extension from 4K training)

**Used in**: Phi-3-medium, Phi-3-small long-context variants

---

#### mRoPE: Multi-Resolution RoPE (Experimental)

**Multiple position encodings** at different resolutions (experimental, not widely used).

```python
class MultiResolutionRoPE:
    def __init__(self, resolutions=[1, 2, 4]):
        """
        Apply RoPE at multiple resolutions simultaneously.

        Motivation: Encode both fine-grained (token-level) and
        coarse-grained (chunk-level) position information.
        """
        self.resolutions = resolutions

    def __call__(self, x):
        outputs = []

        for resolution in self.resolutions:
            # Downsample positions
            positions_downsampled = positions // resolution

            # Apply RoPE at this resolution
            x_rope = apply_rope(x, positions_downsampled)
            outputs.append(x_rope)

        # Combine (concatenate or sum)
        return mx.concatenate(outputs, axis=-1)  # or mx.sum(outputs, axis=0)

# Hypothetical usage:
# Resolution 1: Token-level position (standard)
# Resolution 2: Bigram-level position
# Resolution 4: 4-gram chunk position
```

**Status**: Experimental, not commonly used in production models

---

#### RoPE Scaling Comparison

```mermaid
graph TB
    subgraph "RoPE Scaling Methods Comparison"
        A[Scaling Method] --> B[Linear/Default]
        A --> C[Llama3RoPE]
        A --> D[YarnRoPE]
        A --> E[SuScaledRoPE]

        B --> B1[Uniform scaling<br/>Simple<br/>2-4x extension<br/>Some quality loss]
        C --> C1[Wavelength-based<br/>Preserves local patterns<br/>8-16x extension<br/>Good quality]
        D --> D1[NTK-aware<br/>mscale correction<br/>16x+ extension<br/>Best quality]
        E --> E1[Dual short/long<br/>Per-dim control<br/>32x+ extension<br/>No short-seq loss]
    end

    style B1 fill:#fff5e1
    style C1 fill:#e1ffe1
    style D1 fill:#e1f5ff
    style E1 fill:#ffe1f5
```

**Selection Guide**:
- **2-4x extension, simple**: Linear scaling
- **8-16x extension, good quality**: Llama3RoPE
- **16x+ extension, best quality**: YarnRoPE with mscale
- **32x+ extension, preserve short-seq quality**: SuScaledRoPE
- **Research/experimental**: mRoPE

---

### 11. LoRA Methods in Detail

Low-Rank Adaptation (LoRA) enables efficient fine-tuning by adding trainable low-rank matrices to frozen pretrained weights.

#### LoRA Foundation

**Core Principle**: Freeze W, add trainable low-rank decomposition ΔW = BA.

```mermaid
graph LR
    subgraph "Standard Fine-Tuning"
        X1[Input] --> W1[W<br/>All params trainable]
        W1 --> Y1[Output]
    end

    subgraph "LoRA Fine-Tuning"
        X2[Input] --> Split[Split]
        Split --> W2[W frozen<br/>Pretrained weights]
        Split --> LoRA[LoRA path]

        LoRA --> A[A matrix<br/>d × r<br/>Trainable]
        A --> B[B matrix<br/>r × d<br/>Trainable]
        B --> Scale[× α/r]

        W2 --> Add[+]
        Scale --> Add
        Add --> Y2[Output]
    end

    style W1 fill:#ffe1e1
    style W2 fill:#e1ffe1
    style A fill:#fff5e1
    style B fill:#fff5e1
```

**Mathematics**:
```python
# Standard fine-tuning
y = W @ x  # W ∈ ℝ^{d×d}, all parameters update

# LoRA fine-tuning
y = W @ x + (B @ A @ x) * (α / r)
# W ∈ ℝ^{d×d}: frozen (pretrained)
# A ∈ ℝ^{r×d}: trainable (rank r << d)
# B ∈ ℝ^{d×r}: trainable
# α: scaling factor (typically 2-32)
# r: rank (typically 4-64)

# Parameters:
# Standard: d²
# LoRA: 2 * d * r  (much smaller when r << d)

# Example (Llama 3 8B, single layer):
d = 4096
r = 8

standard_params = d * d = 16,777,216  (16M)
lora_params = 2 * d * r = 65,536  (65K)

# Reduction: 256x fewer parameters!
```

**Implementation**:
```python
class LoRALinear(nn.Module):
    def __init__(self, input_dims, output_dims, r=8, scale=20.0, dropout=0.0):
        """
        LoRA-enhanced linear layer.

        Args:
            input_dims: Input feature dimension
            output_dims: Output feature dimension
            r: LoRA rank (low-rank bottleneck)
            scale: LoRA scaling factor (α)
            dropout: Dropout probability for LoRA path
        """
        # Frozen pretrained weight
        self.linear = nn.Linear(input_dims, output_dims, bias=False)

        # LoRA parameters (trainable)
        self.lora_a = mx.zeros((r, input_dims))  # Initialize to zero
        self.lora_b = mx.zeros((output_dims, r))  # B is zero-init → ΔW = 0 initially

        # Hyperparameters
        self.scale = scale / r  # α/r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def __call__(self, x):
        # Frozen path
        y = self.linear(x)

        # LoRA path
        # x @ A^T → [B, L, r]
        lora_out = x @ self.lora_a.T

        # Apply dropout
        if self.dropout is not None and self.training:
            lora_out = self.dropout(lora_out)

        # @ B^T → [B, L, output_dims]
        lora_out = lora_out @ self.lora_b.T

        # Scale and add
        y = y + self.scale * lora_out

        return y

    @staticmethod
    def from_base(linear, r=8, scale=20.0, dropout=0.0):
        """
        Convert existing nn.Linear to LoRALinear.
        """
        lora_linear = LoRALinear(linear.weight.shape[1], linear.weight.shape[0],
                                  r=r, scale=scale, dropout=dropout)
        # Copy frozen weights
        lora_linear.linear.weight = linear.weight
        if linear.bias is not None:
            lora_linear.linear.bias = linear.bias
        return lora_linear

# Usage:
model = load_pretrained_model()

# Freeze all parameters
model.freeze()

# Convert specific layers to LoRA
for layer in model.layers[-8:]:  # Last 8 layers only
    layer.self_attn.q_proj = LoRALinear.from_base(layer.self_attn.q_proj, r=16)
    layer.self_attn.v_proj = LoRALinear.from_base(layer.self_attn.v_proj, r=16)

# Now only LoRA parameters (lora_a, lora_b) are trainable!
trainable_params = sum(v.size for _, v in model.trainable_parameters())
# Typically 0.1-1% of total parameters
```

**Key Insights**:
1. **Zero initialization**: B=0 → ΔW=BA=0 initially, so model starts at pretrained state
2. **Selective application**: Only apply to key matrices (Q, V projections typically)
3. **Rank selection**: r=8 usually sufficient, r=16-64 for complex tasks
4. **Scaling**: α/r balances LoRA contribution (α=16-32 common)

---

#### DoRA: Weight-Decomposed LoRA

**Separate magnitude and direction** adaptation for improved quality.

```mermaid
graph TB
    subgraph "DoRA Decomposition"
        W[Pretrained W] --> Decompose[Decompose into<br/>magnitude and direction]

        Decompose --> M[Magnitude: m = ||W||]
        Decompose --> D[Direction: V = W/||W||]

        M --> MScale[m' = m + Δm<br/>Trainable scalar]
        D --> DLoRA[V' = V + LoRA ΔV<br/>Standard LoRA]

        MScale --> Combine[W' = m' × V']
        DLoRA --> Combine

        Combine --> Out[Output]
    end

    style M fill:#ffe1e1
    style D fill:#e1f5ff
    style Combine fill:#e1ffe1
```

**Implementation**:
```python
class DoRALinear(nn.Module):
    def __init__(self, input_dims, output_dims, r=8, scale=20.0):
        # Frozen pretrained weight
        self.linear = nn.Linear(input_dims, output_dims, bias=False)

        # Magnitude (trainable per column)
        W = self.linear.weight
        self.magnitude = mx.linalg.norm(W, axis=0, keepdims=True)  # [1, output_dims]

        # Direction + LoRA (trainable)
        self.lora_a = mx.zeros((r, input_dims))
        self.lora_b = mx.zeros((output_dims, r))
        self.scale = scale / r

    def __call__(self, x):
        # Compute updated direction
        W = self.linear.weight  # Frozen

        # LoRA delta for direction
        lora_delta = (self.lora_b @ self.lora_a) * self.scale  # [output_dims, input_dims]

        # Updated direction (normalized)
        W_updated = W + lora_delta
        direction = W_updated / (mx.linalg.norm(W_updated, axis=0, keepdims=True) + 1e-8)

        # Apply magnitude
        W_final = self.magnitude * direction

        # Forward
        return x @ W_final.T

    @staticmethod
    def from_base(linear, r=8, scale=20.0):
        dora = DoRALinear(linear.weight.shape[1], linear.weight.shape[0], r=r, scale=scale)
        dora.linear.weight = linear.weight
        return dora

# Comparison:
# LoRA: W' = W + BA
# DoRA: W' = m' * normalize(W + BA)
#   where m' is trainable magnitude
```

**Benefits**:
- **Better quality**: Separating magnitude/direction improves adaptation
- **Stable training**: Normalization prevents norm explosion
- **Similar cost**: Only adds one scalar per output dimension

**Trade-off**: Slightly slower than LoRA (normalization cost)

**Used in**: Tasks requiring high quality (translation, summarization)

---

#### LoRA for MoE: LoRASwitchLinear

**Per-expert LoRA weights** for Mixture-of-Experts models.

```mermaid
graph TB
    subgraph "LoRASwitchLinear"
        X[Input<br/>B × L × d] --> Router[Router<br/>Top-K selection]

        Router --> Idx[Expert indices<br/>B × L × K]

        X --> Experts[For each selected expert]

        Experts --> E1[Expert 0<br/>Frozen W₀ + LoRA₀]
        Experts --> E2[Expert 1<br/>Frozen W₁ + LoRA₁]
        Experts --> E3[Expert K-1<br/>Frozen Wₖ + LoRAₖ]

        E1 --> G1[LoRA_A₀: r × d<br/>LoRA_B₀: d × r]
        E2 --> G2[LoRA_A₁: r × d<br/>LoRA_B₁: d × r]
        E3 --> G3[LoRA_Aₖ: r × d<br/>LoRA_Bₖ: d × r]

        G1 --> Combine[Weighted combination]
        G2 --> Combine
        G3 --> Combine

        Combine --> Out[Output<br/>B × L × d]
    end

    style Router fill:#e1f5ff
    style G1 fill:#ffe1e1
    style G2 fill:#ffe1e1
    style G3 fill:#ffe1e1
```

**Implementation**:
```python
class LoRASwitchLinear(nn.Module):
    def __init__(self, input_dims, output_dims, num_experts, r=8, scale=20.0):
        """
        LoRA-enhanced SwitchLinear for MoE.

        Each expert gets independent LoRA weights.
        """
        # Frozen expert weights
        self.switch_linear = SwitchLinear(input_dims, output_dims, num_experts)

        # Per-expert LoRA parameters
        self.lora_a = mx.zeros((num_experts, r, input_dims))
        self.lora_b = mx.zeros((num_experts, output_dims, r))

        self.num_experts = num_experts
        self.scale = scale / r

    def __call__(self, x, indices):
        """
        Args:
            x: [B, L, input_dims]
            indices: [B, L, K] expert indices for top-K routing

        Returns:
            [B, L, K, output_dims] expert outputs
        """
        B, L, K = indices.shape

        # Frozen expert computation
        y_frozen = self.switch_linear(x, indices)  # [B, L, K, output_dims]

        # LoRA computation per expert
        # Gather LoRA weights for selected experts
        lora_a_selected = self.lora_a[indices]  # [B, L, K, r, input_dims]
        lora_b_selected = self.lora_b[indices]  # [B, L, K, output_dims, r]

        # Compute LoRA path: x @ A^T @ B^T
        # x: [B, L, input_dims] → [B, L, 1, input_dims] (broadcast)
        x_expanded = x[:, :, None, :]

        # @ A^T: [B, L, K, r]
        lora_hidden = mx.sum(x_expanded[..., None, :] * lora_a_selected, axis=-1)

        # @ B^T: [B, L, K, output_dims]
        lora_out = mx.sum(lora_hidden[..., None] * lora_b_selected, axis=-2)

        # Combine
        y = y_frozen + self.scale * lora_out

        return y

    @staticmethod
    def from_base(switch_linear, r=8, scale=20.0):
        lora_switch = LoRASwitchLinear(
            switch_linear.input_dims,
            switch_linear.output_dims,
            switch_linear.num_experts,
            r=r, scale=scale
        )
        lora_switch.switch_linear = switch_linear
        return lora_switch

# Usage (Mixtral 8x7B LoRA fine-tuning):
model = load("mistralai/Mixtral-8x7B-v0.1")

# Convert MoE layers to LoRA
for layer in model.layers[-4:]:  # Last 4 layers
    # Each layer has MoE with 8 experts
    layer.mlp.experts = LoRASwitchLinear.from_base(layer.mlp.experts, r=16)

# Trainable parameters:
# Standard MoE fine-tuning: 8 experts × (d² per expert) × 4 layers
# LoRA MoE: 8 experts × (2dr per expert) × 4 layers  (256x reduction with r=8, d=4096)
```

**Benefits**:
- **Massive parameter reduction**: Same LoRA benefits per expert
- **Expert specialization**: Each expert adapts independently
- **MoE-aware**: Respects router decisions during training

**Used in**: Mixtral, DeepSeek-MoE, Qwen-MoE, DBRX, Jamba

---

#### LoRA for Embeddings

**Low-rank adaptation** for embedding layers.

```python
class LoRAEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, r=8, scale=20.0):
        # Frozen pretrained embeddings
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

        # LoRA parameters
        self.lora_a = mx.zeros((r, num_embeddings))
        self.lora_b = mx.zeros((embedding_dim, r))
        self.scale = scale / r

    def __call__(self, indices):
        # Frozen embedding lookup
        emb = self.embedding(indices)  # [B, L, embedding_dim]

        # LoRA path
        # One-hot encode indices (or use gather)
        one_hot = mx.zeros((indices.shape[0], indices.shape[1], self.lora_a.shape[1]))
        # ... set one_hot ...

        lora_out = (one_hot @ self.lora_a.T) @ self.lora_b.T

        return emb + self.scale * lora_out

# Usage: Adapt embeddings for domain-specific vocabulary
# Example: Medical domain where "aspirin", "ibuprofen" need different representations
```

**Use Cases**:
- Domain adaptation (medical, legal, etc.)
- Language-specific fine-tuning
- Vocabulary extension

---

#### LoRA Merging and Fusion

**Combining LoRA adapters** after training.

```python
def merge_lora_into_base(model):
    """
    Merge LoRA weights into base model for deployment.

    W' = W + BA  (fused)

    Benefit: No runtime overhead after merge!
    """
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            # Compute LoRA delta
            lora_delta = (module.lora_b @ module.lora_a) * module.scale

            # Add to frozen weights
            module.linear.weight += lora_delta

            # Replace with standard linear (no LoRA overhead)
            model.update_module(name, module.linear)

    return model

# Example:
model_lora = train_lora(model, dataset)
model_merged = merge_lora_into_base(model_lora)

# model_merged has same performance as model_lora
# but no LoRA computation overhead!

# Multi-adapter fusion:
def fuse_multiple_loras(base_model, lora_adapters, weights):
    """
    Combine multiple LoRA adapters with weights.

    W' = W + Σᵢ wᵢ * BᵢAᵢ

    Use case: Multi-task model from specialist adapters
    """
    for name, module in base_model.named_modules():
        if isinstance(module, nn.Linear):
            delta = mx.zeros_like(module.weight)

            for adapter, weight in zip(lora_adapters, weights):
                adapter_module = get_module(adapter, name)
                if isinstance(adapter_module, LoRALinear):
                    lora_delta = (adapter_module.lora_b @ adapter_module.lora_a) * adapter_module.scale
                    delta += weight * lora_delta

            module.weight += delta

    return base_model

# Example: Fuse 3 specialist adapters
# 50% math, 30% code, 20% general
model_fused = fuse_multiple_loras(
    base_model,
    [math_adapter, code_adapter, general_adapter],
    [0.5, 0.3, 0.2]
)
```

---

#### LoRA Training Configuration

**Typical hyperparameters** for LoRA fine-tuning.

```python
# LoRA configuration
lora_config = {
    "rank": 16,                # r: rank (4-64, higher = more capacity)
    "scale": 32.0,             # α: scaling factor (typically 2r)
    "dropout": 0.05,           # LoRA path dropout (0-0.1)
    "num_layers": 16,          # Number of layers to adapt (from end)

    # Layer selection (which matrices to adapt)
    "keys": [
        "self_attn.q_proj",    # Query (important!)
        "self_attn.v_proj",    # Value (important!)
        # "self_attn.k_proj",  # Key (optional)
        # "self_attn.o_proj",  # Output (optional)
        # "mlp.gate_proj",     # MLP (optional, adds capacity)
        # "mlp.up_proj",
        # "mlp.down_proj",
    ],
}

# Training configuration
training_config = {
    "learning_rate": 1e-4,     # Higher than full fine-tuning (1e-5)
    "batch_size": 4,           # Can be larger (LoRA uses less memory)
    "gradient_accumulation": 4,
    "num_epochs": 3,
    "warmup_steps": 100,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
}

# Memory comparison (Llama 3 8B):
# Full fine-tuning: ~80GB GPU memory
# LoRA (r=16, 4 layers): ~24GB GPU memory
# LoRA (r=8, 16 layers): ~28GB GPU memory
```

**Rank Selection Guide**:
```python
# Task complexity vs rank:
task_rank_guide = {
    "Simple classification": 4-8,
    "Instruction following": 8-16,
    "Complex reasoning": 16-32,
    "Domain adaptation": 32-64,
    "Full capability preservation": 64-128,
}

# Model size vs rank:
model_rank_guide = {
    "< 1B params": 4-8,
    "1-7B params": 8-16,
    "7-30B params": 16-32,
    "30-70B params": 32-64,
    "> 70B params": 64-128,
}
```

---

### 12. Pipeline Parallelism in Detail

Distributing model layers across multiple GPUs/devices for very large models.

```mermaid
graph TB
    subgraph "Pipeline Parallelism Architecture"
        Input[Input tokens] --> Rank2

        subgraph Rank2["Rank 2 (First in pipeline)"]
            Emb[Embedding Layer<br/>vocab × hidden]
            L0[Layers 0-10]
            Emb --> L0
        end

        subgraph Rank1["Rank 1 (Middle)"]
            L1[Layers 11-21]
        end

        subgraph Rank0["Rank 0 (Last in pipeline)"]
            L2[Layers 22-32]
            Norm[Final LayerNorm]
            LMHead[LM Head<br/>hidden × vocab]
            L2 --> Norm
            Norm --> LMHead
        end

        L0 -->|Send activations| L1
        L1 -->|Send activations| L2
        LMHead --> Output[Logits]
    end

    style Rank2 fill:#e1f5ff
    style Rank1 fill:#ffe1e1
    style Rank0 fill:#e1ffe1
```

**Implementation**:
```python
class PipelineMixin:
    """
    Mixin for pipeline parallelism support.

    Key insight: Reverse rank ordering
    - Rank 0 = last layers (has most memory for LM head)
    - Rank N-1 = first layers (embedding)
    """

    def init_pipeline(self, rank, world_size):
        """
        Initialize pipeline parallelism.

        Args:
            rank: Current GPU rank (0 to world_size-1)
            world_size: Total number of GPUs
        """
        self.rank = rank
        self.world_size = world_size

        total_layers = len(self.layers)
        layers_per_rank = total_layers // world_size

        # Reverse ordering: rank 0 = last layers
        # This puts LM head on rank 0 which typically has more memory
        start_layer = (world_size - rank - 1) * layers_per_rank
        end_layer = start_layer + layers_per_rank

        # Handle remainder layers
        if rank == world_size - 1:
            end_layer = total_layers

        self.layer_indices = list(range(start_layer, end_layer))

        print(f"Rank {rank}: Layers {start_layer}-{end_layer-1}")

        # Only keep layers for this rank
        self.layers = [self.layers[i] for i in self.layer_indices]

        # Communication
        self.is_first_rank = (rank == world_size - 1)  # Reversed!
        self.is_last_rank = (rank == 0)

    def forward_pipeline(self, x, cache=None):
        """
        Forward pass with pipeline communication.
        """
        if self.is_first_rank:
            # First rank: apply embedding
            x = self.embed_tokens(x)
        else:
            # Receive from previous rank
            x = self.receive_from_rank(self.rank + 1)

        # Process layers on this rank
        if cache is None:
            cache = [None] * len(self.layers)

        for i, (layer, c) in enumerate(zip(self.layers, cache)):
            x = layer(x, mask=None, cache=c)

        if self.is_last_rank:
            # Last rank: apply norm and LM head
            x = self.norm(x)
            logits = self.lm_head(x)
            return logits
        else:
            # Send to next rank
            self.send_to_rank(self.rank - 1, x)
            return None

# Example: 3 ranks, 36 layers
# Rank 2: Embedding + Layers 0-11   (12 layers)
# Rank 1: Layers 12-23              (12 layers)
# Rank 0: Layers 24-35 + Norm + LM Head (12 layers)

# Usage:
model = Model(args)
model.init_pipeline(rank=mx.distributed.rank(), world_size=mx.distributed.world_size())

# Forward pass handles communication automatically
logits = model.forward_pipeline(input_ids)
```

**Communication Primitives**:
```python
def send_to_rank(target_rank, tensor):
    """
    Send tensor to target rank.

    Uses point-to-point communication.
    """
    mx.distributed.send(tensor, dst=target_rank)

def receive_from_rank(source_rank):
    """
    Receive tensor from source rank.
    """
    tensor = mx.distributed.recv(src=source_rank)
    return tensor

# Optimizations:
def send_async(target_rank, tensor):
    """
    Non-blocking send for overlap with computation.
    """
    handle = mx.distributed.isend(tensor, dst=target_rank)
    return handle

def receive_async(source_rank, shape, dtype):
    """
    Non-blocking receive.
    """
    buffer = mx.zeros(shape, dtype=dtype)
    handle = mx.distributed.irecv(buffer, src=source_rank)
    return buffer, handle
```

**Microbatching for Higher Throughput**:
```mermaid
graph LR
    subgraph "Naive Pipeline (Bubbles)"
        R2A[Rank 2<br/>Batch 1] --> R1A[Rank 1<br/>Batch 1]
        R1A --> R0A[Rank 0<br/>Batch 1]
        R0A --> R2B[Rank 2<br/>Batch 2]

        style R2A fill:#e1ffe1
        style R1A fill:#e1ffe1
        style R0A fill:#e1ffe1
        style R2B fill:#ffe1e1
    end

    subgraph "Microbatching (Reduced Bubbles)"
        M2A[Rank 2<br/>Micro 1] --> M1A[Rank 1<br/>Micro 1]
        M2A -.-> M2B[Rank 2<br/>Micro 2]
        M1A --> M0A[Rank 0<br/>Micro 1]
        M1A -.-> M2B
        M2B --> M1B[Rank 1<br/>Micro 2]
        M0A -.-> M1B

        style M2A fill:#e1ffe1
        style M1A fill:#e1ffe1
        style M0A fill:#e1ffe1
        style M2B fill:#fff5e1
        style M1B fill:#fff5e1
    end
```

```python
def forward_pipeline_microbatching(model, input_ids, num_microbatches=4):
    """
    Pipeline with microbatching to reduce bubbles.

    Split batch into microbatches, pipeline them.
    """
    batch_size = input_ids.shape[0]
    microbatch_size = batch_size // num_microbatches

    outputs = []

    for i in range(num_microbatches):
        start = i * microbatch_size
        end = start + microbatch_size
        microbatch = input_ids[start:end]

        # Process microbatch (overlaps with other ranks' microbatches)
        output = model.forward_pipeline(microbatch)

        if model.is_last_rank:
            outputs.append(output)

    if model.is_last_rank:
        return mx.concatenate(outputs, axis=0)
    else:
        return None

# Efficiency:
# Naive pipeline: 33% utilization (1/3 ranks active)
# Microbatching (4 microbatches): ~75% utilization
# Microbatching (8 microbatches): ~85% utilization
```

**Memory Distribution**:
```python
# DeepSeek-V3 671B example:
# 3 GPUs, each 80GB

# Layer distribution:
layers_per_rank = 671 / 3 ≈ 224 layers each

# Memory breakdown per rank:
memory_usage = {
    "Rank 0 (last)": {
        "Layers 448-671": 60,  # GB
        "Final norm": 0.01,
        "LM head": 18,         # hidden × vocab (huge!)
        "Optimizer states": 1,
        "Activations": 0.5,
        "Total": 79.51,        # GB
    },
    "Rank 1 (middle)": {
        "Layers 224-447": 60,  # GB
        "Optimizer states": 1,
        "Activations": 0.5,
        "Total": 61.5,         # GB (more headroom)
    },
    "Rank 2 (first)": {
        "Embedding": 12,       # vocab × hidden
        "Layers 0-223": 60,    # GB
        "Optimizer states": 1,
        "Activations": 0.5,
        "Total": 73.5,         # GB
    },
}

# Reverse ordering ensures rank 0 can fit LM head!
```

**Current Status in MLX-LM**:
```python
# Implemented: Basic pipeline support
# Models with pipeline: DeepSeek-V3 (experimental)
# Future: Microbatching, gradient accumulation across pipeline

# Usage:
export MLX_DISTRIBUTED_ENABLE=1
export MLX_DISTRIBUTED_WORLD_SIZE=3

# Rank 0:
python -m mlx_lm.generate --model deepseek-ai/DeepSeek-V3 --rank 0

# Rank 1:
python -m mlx_lm.generate --model deepseek-ai/DeepSeek-V3 --rank 1

# Rank 2:
python -m mlx_lm.generate --model deepseek-ai/DeepSeek-V3 --rank 2
```

---

## Implementation Guidelines

### Adding a New Model

1. **Create Model File**: `../../mlx_lm/models/your_model.py`

2. **Define ModelArgs**:
```python
from dataclasses import dataclass
from .base import BaseModelArgs

@dataclass
class ModelArgs(BaseModelArgs):
    # Standard fields
    hidden_size: int = 4096
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8  # GQA
    intermediate_size: int = 11008
    vocab_size: int = 32000

    # Custom fields
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5

    # Optional
    rope_scaling: dict = None

    @classmethod
    def from_dict(cls, params):
        return cls(**{
            k: v for k, v in params.items()
            if k in inspect.signature(cls).parameters
        })
```

3. **Implement Components**:
```python
import mlx.core as mx
import mlx.nn as nn
from .base import scaled_dot_product_attention

class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.hidden_size // self.n_heads
        self.scale = self.head_dim ** -0.5

        # Projections
        self.q_proj = nn.Linear(args.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, args.hidden_size, bias=False)

        # RoPE
        self.rope = nn.RoPE(
            self.head_dim,
            traditional=args.rope_traditional,
            base=args.rope_theta,
        )

    def __call__(self, x, mask=None, cache=None):
        B, L, D = x.shape

        # Project
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)

        # RoPE
        q = self.rope(q)
        k = self.rope(k)

        # Attention
        output = scaled_dot_product_attention(q, k, v, self.scale, mask, cache)

        # Output
        output = output.reshape(B, L, -1)
        return self.o_proj(output)

class MLP(nn.Module):
    def __init__(self, args: ModelArgs):
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        self.self_attn = Attention(args)
        self.mlp = MLP(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x, mask=None, cache=None):
        # Pre-norm attention
        r = self.self_attn(self.input_layernorm(x), mask, cache)
        h = x + r

        # Pre-norm MLP
        r = self.mlp(self.post_attention_layernorm(h))
        return h + r

class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [TransformerBlock(args) for _ in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, inputs, cache=None):
        x = self.embed_tokens(inputs)

        mask = None  # create_attention_mask as needed

        if cache is None:
            cache = [None] * len(self.layers)

        for i, layer in enumerate(self.layers):
            x = layer(x, mask, cache[i])

        return self.norm(x)
```

4. **Register Model**:
Edit `../../mlx_lm/models/__init__.py`:
```python
from .your_model import Model as YourModel, ModelArgs as YourModelArgs

MODEL_MAPPING = {
    # ...
    "your_model": (YourModel, YourModelArgs),
}
```

5. **Test**:
```python
from mlx_lm import load, generate

model, tokenizer = load("your-org/your-model")
response = generate(model, tokenizer, "Test prompt", max_tokens=100)
print(response)
```

### Best Practices

1. **Use Infrastructure**:
   - `base.py` for masks and attention
   - `cache.py` for caching
   - `rope_utils.py` for RoPE variants
   - `switch_layers.py` for MoE

2. **Implement `sanitize()`**:
```python
def sanitize(self):
    # Remove unused weights (e.g., RoPE inv_freq)
    # Transpose weights if needed
    # Consolidate expert weights
```

3. **Implement `make_cache()` if needed**:
```python
def make_cache(self):
    if self.has_sliding_window:
        return [RotatingKVCache(...) for _ in self.layers]
    else:
        return [KVCache(...) for _ in self.layers]
```

4. **Support Quantization**:
   - Use `nn.Linear` (auto-quantizable)
   - Implement `to_quantized()` for custom layers
   - Test with `mlx_lm.convert --quantize`

5. **Document**:
   - Add docstrings
   - Note any special config requirements
   - Document any departures from paper/reference

---

## Model Evolution Patterns

### Pattern 1: Architecture Refinement

```
GPT-2 (2024-06) → GPT-BigCode (2024-05) → GPT-NeoX (2024-07)
  Learned Pos     Multi-Query          Parallel Attn+MLP
  LayerNorm       Large Context        RoPE
```

### Pattern 2: MoE Addition

```
Qwen2 (2024-02) → Qwen2-MoE (2024-04) → Qwen3-MoE (2025-04)
  Dense           8 experts, top-2       Enhanced routing
```

### Pattern 3: Vision-Language Expansion

```
Qwen2 (2024-02) → Qwen2-VL (2025-08) → Qwen3-VL (2025-10) → Qwen3-VL-MoE (2025-10)
  Text only       + Vision              Enhanced           + MoE
```

### Pattern 4: Context Extension

```
Phi-3 (2024-04)
  4K context → 128K context (SuScaledRoPE)

Llama3
  8K context → 128K context (Llama3RoPE)
```

### Pattern 5: Hybrid Evolution

```
Gemma (2024-02) → Gemma2 (2024-06) → Griffin (2024-07) → Gemma3n (2025-06)
  Standard        Sliding window     RG-LRU+LocalAttn    Griffin-based
```

### Pattern 6: SSM Progression

```
Mamba (2024-09) → Mamba2 (2025-09) → Jamba (2025-10)
  Selective SSM    SSD + Metal       + Attention + MoE
```

---

## Conclusion

MLX-LM represents a comprehensive and rapidly evolving ecosystem of language model architectures. From classic transformers (GPT-2) to cutting-edge hybrids (Jamba, Griffin), from standard dense models to extreme quantization (BitNet), and from small efficient models (Phi) to massive models requiring pipeline parallelism (DeepSeek-V3), the library covers the full spectrum of modern LLM architectures.

### Key Trends

1. **Efficiency Focus**: BitNet, MLA, MoE
2. **Long Context**: RoPE scaling, sliding windows
3. **Hybrid Approaches**: SSM + Attention combinations
4. **Quantization**: 4/8-bit standard, 1.58-bit experimental
5. **Specialization**: Code, vision-language, domain-specific

### Future Directions

- More hybrid architectures (SSM + Attention)
- Advanced quantization (sub-1-bit?)
- Better long context methods
- Efficient fine-tuning support
- Enhanced multi-modal capabilities
- Improved pipeline parallelism

---

**Total Architectures**: 50+ families, 98 files
**Lines of Code**: ~70,000+
**Timeline**: 2024-01 to 2025-11 (23 months)
**Commit Rate**: ~4 new models/month average

---

*This document provides a comprehensive overview of MLX-LM model architectures. For implementation details, refer to individual model files. For usage examples, see the MLX-LM documentation.*
