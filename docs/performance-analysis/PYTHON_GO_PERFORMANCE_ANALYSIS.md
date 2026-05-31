# Python vs Go MLX Performance Analysis

## Performance Metrics

| Implementation | Prompt tok/s | Generation tok/s | Peak Memory |
|----------------|--------------|------------------|-------------|
| **Python MLX** | ~1120 tok/s | ~487 tok/s | 0.75 GB |
| **Go MLX** | ~116 tok/s | ~116 tok/s | - |
| **Swift MLX** | ~213 tok/s | ~213 tok/s | - |

**Python is 4.2x faster than Go!**

## Root Cause: Why Go Does 2x More GPU Work

### GPU Execution Time Analysis

- **Python GPU execution**: ~2.76ms per token
- **Go GPU execution**: ~5.32ms per token
- **Conclusion**: Go is doing ~2x more GPU work

### Finding #1: Double-Buffering with async_eval()

**Python** (`generate.py:444-459`):
```python
# Start async eval for token N
mx.async_eval(y, logprobs)

while True:
    if n != max_tokens:
        # Start async eval for token N+1 BEFORE waiting for token N
        next_y, next_logprobs = _step(y)
        mx.async_eval(next_y, next_logprobs)

    if n == 0:
        # ONLY ONE SYNC EVAL - just wait for token N to finish
        mx.eval(y)

    # Return the already-evaluated token
    yield y.item(), logprobs

    # Move to next token
    y, logprobs = next_y, next_logprobs
    n += 1
```

**Key insight**: Python only calls `mx.eval()` ONCE (on the first iteration), then relies on the implicit synchronization from `async_eval()`. This creates a pipeline where token N+1 is computing while token N is being consumed.

**Go likely does**:
```go
// Synchronous pattern
logits = model.Forward(token)
mx.Eval(logits)  // EVAL #1

sampled = sample(logits)
mx.Eval(sampled)  // EVAL #2

return sampled
```

**Result**: Go calls `eval()` twice per token, Python calls it once (only on first token).

### Finding #2: Fused Attention

**Python** (`../../mlx_lm/models/base.py:130`):
```python
return mx.fast.scaled_dot_product_attention(
    queries, keys, values, scale=scale, mask=mask, sinks=sinks
)
```

This is a **single fused Metal kernel** that replaces:
1. Q @ K^T matmul
2. Scale multiplication
3. Mask application
4. Softmax
5. Scores @ V matmul

**5 operations → 1 kernel launch**

**Go should verify**: Are you using `mx.Fast().ScaledDotProductAttention()`?

### Finding #3: Compiled Sampling

**Python** (`sample_utils.py:274`):
```python
@partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)
def categorical_sampling(logits, temp):
    return mx.random.categorical(logits * (1 / temp))
```

All sampling functions are compiled and fused. No `eval()` calls inside sampling.

### Finding #4: No eval() in Model Forward Pass

**Searched all model code**: ZERO `mx.eval()` calls in the forward pass.

The entire model forward pass builds a **lazy computation graph**:
- Embedding → Attention → MLP → Output
- All operations are deferred until `mx.eval()` or `mx.async_eval()`

## Operation Count Analysis

### High-Level Operations per Forward Pass

From `../../scripts/analysis/count_operations.py`:
```
Total operations: 279

Operation breakdown:
  fast.rms_norm: 99        (2 per layer × 16 layers + 3 extra = 35, but counted per call)
  fast.rope: 96            (2 per layer × 16 layers × 3 = 96)
  fast.scaled_dot_product_attention: 48  (1 per layer × 16 = 16, but batched)
  zeros: 32
  logsumexp: 2
  argmax: 2
```

### Estimated Operations per Transformer Layer

From `../../scripts/analysis/trace_graph.py`:

**Attention block** (~13 high-level ops):
1. input_layernorm(x)
2-4. q_proj, k_proj, v_proj (3 linear ops)
5-7. reshape Q, K, V
8-10. transpose Q, K, V
11-12. rope(Q), rope(K)
13. **mx.fast.scaled_dot_product_attention** (FUSED - 1 op instead of 5)
14. transpose output
15. reshape output
16. o_proj
17. residual add

**MLP block** (~6 high-level ops):
1. post_attention_layernorm
2. gate_proj
3. silu
4. up_proj
5. multiply
6. down_proj
7. residual add

**But with fusion**: gate_proj + silu likely fused, multiply + down_proj might be fused.
**Actual kernels**: Could be as few as 4 instead of 6.

**Total per layer**: ~19-25 high-level operations
**For 16 layers**: ~400 operations
**Plus overhead**: embedding, final norm, lm_head, sampling = ~406 operations

### Actual GPU Kernels (After Fusion)

Python likely optimizes 400+ high-level operations down to ~200-300 actual GPU kernel launches through:
1. Kernel fusion (especially MLP)
2. Fast path for attention (single fused kernel)
3. Graph optimization
4. View operations for reshapes/transposes (no kernel launch)

## Reshape/Transpose Pattern

From `../../scripts/analysis/compare_reshape_transpose.py`:

**Python pattern per attention layer**:
```python
# Input: (B, L, D)
queries = q_proj(x)  # -> (B, L, n_heads * head_dim)
queries = queries.reshape(B, L, n_heads, -1)  # -> (B, L, n_heads, head_dim)
queries = queries.transpose(0, 2, 1, 3)  # -> (B, n_heads, L, head_dim)
queries = rope(queries)  # same shape
# ... attention ...
output = output.transpose(0, 2, 1, 3)  # -> (B, L, n_heads, head_dim)
output = output.reshape(B, L, -1)  # -> (B, L, n_heads * head_dim)
```

**8 reshape/transpose operations per layer** (but they're view operations, not kernels)
**128 total for 16 layers**

## MLP Implementation

**Python** (`../../mlx_lm/models/llama.py:119`):
```python
def __call__(self, x) -> mx.array:
    return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))
```

This is written as **one expression**, allowing MLX to:
1. Build the full computation graph
2. Fuse operations during graph optimization
3. Minimize kernel launches

**Go should check**: Is your MLP written as one expression or separate statements with intermediate variables?

## Recommendations for Go

### 1. CRITICAL: Implement Async Double-Buffering

```go
// Current (likely):
logits := model.Forward(token)
mx.Eval(logits)
sampled := sample(logits)
mx.Eval(sampled)  // ← Remove this!

// Better:
logits := model.Forward(token)
sampled := sample(logits)
mx.Eval(sampled)  // Only one eval

// Best (async double-buffer):
var nextToken, nextLogprobs mx.Array
for {
    if n > 0 {
        // Start computing next token BEFORE waiting for current
        nextToken, nextLogprobs = generateStep(prevToken)
        mx.AsyncEval(nextToken, nextLogprobs)
    }

    if n == 0 {
        // Only sync on first token
        mx.Eval(token)
    }

    // Use current token (already evaluated)
    yield token.Item()

    token = nextToken
    n++
}
```

**Impact**: Should reduce GPU time by ~2x

### 2. Use mx.Fast().ScaledDotProductAttention()

Replace:
```go
scores := mx.Matmul(queries, keys.T())
scores = mx.Multiply(scores, scale)
scores = mx.Add(scores, mask)
scores = mx.Softmax(scores)
output := mx.Matmul(scores, values)
```

With:
```go
output := mx.Fast().ScaledDotProductAttention(
    queries, keys, values, scale, mask,
)
```

**Impact**: ~5x fewer kernel launches in attention

### 3. Write MLP as One Expression

```go
// Instead of:
gate := mlp.gate_proj.Forward(x)
activated := nn.SiLU(gate)
up := mlp.up_proj.Forward(x)
combined := mx.Multiply(activated, up)
output := mlp.down_proj.Forward(combined)

// Do:
output := mlp.down_proj.Forward(
    mx.Multiply(
        nn.SiLU(mlp.gate_proj.Forward(x)),
        mlp.up_proj.Forward(x),
    ),
)
```

**Impact**: Enables kernel fusion, fewer launches

### 4. Never Call Eval() Inside Model Forward

The entire forward pass should build a computation graph without any `mx.Eval()` calls. Only eval at the end of generation step.

### 5. Use mx.Compile() for Sampling

If Go MLX supports it, compile sampling functions:
```go
sampler := mx.Compile(func(logprobs mx.Array, temp float32) mx.Array {
    return mx.Random.Categorical(mx.Multiply(logprobs, 1.0/temp))
})
```

## Summary

| Issue | Python | Go (likely) | Fix |
|-------|--------|-------------|-----|
| eval() calls/token | 1 | 2 | Async double-buffer |
| Attention | Fused SDPA | Separate ops? | Use Fast.SDPA |
| MLP fusion | One expression | Separate? | Write as one expression |
| Sampling | Compiled | Not compiled? | Use mx.Compile |
| eval() in model | None | Unknown | Remove all |

**Expected speedup**: 2-4x if all optimizations are applied.

## Testing

Run the analysis scripts:
```bash
# Count high-level operations
python3 ../../scripts/analysis/count_operations.py

# Analyze computation graph
python3 ../../scripts/analysis/trace_graph.py

# Compare reshape/transpose patterns
python3 ../../scripts/analysis/compare_reshape_transpose.py
```

## Performance Reporting

Python MLX already has excellent performance reporting (enabled by default):

```bash
python3 -m mlx_lm generate \
  --model='mlx-community/Llama-3.2-1B-Instruct-4bit' \
  --prompt='Hello' \
  --max-tokens=50
```

Output:
```
==========
[Generated text]
==========
Prompt: 41 tokens, 1119.603 tokens-per-sec
Generation: 70 tokens, 487.327 tokens-per-sec
Peak memory: 0.753 GB
```

The reporting is in `mlx_lm/generate.py:770-778`.
