#!/usr/bin/env python3
"""
Trace the MLX computation graph for a forward pass.

This uses MLX's graph simplification to see how many operations
are actually in the computation graph.
"""

import sys
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

print("Loading model...")
model_path = "mlx-community/Llama-3.2-1B-Instruct-4bit"
model, tokenizer = load(model_path)

prompt = "Hello"
prompt_tokens = mx.array(tokenizer.encode(prompt))

print(f"\nPrompt: '{prompt}' ({len(prompt_tokens)} tokens)")
print("=" * 60)

# Create cache
from mlx_lm.models import cache as cache_module
prompt_cache = cache_module.make_prompt_cache(model)

# Do a forward pass and get the output before evaluation
print("\n1. Forward pass (getting logits)...")
logits = model(prompt_tokens[None], cache=prompt_cache)
print(f"   Logits shape: {logits.shape}")
print(f"   Logits is an mx.array: {isinstance(logits, mx.array)}")

# Get logits for last token
logits_last = logits[:, -1, :]
print(f"   Last token logits shape: {logits_last.shape}")

# Compute log probabilities (what generate_step does)
logprobs = logits_last - mx.logsumexp(logits_last, keepdims=True)
print(f"   Logprobs shape: {logprobs.shape}")

# Sample (greedy for simplicity)
sampled = mx.argmax(logprobs, axis=-1)
print(f"   Sampled shape: {sampled.shape}")

print("\n2. Checking array dependencies...")

# Function to recursively count dependencies
def count_dependencies(arr, visited=None):
    if visited is None:
        visited = set()

    if not isinstance(arr, mx.array):
        return 0

    arr_id = id(arr)
    if arr_id in visited:
        return 0

    visited.add(arr_id)

    # Count this array
    count = 1

    # Get dependencies (inputs to this operation)
    if hasattr(arr, '__mlx_inputs__'):
        for inp in arr.__mlx_inputs__():
            count += count_dependencies(inp, visited)

    return count

# Try to introspect the graph
print(f"\n3. Analyzing computation graph structure...")

# Check if we can get graph info
print(f"   sampled type: {type(sampled)}")
print(f"   sampled dtype: {sampled.dtype}")
print(f"   sampled shape: {sampled.shape}")

# Try to use print_graph if available
if hasattr(mx, 'print_graph'):
    print("\n4. Graph structure (mx.print_graph):")
    mx.print_graph(sampled)
else:
    print("\n4. mx.print_graph not available")

# Check simplify if available
if hasattr(mx, 'simplify'):
    print("\n5. Simplifying graph...")
    simplified = mx.simplify(sampled)
    print(f"   Simplified type: {type(simplified)}")
else:
    print("\n5. mx.simplify not available")

# Evaluate and check
print("\n6. Evaluating...")
mx.eval(sampled)
print(f"   Token: {sampled.item()}")

# Now let's manually trace a single layer forward pass
print("\n" + "=" * 60)
print("MANUAL LAYER TRACE")
print("=" * 60)

# Get model details
print(f"\nModel type: {type(model)}")
print(f"Model has {len(model.model.layers)} layers")

# Trace through one layer manually
print("\nTracing through TransformerBlock operations:")
print("  Input -> x")
print("  1. input_layernorm(x)")
print("  2. q_proj(normed)")
print("  3. k_proj(normed)")
print("  4. v_proj(normed)")
print("  5. reshape queries")
print("  6. reshape keys")
print("  7. reshape values")
print("  8. transpose queries")
print("  9. transpose keys")
print("  10. transpose values")
print("  11. rope(queries)")
print("  12. rope(keys)")
print("  13. cache.update_and_fetch(keys, values)")
print("  14. scaled_dot_product_attention (FUSED)")
print("  15. transpose output")
print("  16. reshape output")
print("  17. o_proj(output)")
print("  18. x + attn_output (residual)")
print("  19. post_attention_layernorm(h)")
print("  20. gate_proj(normed)")
print("  21. up_proj(normed)")
print("  22. silu(gate)")
print("  23. gate * up")
print("  24. down_proj(mlp)")
print("  25. h + mlp_output (residual)")

print("\nPer layer: ~25 operations")
print(f"For {len(model.model.layers)} layers: ~{25 * len(model.model.layers)} operations")
print("\nPlus:")
print("  - Input embedding: 1")
print("  - Final norm: 1")
print("  - LM head: 1")
print("  - Logprobs computation: 2 (subtract + logsumexp)")
print("  - Sampling: 1 (argmax)")
print(f"\nEstimated total: ~{25 * len(model.model.layers) + 6} operations")

# Now let's check what Python actually reports for the model
print("\n" + "=" * 60)
print("CHECKING ACTUAL PYTHON IMPLEMENTATION")
print("=" * 60)

# Look at what operations happen in one transformer block
layer = model.model.layers[0]
print(f"\nFirst layer type: {type(layer)}")
print(f"Attention type: {type(layer.self_attn)}")
print(f"MLP type: {type(layer.mlp)}")

# Check MLP __call__ to see operation fusion
import inspect
mlp_source = inspect.getsource(layer.mlp.__call__)
print("\nMLP.__call__ source:")
print(mlp_source)

# Check if operations are fused
print("\nOperation fusion analysis:")
print("  MLP: down_proj(silu(gate_proj(x)) * up_proj(x))")
print("  This is ONE compound expression, likely fused by MLX")
print("  Actual GPU kernels: Could be as few as 3-4:")
print("    1. gate_proj + silu (fused)")
print("    2. up_proj")
print("    3. multiply")
print("    4. down_proj")
print("  Or even fewer with more aggressive fusion!")

print("\nAttention uses: mx.fast.scaled_dot_product_attention")
print("  This is a SINGLE fused kernel replacing:")
print("    - Q @ K^T matmul")
print("    - Scale")
print("    - Mask")
print("    - Softmax")
print("    - Output @ V matmul")
print("  5 operations -> 1 kernel")

print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)
print("\nPython MLX likely executes far fewer GPU kernels than")
print("the number of high-level operations due to:")
print("  1. Aggressive kernel fusion (especially in MLP)")
print("  2. Fast path for attention (single fused kernel)")
print("  3. Graph optimization before execution")
print("  4. Compiled sampling functions")
print("\nThe 850-900 operations you see in Go might be the")
print("PRE-OPTIMIZATION count. Python might optimize this down")
print("to 200-300 actual GPU kernel launches.")
