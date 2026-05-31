#!/usr/bin/env python3
"""
Compare reshape/transpose patterns in Python vs Go.

This script examines exactly how Python MLX does reshapes and transposes
in the attention mechanism.
"""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

print("Loading model...")
model_path = "mlx-community/Llama-3.2-1B-Instruct-4bit"
model, tokenizer = load(model_path)

# Get first attention layer
attn = model.model.layers[0].self_attn

print("\n" + "=" * 60)
print("ATTENTION LAYER CONFIGURATION")
print("=" * 60)
print(f"n_heads: {attn.n_heads}")
print(f"n_kv_heads: {attn.n_kv_heads}")
print(f"head_dim: {attn.head_dim}")
print(f"scale: {attn.scale}")

# Simulate input
B, L, D = 1, 2, model.args.hidden_size
print(f"\nInput shape: ({B}, {L}, {D})")

# Create dummy input
x = mx.random.normal((B, L, D))

# Trace through the operations
print("\n" + "=" * 60)
print("ATTENTION FORWARD PASS")
print("=" * 60)

# QKV projections
queries = attn.q_proj(x)
keys = attn.k_proj(x)
values = attn.v_proj(x)

print(f"\n1. After QKV projections:")
print(f"   queries.shape: {queries.shape}")
print(f"   keys.shape: {keys.shape}")
print(f"   values.shape: {values.shape}")

# Reshape and transpose
# queries = queries.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
queries = queries.reshape(B, L, attn.n_heads, -1).transpose(0, 2, 1, 3)
keys = keys.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
values = values.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

print(f"\n2. After reshape + transpose:")
print(f"   queries.shape: {queries.shape}")
print(f"   keys.shape: {keys.shape}")
print(f"   values.shape: {values.shape}")

print(f"\n3. Detailed breakdown:")
print(f"   Original: (B={B}, L={L}, D={attn.n_heads * attn.head_dim})")
print(f"   Reshape: (B={B}, L={L}, n_heads={attn.n_heads}, head_dim={attn.head_dim})")
print(f"   Transpose(0,2,1,3): (B={B}, n_heads={attn.n_heads}, L={L}, head_dim={attn.head_dim})")

# RoPE
queries = attn.rope(queries)
keys = attn.rope(keys)

print(f"\n4. After RoPE:")
print(f"   queries.shape: {queries.shape}")
print(f"   keys.shape: {keys.shape}")

# Attention (we'll just check the shapes, not actually run SDPA)
print(f"\n5. Attention computation:")
print(f"   Uses: mx.fast.scaled_dot_product_attention")
print(f"   Input shapes:")
print(f"     queries: {queries.shape}")
print(f"     keys: {keys.shape}")
print(f"     values: {values.shape}")

# Simulate output shape
output_shape = (B, attn.n_heads, L, attn.head_dim)
print(f"   Output shape: {output_shape}")

# Final transpose and reshape
# output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
output_transposed_shape = (B, L, attn.n_heads, attn.head_dim)
output_final_shape = (B, L, attn.n_heads * attn.head_dim)

print(f"\n6. After attention:")
print(f"   transpose(0,2,1,3): {output_transposed_shape}")
print(f"   reshape: {output_final_shape}")

print("\n" + "=" * 60)
print("OPERATION COUNT PER ATTENTION LAYER")
print("=" * 60)
print("\nReshape/Transpose operations:")
print("  1. queries.reshape")
print("  2. queries.transpose")
print("  3. keys.reshape")
print("  4. keys.transpose")
print("  5. values.reshape")
print("  6. values.transpose")
print("  7. output.transpose")
print("  8. output.reshape")
print("\nTotal reshape/transpose: 8 per layer")
print(f"For {len(model.model.layers)} layers: {8 * len(model.model.layers)} reshape/transpose operations")

print("\n" + "=" * 60)
print("COMPARISON WITH GO")
print("=" * 60)
print("\nPython pattern:")
print("  1. Linear proj -> (B, L, n_heads * head_dim)")
print("  2. Reshape -> (B, L, n_heads, head_dim)")
print("  3. Transpose -> (B, n_heads, L, head_dim)")
print("  4. RoPE")
print("  5. SDPA (fused)")
print("  6. Transpose -> (B, L, n_heads, head_dim)")
print("  7. Reshape -> (B, L, n_heads * head_dim)")
print("  8. Output proj")

print("\nKey differences to check in Go:")
print("  - Are reshapes and transposes being done the same way?")
print("  - Are there extra copies being made?")
print("  - Is the final reshape necessary or can you keep it separate?")

# Check if reshapes and transposes are no-op or create copies
print("\n" + "=" * 60)
print("MEMORY LAYOUT ANALYSIS")
print("=" * 60)

test = mx.random.normal((2, 4, 8, 16))
print(f"\nOriginal array shape: {test.shape}")
print(f"Original array strides: {test.strides if hasattr(test, 'strides') else 'N/A'}")

reshaped = test.reshape(2, 4, 128)
print(f"\nAfter reshape(2, 4, 128):")
print(f"  shape: {reshaped.shape}")
print(f"  strides: {reshaped.strides if hasattr(reshaped, 'strides') else 'N/A'}")

transposed = test.transpose(0, 2, 1, 3)
print(f"\nAfter transpose(0, 2, 1, 3):")
print(f"  shape: {transposed.shape}")
print(f"  strides: {transposed.strides if hasattr(transposed, 'strides') else 'N/A'}")

print("\nNote: In MLX, reshapes and transposes are typically view operations")
print("(no data copy) until evaluation, unless the operation requires")
print("physical memory rearrangement.")

print("\n" + "=" * 60)
print("MLP OPERATION PATTERN")
print("=" * 60)

mlp = model.model.layers[0].mlp
print(f"\nMLP implementation:")
print("  down_proj(silu(gate_proj(x)) * up_proj(x))")
print("\nThis creates a computation graph:")
print("  1. gate = gate_proj(x)  - Linear")
print("  2. activated = silu(gate)  - Activation")
print("  3. up = up_proj(x)  - Linear")
print("  4. combined = activated * up  - Element-wise multiply")
print("  5. output = down_proj(combined)  - Linear")
print("\n5 operations, but MLX can fuse:")
print("  - gate_proj + silu might be fused")
print("  - multiply + down_proj might be fused")
print("  Result: Potentially 3 kernels instead of 5")

print("\n" + "=" * 60)
print("SUMMARY FOR GO IMPLEMENTATION")
print("=" * 60)
print("\nThings to verify in Go:")
print("1. Are you using mx.fast.ScaledDotProductAttention?")
print("   - This is CRITICAL - it replaces ~5 ops with 1 kernel")
print("\n2. Are reshape/transpose patterns identical?")
print("   - Python: linear -> reshape -> transpose")
print("   - Check if Go does the same")
print("\n3. Is MLP written as one expression or separate steps?")
print("   - Python: down(silu(gate(x)) * up(x))  [allows fusion]")
print("   - Go: Should be equivalent to allow fusion")
print("\n4. Are you calling eval() inside the forward pass?")
print("   - Python: NO eval() calls in model code")
print("   - Go: Should also avoid eval() until final result")
