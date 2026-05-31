#!/usr/bin/env python3
"""
Estimate how many MLX operations happen per token.

This helps estimate CGo call overhead in Go.
If Go has 50ns per CGo call and 100 operations per token,
that's 5μs overhead per token, which at 4.7ms per token is ~0.1% overhead.

But if operations don't batch well, the overhead compounds.
"""

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import cache as cache_module

print("=" * 60)
print("ESTIMATING MLX OPERATIONS PER TOKEN")
print("=" * 60)

print("\nLoading model...")
model_path = "mlx-community/Llama-3.2-1B-Instruct-4bit"
model, tokenizer = load(model_path)

prompt_tokens = mx.array([1, 2, 3])  # Dummy prompt
prompt_cache = cache_module.make_prompt_cache(model)

# Prefill
logits = model(prompt_tokens[None], cache=prompt_cache)
current_token = mx.argmax(logits[:, -1, :], axis=-1)
mx.eval(current_token)

print("\nManual operation count for one token generation:")
print("=" * 60)

print("\nModel forward pass (per layer):")
print("  Attention:")
print("    1. input_layernorm(x)")
print("    2. q_proj(x)")
print("    3. k_proj(x)")
print("    4. v_proj(x)")
print("    5. reshape Q")
print("    6. reshape K")
print("    7. reshape V")
print("    8. transpose Q")
print("    9. transpose K")
print("   10. transpose V")
print("   11. rope(Q)")
print("   12. rope(K)")
print("   13. cache.update(K, V)")
print("   14. scaled_dot_product_attention (fused)")
print("   15. transpose output")
print("   16. reshape output")
print("   17. o_proj(output)")
print("   18. residual add (x + attn)")
print("\n  MLP:")
print("   19. post_attention_layernorm(h)")
print("   20. gate_proj(h)")
print("   21. silu(gate)")
print("   22. up_proj(h)")
print("   23. multiply (activated * up)")
print("   24. down_proj(combined)")
print("   25. residual add (h + mlp)")

ops_per_layer = 25
num_layers = len(model.model.layers)
total_layer_ops = ops_per_layer * num_layers

print(f"\nPer layer: ~{ops_per_layer} operations")
print(f"For {num_layers} layers: ~{total_layer_ops} operations")

print("\nPost-model operations:")
print("  26. final_norm(x)")
print("  27. lm_head(x) or embed.as_linear(x)")
print("  28. slice [:, -1, :]")
print("  29. subtract (for logprobs)")
print("  30. logsumexp (for logprobs)")
print("  31. argmax (for sampling)")

post_ops = 6
total_ops = total_layer_ops + post_ops

print(f"\nPost-model: ~{post_ops} operations")
print(f"\nTOTAL: ~{total_ops} high-level operations per token")

print("\n" + "=" * 60)
print("CGO OVERHEAD ESTIMATION FOR GO")
print("=" * 60)

cgo_call_time_ns = 50  # Conservative estimate: 50ns per CGo call
print(f"\nAssumptions:")
print(f"  - CGo call overhead: {cgo_call_time_ns}ns per call")
print(f"  - Operations per token: {total_ops}")
print(f"  - Each operation = 1 CGo call (worst case)")

total_cgo_overhead_us = (total_ops * cgo_call_time_ns) / 1000
print(f"\nWorst case (1 CGo call per op): {total_cgo_overhead_us:.1f}μs per token")

# From profiling, we know Python takes ~2.5ms per token on 1B model
python_time_ms = 2.5
python_time_us = python_time_ms * 1000

cgo_overhead_pct = (total_cgo_overhead_us / python_time_us) * 100
print(f"\nIf Python takes {python_time_ms}ms per token:")
print(f"  CGo overhead: {total_cgo_overhead_us:.1f}μs")
print(f"  Percentage: {cgo_overhead_pct:.2f}%")

print("\nBut this assumes ONLY ONE CGo call per operation!")
print("In reality, each operation might involve multiple CGo calls:")
print("  - Create operation node")
print("  - Set parameters")
print("  - Return result")
print("  - Get shape/dtype")

multiplier = 3  # Assume 3 CGo calls per operation on average
realistic_cgo_us = total_cgo_overhead_us * multiplier
realistic_pct = (realistic_cgo_us / python_time_us) * 100

print(f"\nMore realistic (3 CGo calls per op): {realistic_cgo_us:.1f}μs per token")
print(f"  Percentage: {realistic_pct:.2f}%")

print("\n" + "=" * 60)
print("OVERHEAD BREAKDOWN ESTIMATE")
print("=" * 60)

# For 3B model at 211 tok/s (Python) vs 169 tok/s (Go)
python_time_3B_ms = 1000 / 211
go_time_3B_ms = 1000 / 169
overhead_ms = go_time_3B_ms - python_time_3B_ms
overhead_pct_measured = ((go_time_3B_ms / python_time_3B_ms) - 1) * 100

print(f"\nMeasured (3B model):")
print(f"  Python: {python_time_3B_ms:.2f}ms per token ({211} tok/s)")
print(f"  Go:     {go_time_3B_ms:.2f}ms per token ({169} tok/s)")
print(f"  Overhead: {overhead_ms:.2f}ms ({overhead_pct_measured:.1f}%)")

# Estimate CGo contribution
# 3B model is ~2x the size of 1B, but CGo overhead doesn't scale with model size
# It scales with number of operations, which is similar
estimated_cgo_overhead_ms = realistic_cgo_us / 1000  # Convert to ms
estimated_cgo_contribution_pct = (estimated_cgo_overhead_ms / overhead_ms) * 100

print(f"\nEstimated CGo overhead: {estimated_cgo_overhead_ms:.3f}ms")
print(f"  Accounts for {estimated_cgo_contribution_pct:.1f}% of the {overhead_ms:.2f}ms gap")

if estimated_cgo_contribution_pct < 50:
    print(f"\n⚠️  CGo overhead alone doesn't explain the 25% gap!")
    print(f"    Other factors must contribute {overhead_ms - estimated_cgo_overhead_ms:.2f}ms")
    print(f"    Likely sources:")
    print(f"      - Memory management differences")
    print(f"      - Array creation/copying")
    print(f"      - Graph construction overhead")
    print(f"      - Eval() implementation differences")
else:
    print(f"\n✓ CGo overhead could explain most of the gap")

print("\n" + "=" * 60)
print("RECOMMENDATIONS")
print("=" * 60)

print("\n1. PROFILE to get actual CGo call counts")
print("   - Add instrumentation to count CGo crossings")
print("   - Measure actual time in CGo vs pure Go vs C++")

print("\n2. If CGo is significant, BATCH operations")
print("   - Combine: slice + subtract + logsumexp → single C function")
print("   - Combine: forward + slice + logprobs → single C function")
print("   - This could reduce {total_ops} calls to ~{num_layers + 5}")

print("\n3. If CGo is NOT significant, look elsewhere")
print("   - Memory allocations (use pprof -alloc_space)")
print("   - Array copying (check if views are working)")
print("   - Graph construction (compare graph sizes)")

print("\n4. Compare with Swift implementation")
print("   - Swift is at 208 tok/s (very close to Python)")
print("   - How does Swift handle C++ interop?")
print("   - Can Go adopt similar patterns?")

print("\n" + "=" * 60)
print("QUICK TEST FOR GO TEAM")
print("=" * 60)

print("\nAdd this to your Go code:")
print("""
```go
import "sync/atomic"

var cgoCallCount int64

// In your MLX wrapper, increment on each C call:
func wrapCGOCall(f func()) {
    atomic.AddInt64(&cgoCallCount, 1)
    f()
}

// After generating N tokens:
avgCallsPerToken := float64(cgoCallCount) / float64(numTokens)
fmt.Printf("Average CGo calls per token: %.0f\\n", avgCallsPerToken)
```
""")

print("\nIf you see >1000 calls per token, CGo overhead is significant.")
print("If you see <500 calls per token, look elsewhere for the overhead.")
