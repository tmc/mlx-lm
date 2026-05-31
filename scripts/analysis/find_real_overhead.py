#!/usr/bin/env python3
"""
Find the real source of the 25% overhead.

The slicing test showed only 2% overhead, so the 25% gap must be elsewhere.
"""

import time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import cache as cache_module

print("=" * 60)
print("FINDING THE REAL 25% OVERHEAD")
print("=" * 60)

print("\nLoading model...")
model_path = "mlx-community/Llama-3.2-1B-Instruct-4bit"
model, tokenizer = load(model_path)

prompt = "Hello world, how are you today?"
prompt_tokens = mx.array(tokenizer.encode(prompt))

print(f"Prompt: {len(prompt_tokens)} tokens")

print("\n" + "=" * 60)
print("FULL GENERATION TEST - MEASURE EVERYTHING")
print("=" * 60)

# Number of tokens to generate
max_tokens = 50
times_breakdown = {
    'forward': [],
    'slice': [],
    'logprobs': [],
    'sample': [],
    'eval': [],
    'total': []
}

# Reset cache for clean test
prompt_cache = cache_module.make_prompt_cache(model)

# Prefill prompt
print("\nProcessing prompt...")
logits = model(prompt_tokens[None], cache=prompt_cache)
mx.eval(logits)

print(f"Generating {max_tokens} tokens...")

# Generation loop
current_token = mx.argmax(logits[:, -1, :], axis=-1)
mx.eval(current_token)

for i in range(max_tokens):
    t_start = time.perf_counter()

    # Forward pass
    t0 = time.perf_counter()
    logits = model(current_token[None], cache=prompt_cache)
    t1 = time.perf_counter()

    # Slice
    logits_last = logits[:, -1, :]
    t2 = time.perf_counter()

    # Logprobs
    logprobs = logits_last - mx.logsumexp(logits_last, keepdims=True)
    t3 = time.perf_counter()

    # Sample
    current_token = mx.argmax(logprobs, axis=-1)
    t4 = time.perf_counter()

    # Eval
    mx.eval(current_token)
    t5 = time.perf_counter()

    times_breakdown['forward'].append((t1 - t0) * 1000)
    times_breakdown['slice'].append((t2 - t1) * 1000)
    times_breakdown['logprobs'].append((t3 - t2) * 1000)
    times_breakdown['sample'].append((t4 - t3) * 1000)
    times_breakdown['eval'].append((t5 - t4) * 1000)
    times_breakdown['total'].append((t5 - t_start) * 1000)

print("\n" + "=" * 60)
print("BREAKDOWN OF TIME PER TOKEN (average)")
print("=" * 60)

for key in ['forward', 'slice', 'logprobs', 'sample', 'eval', 'total']:
    avg = sum(times_breakdown[key]) / len(times_breakdown[key])
    pct = (avg / times_breakdown['total'][0]) * 100 if times_breakdown['total'][0] > 0 else 0
    print(f"{key:12s}: {avg:7.3f}ms ({pct:5.1f}%)")

total_time = sum(times_breakdown['total'])
throughput = (max_tokens / total_time) * 1000
print(f"\nTotal time: {total_time:.1f}ms")
print(f"Throughput: {throughput:.1f} tokens/sec")

print("\n" + "=" * 60)
print("COMPARING WITH ASYNC_EVAL PATTERN")
print("=" * 60)

# Reset
prompt_cache = cache_module.make_prompt_cache(model)
logits = model(prompt_tokens[None], cache=prompt_cache)
mx.eval(logits)

print("\nUsing Python's async double-buffer pattern...")

times_async = []
current_token = mx.argmax(logits[:, -1, :], axis=-1)
mx.eval(current_token)

t_start_total = time.perf_counter()

for i in range(max_tokens):
    t_start = time.perf_counter()

    # Forward pass
    logits = model(current_token[None], cache=prompt_cache)
    logits_last = logits[:, -1, :]
    logprobs = logits_last - mx.logsumexp(logits_last, keepdims=True)
    next_token = mx.argmax(logprobs, axis=-1)

    # AsyncEval for next token (starts computation)
    mx.async_eval(next_token)

    # Only eval on first iteration (Python's pattern)
    if i == 0:
        mx.eval(next_token)

    current_token = next_token
    t_end = time.perf_counter()
    times_async.append((t_end - t_start) * 1000)

# Final eval to ensure last token is done
mx.eval(current_token)
t_end_total = time.perf_counter()

total_async = (t_end_total - t_start_total) * 1000
throughput_async = (max_tokens / total_async) * 1000

print(f"Total time: {total_async:.1f}ms")
print(f"Throughput: {throughput_async:.1f} tokens/sec")

print("\n" + "=" * 60)
print("COMPARISON")
print("=" * 60)

print(f"Synchronous eval():      {throughput:.1f} tok/s")
print(f"Async eval() (Python):   {throughput_async:.1f} tok/s")
print(f"Speedup from async:      {throughput_async/throughput:.2f}x")

print("\n" + "=" * 60)
print("HYPOTHESIS: WHAT ELSE COULD CAUSE 25% OVERHEAD?")
print("=" * 60)

print("\n1. Extra function call overhead in Go")
print("   - Go has more function call overhead than Python C extensions")
print("   - Each MLX operation might have wrapping overhead")

print("\n2. Memory allocation patterns")
print("   - Go's GC might be causing allocations")
print("   - Python might have better array reuse")

print("\n3. Cache management")
print("   - Check if Go is doing extra cache operations")
print("   - Python's KV cache updates might be more efficient")

print("\n4. Graph construction overhead")
print("   - Go might be building larger computation graphs")
print("   - Python might have better graph optimizations")

print("\n5. Eval() implementation differences")
print("   - Check if Go's eval() has extra overhead")
print("   - Python's eval() might be more optimized")

print("\n" + "=" * 60)
print("TEST: CACHE OVERHEAD")
print("=" * 60)

# Test if cache operations add overhead
print("\nTesting cache update overhead...")

prompt_cache = cache_module.make_prompt_cache(model)
test_token = mx.array([[1234]])

# With cache
times_with_cache = []
for _ in range(100):
    start = time.perf_counter()
    logits = model(test_token, cache=prompt_cache)
    mx.eval(logits)
    times_with_cache.append((time.perf_counter() - start) * 1000)

avg_with_cache = sum(times_with_cache) / len(times_with_cache)
print(f"With cache: {avg_with_cache:.3f}ms per forward pass")

# Without cache (fresh each time)
times_no_cache = []
for _ in range(100):
    fresh_cache = cache_module.make_prompt_cache(model)
    start = time.perf_counter()
    logits = model(test_token, cache=fresh_cache)
    mx.eval(logits)
    times_no_cache.append((time.perf_counter() - start) * 1000)

avg_no_cache = sum(times_no_cache) / len(times_no_cache)
print(f"Without cache (fresh): {avg_no_cache:.3f}ms per forward pass")

print(f"\nCache overhead: {avg_with_cache - avg_no_cache:.3f}ms ({avg_with_cache/avg_no_cache:.2f}x)")

print("\n" + "=" * 60)
print("RECOMMENDATIONS FOR GO")
print("=" * 60)

print("\n1. Profile Go code to find where time is spent")
print("   - Use pprof to identify hot paths")
print("   - Compare with Python's timings above")

print("\n2. Check function call overhead")
print("   - Ensure MLX Go bindings are efficient")
print("   - Minimize CGo crossings if applicable")

print("\n3. Verify cache implementation")
print("   - Compare cache update logic with Python")
print("   - Check for unnecessary copies")

print("\n4. Test with smaller model")
print("   - If gap remains 25%, it's overhead not compute")
print("   - If gap shrinks, it's memory bandwidth")

print("\n5. Compare graph sizes")
print("   - Print computation graph for both")
print("   - Look for extra operations in Go")
