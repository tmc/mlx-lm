#!/usr/bin/env python3
"""
Replication test for Go team.

This provides exact timings that Go should replicate to diagnose the gap.
"""

import time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import cache as cache_module

print("=" * 60)
print("GO REPLICATION TEST")
print("=" * 60)
print("\nThis test provides exact timings for Go to replicate.")
print("Compare your Go implementation against these numbers.")

print("\nLoading model...")
model_path = "mlx-community/Llama-3.2-3B-Instruct-4bit"
model, tokenizer = load(model_path)

prompt_tokens = mx.array(tokenizer.encode("Hello world"))
print(f"Prompt tokens: {len(prompt_tokens)}")

print("\n" + "=" * 60)
print("BASELINE: SINGLE TOKEN GENERATION")
print("=" * 60)

# Reset cache
prompt_cache = cache_module.make_prompt_cache(model)

# Prefill (don't time this)
logits = model(prompt_tokens[None], cache=prompt_cache)
current_token = mx.argmax(logits[:, -1, :], axis=-1)
mx.eval(current_token)

# Time single token
print("\nTiming single token generation (100 iterations)...")
times = []

for _ in range(100):
    start = time.perf_counter()

    # Full pipeline
    logits = model(current_token[None], cache=prompt_cache)
    logits_last = logits[:, -1, :]
    logprobs = logits_last - mx.logsumexp(logits_last, keepdims=True)
    current_token = mx.argmax(logprobs, axis=-1)
    mx.eval(current_token)

    elapsed = time.perf_counter() - start
    times.append(elapsed * 1000)

avg = sum(times) / len(times)
print(f"\n✓ Average time per token: {avg:.3f}ms")
print(f"✓ Throughput: {1000/avg:.1f} tokens/sec")

print("\n" + "=" * 60)
print("BREAKDOWN: INDIVIDUAL COMPONENTS")
print("=" * 60)

# Reset
prompt_cache = cache_module.make_prompt_cache(model)
logits = model(prompt_tokens[None], cache=prompt_cache)
current_token = mx.argmax(logits[:, -1, :], axis=-1)
mx.eval(current_token)

print("\nTesting each component separately (1000 iterations each)...")

# Test 1: Forward pass only
print("\n1. Forward pass only:")
times_forward = []
for _ in range(1000):
    start = time.perf_counter()
    logits = model(current_token[None], cache=prompt_cache)
    mx.eval(logits)
    times_forward.append((time.perf_counter() - start) * 1000)

avg_forward = sum(times_forward) / len(times_forward)
print(f"   Time: {avg_forward:.4f}ms")

# Test 2: Slice operation
print("\n2. Slice [:, -1, :]:")
test_logits = mx.random.normal((1, 2, 128256))
times_slice = []
for _ in range(1000):
    start = time.perf_counter()
    sliced = test_logits[:, -1, :]
    mx.eval(sliced)
    times_slice.append((time.perf_counter() - start) * 1000)

avg_slice = sum(times_slice) / len(times_slice)
print(f"   Time: {avg_slice:.4f}ms")

# Test 3: Logprobs computation
print("\n3. Logprobs (subtract + logsumexp):")
test_arr = mx.random.normal((1, 128256))
times_logprobs = []
for _ in range(1000):
    start = time.perf_counter()
    logprobs = test_arr - mx.logsumexp(test_arr, keepdims=True)
    mx.eval(logprobs)
    times_logprobs.append((time.perf_counter() - start) * 1000)

avg_logprobs = sum(times_logprobs) / len(times_logprobs)
print(f"   Time: {avg_logprobs:.4f}ms")

# Test 4: Sampling (argmax)
print("\n4. Sampling (argmax):")
times_sample = []
for _ in range(1000):
    start = time.perf_counter()
    sampled = mx.argmax(test_arr, axis=-1)
    mx.eval(sampled)
    times_sample.append((time.perf_counter() - start) * 1000)

avg_sample = sum(times_sample) / len(times_sample)
print(f"   Time: {avg_sample:.4f}ms")

# Test 5: eval() overhead
print("\n5. eval() overhead (on already computed array):")
pre_computed = mx.ones((1,))
mx.eval(pre_computed)  # Already evaluated
times_eval = []
for _ in range(1000):
    start = time.perf_counter()
    mx.eval(pre_computed)
    times_eval.append((time.perf_counter() - start) * 1000)

avg_eval = sum(times_eval) / len(times_eval)
print(f"   Time: {avg_eval:.4f}ms")

print("\n" + "=" * 60)
print("SUMMARY TABLE FOR GO COMPARISON")
print("=" * 60)

print(f"""
Component                  Python Time    Go Time (fill in)    Difference
---------                  -----------    -----------------    ----------
Forward pass               {avg_forward:7.4f}ms   _______ms            ______%
Slice [:, -1, :]           {avg_slice:7.4f}ms   _______ms            ______%
Logprobs computation       {avg_logprobs:7.4f}ms   _______ms            ______%
Sampling (argmax)          {avg_sample:7.4f}ms   _______ms            ______%
eval() overhead            {avg_eval:7.4f}ms   _______ms            ______%
---
Full pipeline              {avg:7.3f}ms   _______ms            ______%
""")

print("\n" + "=" * 60)
print("ANALYSIS")
print("=" * 60)

estimated_total = avg_forward + avg_slice + avg_logprobs + avg_sample + avg_eval
print(f"\nEstimated total (sum of parts): {estimated_total:.3f}ms")
print(f"Actual measured total: {avg:.3f}ms")
print(f"Difference: {avg - estimated_total:.3f}ms")

if avg < estimated_total:
    print("\n✓ Operations overlap (good! MLX is optimizing)")
else:
    print("\n⚠️ Operations don't overlap much (overhead present)")

print("\n" + "=" * 60)
print("INSTRUCTIONS FOR GO TEAM")
print("=" * 60)

print("""
1. Implement identical tests in Go
2. Fill in the \"Go Time\" column above
3. Identify which component(s) are slower
4. Focus optimization efforts there

Expected findings:
- If ALL components are ~20% slower: FFI overhead
- If Forward is much slower: Model/cache issue
- If Slice/Logprobs/Sample are slower: Operation overhead
- If eval() is slower: Synchronization issue

Example Go code:

```go
package main

import (
    "fmt"
    "time"
    "github.com/ml-explore/mlx-go/pkg/mlx"
)

func benchmarkForward(model *Model, cache Cache, token mlx.Array) time.Duration {
    start := time.Now()
    logits := model.Forward(token.Reshape(1, -1), cache)
    mlx.Eval(logits)
    return time.Since(start)
}

func benchmarkSlice(arr mlx.Array) time.Duration {
    // arr shape: (1, 2, 128256)
    start := time.Now()
    sliced := arr.Index(mlx.S(), -1, mlx.S())
    mlx.Eval(sliced)
    return time.Since(start)
}

// ... etc for each component
```
""")

print("\n" + "=" * 60)
print("EXPECTED OUTCOME")
print("=" * 60)

print("""
If Go matches Python on individual components but is slower overall:
→ The gap is in how components compose (async, pipelining)

If Go is slower on specific components:
→ Those are the optimization targets

If Go is uniformly 22% slower on everything:
→ Fundamental FFI overhead, need batching/optimization
""")
