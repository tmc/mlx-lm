#!/usr/bin/env python3
"""
Test the impact of MLX compilation on actual generation performance.
"""

import time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import cache as cache_module

print("=" * 60)
print("TESTING COMPILATION IMPACT ON GENERATION")
print("=" * 60)

print("\nLoading model...")
model_path = "mlx-community/Llama-3.2-3B-Instruct-4bit"
model, tokenizer = load(model_path)

prompt = "Hello world"
prompt_tokens = mx.array(tokenizer.encode(prompt))
max_tokens = 50

def generate_tokens(enable_compilation=True):
    """Generate tokens with or without compilation."""
    if enable_compilation:
        mx.enable_compile()
    else:
        mx.disable_compile()

    # Reset cache
    prompt_cache = cache_module.make_prompt_cache(model)

    # Prefill
    logits = model(prompt_tokens[None], cache=prompt_cache)
    current_token = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(current_token)

    # Generate
    start = time.perf_counter()
    for i in range(max_tokens):
        logits = model(current_token[None], cache=prompt_cache)
        logits_last = logits[:, -1, :]
        logprobs = logits_last - mx.logsumexp(logits_last, keepdims=True)
        current_token = mx.argmax(logprobs, axis=-1)
        mx.eval(current_token)

    elapsed = time.perf_counter() - start
    return elapsed

print("\n" + "=" * 60)
print("TEST 1: WITH COMPILATION (default)")
print("=" * 60)

elapsed_compiled = generate_tokens(enable_compilation=True)
throughput_compiled = max_tokens / elapsed_compiled

print(f"Time: {elapsed_compiled:.3f}s")
print(f"Throughput: {throughput_compiled:.1f} tokens/sec")

print("\n" + "=" * 60)
print("TEST 2: WITHOUT COMPILATION")
print("=" * 60)

elapsed_uncompiled = generate_tokens(enable_compilation=False)
throughput_uncompiled = max_tokens / elapsed_uncompiled

print(f"Time: {elapsed_uncompiled:.3f}s")
print(f"Throughput: {throughput_uncompiled:.1f} tokens/sec")

# Re-enable for safety
mx.enable_compile()

print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

speedup = throughput_compiled / throughput_uncompiled
slowdown_pct = ((throughput_compiled / throughput_uncompiled) - 1) * 100

print(f"\nWith compilation:    {throughput_compiled:.1f} tok/s")
print(f"Without compilation: {throughput_uncompiled:.1f} tok/s")
print(f"Speedup from compilation: {speedup:.2f}x ({slowdown_pct:+.1f}%)")

print("\n" + "=" * 60)
print("ANALYSIS FOR GO")
print("=" * 60)

# Current gap: Go is 173 tok/s, Python is 211 tok/s
go_throughput = 173
python_throughput = 211
current_gap_pct = ((python_throughput / go_throughput) - 1) * 100

print(f"\nCurrent status:")
print(f"  Python: {python_throughput} tok/s")
print(f"  Go:     {go_throughput} tok/s")
print(f"  Gap:    {current_gap_pct:.1f}%")

if speedup > 1.1:
    print(f"\n⚠️  CRITICAL FINDING:")
    print(f"  Compilation provides {speedup:.2f}x speedup!")
    print(f"  This accounts for {slowdown_pct:.1f}% performance difference")

    if speedup > (python_throughput / go_throughput):
        print(f"\n✓ Compilation could FULLY EXPLAIN the gap!")
        print(f"  If Go compilation is disabled or ineffective,")
        print(f"  enabling it could bring Go to {go_throughput * speedup:.0f} tok/s")
    else:
        explained_pct = (slowdown_pct / current_gap_pct) * 100
        print(f"\n  Compilation explains ~{explained_pct:.0f}% of the {current_gap_pct:.1f}% gap")
        print(f"  Remaining gap: ~{current_gap_pct - slowdown_pct:.1f}%")
else:
    print(f"\n  Compilation provides minimal benefit ({speedup:.2f}x)")
    print(f"  The 22% gap must be from other factors")

print("\n" + "=" * 60)
print("ACTION ITEMS FOR GO TEAM")
print("=" * 60)

print("""
1. VERIFY compilation is enabled in Go MLX:

   func TestCompilation() {
       mlx.EnableCompile()

       // Test: Run same operation twice, second should be faster
       x := mlx.Ones([]int{1000, 1000})

       start := time.Now()
       for i := 0; i < 100; i++ {
           y := mlx.Add(x, x)
           mlx.Eval(y)
       }
       firstRun := time.Since(start)

       start = time.Now()
       for i := 0; i < 100; i++ {
           y := mlx.Add(x, x)
           mlx.Eval(y)
       }
       secondRun := time.Since(start)

       fmt.Printf("First: %v, Second: %v, Speedup: %.2fx\\n",
           firstRun, secondRun, float64(firstRun)/float64(secondRun))
   }

2. If compilation is disabled/not working in Go:
   - This could be THE ENTIRE 22% gap!
   - Fix: Call mlx.EnableCompile() at init
   - Verify it's actually compiling (not just no-op)

3. If compilation IS enabled and working:
   - The gap is from other factors (FFI overhead, etc.)
   - Continue with profiling approach
""")
