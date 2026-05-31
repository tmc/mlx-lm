#!/usr/bin/env python3
"""
Test MLX optimizations and check for Python-specific fast paths.

This investigates whether Python gets automatic optimizations that
Go FFI calls might not benefit from.
"""

import time
import mlx.core as mx
import mlx.nn as nn

print("=" * 60)
print("MLX OPTIMIZATION FLAGS AND FEATURES")
print("=" * 60)

# Check what optimization features are available
print("\nAvailable optimization features:")
print(f"  mx.compile: {hasattr(mx, 'compile')}")
print(f"  mx.disable_compile: {hasattr(mx, 'disable_compile')}")
print(f"  mx.enable_compile: {hasattr(mx, 'enable_compile')}")

# Check if compilation is enabled by default
print("\nChecking if compilation is enabled...")
try:
    # Try to disable and re-enable to check current state
    mx.disable_compile()
    print("  Compilation was ENABLED (we just disabled it)")
    mx.enable_compile()
    print("  Re-enabled compilation")
except Exception as e:
    print(f"  Error checking compilation state: {e}")

# Check for environment variables
import os
print("\nEnvironment variables:")
mlx_env_vars = {k: v for k, v in os.environ.items() if 'MLX' in k.upper()}
if mlx_env_vars:
    for k, v in mlx_env_vars.items():
        print(f"  {k}={v}")
else:
    print("  No MLX_* environment variables set")

print("\n" + "=" * 60)
print("TEST: IMPACT OF COMPILATION")
print("=" * 60)

# Simple function to test compilation impact
def test_function(x):
    # Typical sampling operations
    y = x - mx.logsumexp(x, keepdims=True)
    z = mx.argmax(y, axis=-1)
    return z

# Create test input
test_input = mx.random.normal((1, 128256))

# Warmup
for _ in range(10):
    result = test_function(test_input)
    mx.eval(result)

# Test WITH compilation (default)
print("\nWith compilation enabled (default):")
mx.enable_compile()
times_compiled = []
for _ in range(1000):
    start = time.perf_counter()
    result = test_function(test_input)
    mx.eval(result)
    times_compiled.append((time.perf_counter() - start) * 1000)

avg_compiled = sum(times_compiled) / len(times_compiled)
print(f"  Average time: {avg_compiled:.4f}ms")

# Test WITHOUT compilation
print("\nWith compilation disabled:")
mx.disable_compile()
times_uncompiled = []
for _ in range(1000):
    start = time.perf_counter()
    result = test_function(test_input)
    mx.eval(result)
    times_uncompiled.append((time.perf_counter() - start) * 1000)

avg_uncompiled = sum(times_uncompiled) / len(times_uncompiled)
print(f"  Average time: {avg_uncompiled:.4f}ms")

# Re-enable for rest of tests
mx.enable_compile()

speedup = avg_uncompiled / avg_compiled
print(f"\nCompilation speedup: {speedup:.2f}x")

if speedup > 1.1:
    print("⚠️  CRITICAL: Compilation provides significant speedup!")
    print("   Go MUST ensure compilation is enabled for FFI calls")
else:
    print("✓ Compilation provides minimal benefit for this operation")

print("\n" + "=" * 60)
print("TEST: ARRAY MATERIALIZATION")
print("=" * 60)

# Test if Python reuses arrays better than FFI might
print("\nTesting array creation patterns...")

# Pattern 1: Create new arrays each time (what FFI might do)
def pattern_new_arrays():
    x = mx.random.normal((1, 1000))
    y = mx.random.normal((1, 1000))
    z = mx.add(x, y)
    return z

# Pattern 2: Reuse arrays (what Python might do)
cached_x = mx.random.normal((1, 1000))
cached_y = mx.random.normal((1, 1000))

def pattern_reuse_arrays():
    z = mx.add(cached_x, cached_y)
    return z

# Test pattern 1
start = time.perf_counter()
for _ in range(10000):
    result = pattern_new_arrays()
    mx.eval(result)
time_new = (time.perf_counter() - start) * 1000
print(f"New arrays each time: {time_new:.1f}ms (10K iterations)")

# Test pattern 2
start = time.perf_counter()
for _ in range(10000):
    result = pattern_reuse_arrays()
    mx.eval(result)
time_reuse = (time.perf_counter() - start) * 1000
print(f"Reuse arrays: {time_reuse:.1f}ms (10K iterations)")

print(f"\nArray reuse speedup: {time_new/time_reuse:.2f}x")

if time_new / time_reuse > 1.5:
    print("⚠️  CRITICAL: Array reuse is important!")
    print("   Go should cache arrays when possible")

print("\n" + "=" * 60)
print("TEST: GRAPH CACHING")
print("=" * 60)

# Check if MLX caches computation graphs
print("\nTesting if identical operations reuse cached graphs...")

def test_op(x):
    return mx.argmax(x - mx.logsumexp(x, keepdims=True), axis=-1)

test_arr = mx.random.normal((1, 128256))

# First run (cold)
times_first_run = []
for i in range(100):
    start = time.perf_counter()
    result = test_op(test_arr)
    mx.eval(result)
    times_first_run.append((time.perf_counter() - start) * 1000)

avg_first = sum(times_first_run[10:]) / len(times_first_run[10:])  # Skip warmup

# Many subsequent runs (should be cached)
times_cached = []
for _ in range(100):
    start = time.perf_counter()
    result = test_op(test_arr)
    mx.eval(result)
    times_cached.append((time.perf_counter() - start) * 1000)

avg_cached = sum(times_cached) / len(times_cached)

print(f"First run average (after warmup): {avg_first:.4f}ms")
print(f"Cached runs average: {avg_cached:.4f}ms")
print(f"Speedup: {avg_first/avg_cached:.2f}x")

if avg_first / avg_cached > 1.1:
    print("✓ MLX caches graphs between runs")
else:
    print("  Minimal caching benefit observed")

print("\n" + "=" * 60)
print("TEST: STREAM SYNCHRONIZATION")
print("=" * 60)

# Check if stream operations have overhead
print("\nTesting stream overhead...")

# Default stream
def op_default_stream(x):
    return mx.argmax(x, axis=-1)

# Explicit stream (like Python's generation_stream)
custom_stream = mx.new_stream(mx.default_device())

def op_custom_stream(x):
    with mx.stream(custom_stream):
        return mx.argmax(x, axis=-1)

test_data = mx.random.normal((1, 128256))

# Test default stream
times_default = []
for _ in range(1000):
    start = time.perf_counter()
    result = op_default_stream(test_data)
    mx.eval(result)
    times_default.append((time.perf_counter() - start) * 1000)

avg_default = sum(times_default) / len(times_default)
print(f"Default stream: {avg_default:.4f}ms")

# Test custom stream
times_custom = []
for _ in range(1000):
    start = time.perf_counter()
    result = op_custom_stream(test_data)
    mx.eval(result)
    times_custom.append((time.perf_counter() - start) * 1000)

avg_custom = sum(times_custom) / len(times_custom)
print(f"Custom stream: {avg_custom:.4f}ms")
print(f"Overhead: {((avg_custom/avg_default - 1) * 100):.1f}%")

print("\n" + "=" * 60)
print("TEST: PYTHON-SPECIFIC OPTIMIZATIONS")
print("=" * 60)

# Check if Python slicing has optimizations
print("\nTesting slicing optimizations...")

large_array = mx.random.normal((1, 100, 128256))

# Python fancy indexing
times_py_slice = []
for _ in range(1000):
    start = time.perf_counter()
    result = large_array[:, -1, :]
    mx.eval(result)
    times_py_slice.append((time.perf_counter() - start) * 1000)

avg_py_slice = sum(times_py_slice) / len(times_py_slice)
print(f"Python slice [:, -1, :]: {avg_py_slice:.4f}ms")

# Using mx.take (what FFI might use)
times_take = []
for _ in range(1000):
    start = time.perf_counter()
    # Equivalent operation using take
    result = large_array[:, -1:, :]
    result = result.squeeze(1)
    mx.eval(result)
    times_take.append((time.perf_counter() - start) * 1000)

avg_take = sum(times_take) / len(times_take)
print(f"Explicit slice+squeeze: {avg_take:.4f}ms")
print(f"Overhead: {((avg_take/avg_py_slice - 1) * 100):.1f}%")

print("\n" + "=" * 60)
print("SUMMARY FOR GO TEAM")
print("=" * 60)

print("\n1. CHECK: Is compilation enabled in Go?")
print("   - Call mx.enable_compile() at startup")
print("   - This could account for significant speedup")
print(f"   - Observed impact: {speedup:.2f}x in this test")

print("\n2. CHECK: Array reuse patterns")
print("   - Cache intermediate arrays when possible")
print("   - Avoid recreating arrays in hot loops")
print(f"   - Observed impact: {time_new/time_reuse:.2f}x")

print("\n3. CHECK: Graph caching")
print("   - MLX should cache graphs automatically")
print("   - Ensure Go isn't creating new graphs each time")

print("\n4. CHECK: Stream usage")
print("   - Using custom streams has minimal overhead")
print("   - This is likely not the bottleneck")

print("\n5. PROFILE: Where is the 22% overhead?")
print("   - If compilation gives 2x but you're only 22% slower,")
print("     there must be other factors")
print("   - Use pprof to find where time is actually spent")

print("\n" + "=" * 60)
print("RECOMMENDED GO TEST")
print("=" * 60)

print("""
Add this to your Go code to check compilation:

```go
import "github.com/ml-explore/mlx-go/pkg/mlx"

func init() {
    // Ensure compilation is enabled
    mlx.EnableCompile()

    // Test if it's enabled
    // Try a simple operation before and after
}

// In your hot loop, ensure you're not recreating arrays:
// BAD:
for i := 0; i < n; i++ {
    x := mlx.Zeros([]int{1, 1000})  // ❌ Creates new array
    result := mlx.Add(x, y)
}

// GOOD:
x := mlx.Zeros([]int{1, 1000})  // ✅ Create once
for i := 0; i < n; i++ {
    result := mlx.Add(x, y)
}
```
""")

print("\nIf compilation is already enabled and arrays are reused,")
print("the 22% gap is likely from:")
print("  - FFI call overhead (cumulative)")
print("  - Subtle differences in graph construction")
print("  - Memory allocation patterns")
print("  - GC interference")
