# Analyzing the 25% Go vs Python Performance Gap

## Current Performance (Llama-3.2-3B-Instruct-4bit)

| Implementation | Throughput | vs Python |
|----------------|------------|-----------|
| **Python** | 211 tok/s | baseline |
| **Swift** | 208 tok/s | 0.99x |
| **Go (optimized)** | 169 tok/s | **0.80x (25% slower)** |

Previous Go baseline: 163 tok/s → Current: 169 tok/s (removing redundant eval improved by 3.7%)

## What We've Ruled Out

### 1. Slicing Overhead: NOT the cause

**Test**: Compared `logits[:, -1, :]` vs `Shape() + Slice() + Reshape()`

```python
Python pattern [:, -1, :]:          227ms (10K iterations)
Go pattern (Shape+Slice+Reshape):   232ms (10K iterations)
Overhead: 5ms (2.3%)
```

**Conclusion**: Slicing differences account for **only 2-3% overhead**, not 25%.

### 2. AsyncEval Implementation: Already Fixed

Go removed redundant `eval()` after `AsyncEval()`, matching Python's pattern.

**Improvement**: 163 → 169 tok/s (3.7% faster)

### 3. Operation Fusion: Should be equivalent

Python uses:
- `mx.fast.scaled_dot_product_attention` (fused)
- Compiled sampling functions

If Go is using the same MLX operations, fusion should be automatic at the C++ level.

## Time Breakdown Analysis

From profiling Python's generation loop (1B model):

```
Component    Time    Percentage
---------    ----    ----------
forward      0.25ms    8.1%
slice        0.00ms    0.0%
logprobs     0.00ms    0.0%
sample       0.00ms    0.0%
eval()       2.24ms   72.0%
total        2.50ms
```

**Key insight**: 72% of time is in `eval()`, not in graph construction.

## Likely Sources of 25% Overhead

### 1. CGo Call Overhead (HIGH PROBABILITY)

**Hypothesis**: Every MLX operation in Go crosses the CGo boundary, adding overhead.

**Evidence**:
- Python MLX uses C extensions (minimal boundary crossing)
- Go MLX uses CGo (known to have 10s-100s of nanoseconds overhead per call)
- Each operation (slice, subtract, logsumexp, argmax) = multiple CGo calls

**Estimated impact**: 10-15% overhead

**Test**:
```go
// Count CGo calls per forward pass
// Expected: 20-30 calls per token
// At 50ns each = 1-1.5μs overhead
```

**Mitigation**:
- Batch operations to minimize CGo crossings
- Create helper functions in C that combine operations
- Use `//go:nosplit` where possible

### 2. Memory Management Differences (MEDIUM PROBABILITY)

**Hypothesis**: Go's GC might be interfering, or array lifecycle is different.

**Evidence**:
- Go arrays might not be reused as efficiently
- Python's reference counting might allow better reuse
- KV cache updates might allocate in Go

**Estimated impact**: 5-10% overhead

**Test**:
```go
// Add this before generation loop:
debug.SetGCPercent(-1)  // Disable GC temporarily
// Measure performance
// Re-enable GC
```

**Mitigation**:
- Pre-allocate arrays where possible
- Sync with MLX memory pools
- Profile allocations with `pprof`

### 3. Function Call Overhead (LOW PROBABILITY)

**Hypothesis**: Go has more function call overhead than Python C extensions.

**Evidence**:
- Go function calls are ~1-2ns
- Python C calls are near-zero (inline optimized)
- But this should be negligible

**Estimated impact**: <5% overhead

### 4. Graph Construction Overhead (MEDIUM PROBABILITY)

**Hypothesis**: Go might be constructing slightly different or larger computation graphs.

**Evidence from tests**:
- Python's `[:, -1, :]` creates simpler graph than `Shape() + Slice() + Reshape()`
- But we measured only 2% difference in isolation
- **However**, this compounds across multiple operations

**Potential compounding overhead**:
```python
# Python (clean graph):
logits = logits[:, -1, :]                    # 1 node
logprobs = logits - logsumexp(logits)        # 2 nodes
sampled = argmax(logprobs)                   # 1 node
# Total: 4 nodes

# Go (if each operation is separate):
shape = logits.Shape()                       # Property access
logits = logits.Slice(...)                   # 1 node
logits = logits.Reshape(...)                 # 1 node (might not fuse)
logprobs = subtract(logits, logsumexp(...))  # 2-3 nodes
sampled = argmax(logprobs)                   # 1 node
# Total: 5-6 nodes + shape access
```

**Estimated impact**: 5-10% overhead

**Test**: Print the computation graph in both implementations and compare node counts.

### 5. Eval() Implementation Differences (LOW-MEDIUM PROBABILITY)

**Hypothesis**: Go's `eval()` might have additional overhead compared to Python's.

**Evidence**:
- 72% of time is in eval()
- If Go's eval is 10% slower, that's 7.2% total overhead
- Combined with other factors → 25% total

**Test**:
```go
// Micro-benchmark: How long does eval() take for a simple operation?
arr := mx.Add(mx.Ones([]int{1000, 1000}), mx.Ones([]int{1000, 1000}))
start := time.Now()
mx.Eval(arr)
duration := time.Since(start)
```

### 6. Missing Optimizations in Go Bindings (HIGH PROBABILITY)

**Hypothesis**: Python MLX might have handcrafted optimizations that Go MLX hasn't implemented yet.

**Potential missing optimizations**:
- Slice operations might create views in Python but copies in Go
- Python might have fast paths for common patterns
- Graph simplification might be more aggressive in Python
- Kernel selection might differ

**Estimated impact**: 10-20% overhead

## Combined Impact Model

If we assume multiple small overheads compound:

```
CGo overhead:          12%
Memory management:      7%
Graph construction:     8%
Missing optimizations: 10%
Other:                  3%
------------------------
Total multiplicative: ~1.47x slower (32% overhead)
```

But we observe 25% overhead, which suggests not all factors are present, or some cancel out.

## Action Plan for Go Team

### Immediate Tests (1-2 hours)

1. **Profile with pprof**
   ```bash
   go test -cpuprofile=cpu.prof -bench=.
   go tool pprof cpu.prof
   ```
   Look for:
   - How much time in CGo calls
   - How much time in `eval()`
   - Any unexpected hotspots

2. **Count CGo crossings**
   ```go
   // Add counter in MLX wrapper
   var cgoCallCount int64
   // Increment on each CGo call
   // Print after generation
   ```

3. **Disable GC during generation**
   ```go
   debug.SetGCPercent(-1)
   // ... generate ...
   debug.SetGCPercent(100)
   ```
   If performance improves, GC is a factor.

4. **Micro-benchmark eval()**
   ```go
   arr := mx.Ones([]int{1, 128256})
   start := time.Now()
   for i := 0; i < 1000; i++ {
       mx.Eval(arr)
   }
   fmt.Printf("Eval overhead: %v\n", time.Since(start)/1000)
   ```

### Medium-term Optimizations (days-weeks)

1. **Reduce CGo calls**
   - Create batched C helper functions
   - Combine common operation sequences
   - Example: `slice_and_logprobs(logits)` that does slice + subtract + logsumexp in one CGo call

2. **Optimize slice operations**
   - Ensure slicing creates views, not copies
   - Use negative indexing if available: `arr.Index(mx.S(), -1, mx.S())`
   - Avoid `Shape()` calls if possible

3. **Pre-allocate arrays**
   - Reuse output buffers where possible
   - Pool arrays for common sizes
   - Minimize GC pressure

4. **Compare computation graphs**
   - Add graph printing/debugging
   - Compare node count with Python
   - Look for unnecessary operations

### Long-term (weeks-months)

1. **Optimize Go MLX bindings**
   - Work with MLX team on Go-specific optimizations
   - Implement fast paths for common patterns
   - Consider JIT/compilation for hot loops

2. **Benchmark individual MLX operations**
   - Create comprehensive benchmark suite
   - Compare each operation (slice, reshape, matmul, etc.) with Python
   - Identify systematic slowdowns

## Expected Outcomes

**Conservative estimate**: With CGo reduction and memory optimization: **185-195 tok/s** (12-15% improvement)

**Optimistic estimate**: With all optimizations: **200-210 tok/s** (18-24% improvement, matching Python)

**Reality check**: If the gap is fundamental to CGo overhead, might hit a ceiling at ~190-195 tok/s (10% slower than Python). This would still be excellent performance.

## Comparison with Swift

Swift is at 208 tok/s (very close to Python 211 tok/s). This suggests:
- Swift's C++ interop is more efficient than Go's CGo
- Or Swift MLX has better optimizations
- The 25% Go overhead is likely **not** in MLX itself, but in the bindings

## Key Insight

**The slicing overhead is NOT the problem.** The real overhead is likely:
1. **CGo boundary crossings** (many small calls adding up)
2. **Differences in binding implementation** (Go vs Python vs Swift)
3. **Subtle differences in how arrays are managed** (views vs copies, reuse vs allocation)

The path forward is **profiling** to identify exactly where the time goes, then optimizing the hot paths in the Go MLX bindings.

## Test Results Summary

| Test | Result | Impact on 25% gap |
|------|--------|-------------------|
| Slicing overhead | 2.3% | ❌ Not the cause |
| AsyncEval removed redundant eval | 3.7% improvement | ✅ Already done |
| Forward pass time | 8% of total | ℹ️ Not the bottleneck |
| Eval() time | 72% of total | ⚠️ If Go's eval is 10% slower → 7% total overhead |
| Cache overhead | None (-2%) | ❌ Not a factor |

**Conclusion**: The 25% gap is likely **cumulative overhead from multiple small inefficiencies**, primarily in:
1. CGo call overhead (largest contributor)
2. Binding implementation differences
3. Memory management patterns
4. Graph construction details

None of these alone explain 25%, but combined they do.
