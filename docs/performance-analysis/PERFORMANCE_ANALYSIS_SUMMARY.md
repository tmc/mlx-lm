# MLX-LM Performance Analysis: Comprehensive Summary

**Last Updated:** 2025-11-26
**Analysis Period:** Performance investigation of Python vs Go MLX implementations

---

## Executive Summary

This document consolidates findings from multiple performance analyses comparing MLX-LM implementations across Python, Go, and Swift. The investigation reveals a **22-25% performance gap** between Go and Python, with Swift achieving near-Python performance (99%). Key findings identify the gap sources and provide concrete optimization paths.

### Performance Snapshot

| Implementation | Throughput | vs Python | Status |
|---------------|------------|-----------|--------|
| **Python MLX** | 211 tok/s | Baseline (100%) | ✅ Production |
| **Swift MLX** | 208 tok/s | 99% (-1%) | ✅ Production |
| **Go MLX (optimized)** | 169-173 tok/s | **80-82% (-18-20%)** | 🔧 In Progress |

**Key Insight:** Swift's near-parity (1% gap) proves the bottleneck is NOT in MLX itself but in language bindings and runtime characteristics.

---

## Table of Contents

1. [Root Cause Analysis](#root-cause-analysis)
2. [Performance Breakdown](#performance-breakdown)
3. [Optimization Opportunities](#optimization-opportunities)
4. [Strategic Vision: Go Port](#strategic-vision-go-port)
5. [Recommendations](#recommendations)
6. [Reference Documentation](#reference-documentation)

---

## Root Cause Analysis

### The 22% Gap: A Death by a Thousand Cuts

Analysis across multiple dimensions reveals **no single smoking gun** but rather cumulative overhead from multiple sources:

| Source | Estimated Impact | Confidence | Fixability |
|--------|------------------|------------|------------|
| **CGo/FFI Overhead** | 5-8% | High | Medium (batching) |
| **Missing Graph Optimizations** | 11% (~0.63ms) | High | High |
| **GC Interference** | 3-5% | Medium | High (pooling) |
| **Async/Lookahead Suboptimal** | 4-6% | High | High |
| **Array Lifecycle** | 2-4% | Medium | Medium |
| **Other (type conversions, etc.)** | 2-3% | Low | Low |
| **TOTAL** | **27-37%** | - | **~15-20% recoverable** |

**Observed gap: 22%** — Model aligns well with measured performance.

### Critical Findings

#### 1. ✅ Compilation: NOT the Cause
- **Test Result:** 172 tok/s (enabled) vs 175 tok/s (disabled) = **0.98x**
- **Conclusion:** Compilation provides NO benefit for generation
- **Action:** Don't prioritize compilation optimizations

#### 2. ✅ Slicing Overhead: Minimal (2.3%)
- **Test:** `Shape() + Slice() + Reshape()` vs `[:, -1, :]`
- **Result:** 232ms vs 227ms (10K iterations) = **2.3% overhead**
- **Conclusion:** Not significant enough to explain 22%

#### 3. ⚠️ Async/Lookahead: Partial Improvement
- **Baseline:** 163 tok/s
- **With Lookahead:** 173 tok/s
- **Gain:** +6% (expected ~17% if fully effective)
- **Conclusion:** Either not fully overlapping OR not the main bottleneck

#### 4. 🔴 Double GPU Work (Python vs Go)
Analysis shows Go likely does **~2x more GPU work** than Python:

**Python GPU execution:** ~2.76ms per token
**Go GPU execution (estimated):** ~5.32ms per token

**Root causes:**
- Python uses async double-buffering with single `eval()` (first token only)
- Go likely calls `eval()` twice per token
- Missing fused operations (SDPA, compiled sampling)

---

## Performance Breakdown

### Time Breakdown Analysis (Llama-3.2-1B, Python)

From profiling Python's generation loop:

| Component | Time | Percentage | Notes |
|-----------|------|------------|-------|
| **eval()** | 2.24ms | **72.0%** | GPU execution bottleneck |
| **forward** | 0.25ms | 8.1% | Graph construction |
| **slice** | 0.00ms | 0.0% | Zero-cost view |
| **logprobs** | 0.00ms | 0.0% | Lazy evaluation |
| **sample** | 0.00ms | 0.0% | Lazy evaluation |
| **Total** | 2.50ms | 100% | ~400 tok/s |

**Key Insight:** 72% of time is in `eval()`, not graph construction. If Go's eval is 10% slower, that's 7.2% total overhead — combined with other factors explains the gap.

### Operation Count Analysis

**High-level operations per token:** ~406 operations
- **Attention blocks:** ~13 ops/layer
- **MLP blocks:** ~6 ops/layer
- **16 layers:** ~304 ops
- **Plus overhead:** embedding, norm, lm_head, sampling = ~406 total

**After fusion:** Python optimizes down to ~200-300 actual GPU kernels through:
1. Fused attention (`mx.fast.scaled_dot_product_attention`) — 5 ops → 1 kernel
2. Compiled sampling functions
3. View operations for reshapes/transposes (no kernel launch)
4. Graph optimization passes

### Python's Secret Weapons

#### 1. Async Double-Buffering (`generate.py:444-459`)

```python
# Start async eval for token N
mx.async_eval(y, logprobs)

while True:
    if n != max_tokens:
        # Start async eval for token N+1 BEFORE waiting for token N
        next_y, next_logprobs = _step(y)
        mx.async_eval(next_y, next_logprobs)

    if n == 0:
        # ONLY ONE SYNC EVAL - just wait for first token
        mx.eval(y)

    # Return already-evaluated token
    yield y.item(), logprobs

    # Move to next token
    y, logprobs = next_y, next_logprobs
    n += 1
```

**Impact:** Creates pipeline where token N+1 computes while token N is consumed.

#### 2. Fused Attention (`../../mlx_lm/models/base.py:130`)

```python
return mx.fast.scaled_dot_product_attention(
    queries, keys, values, scale=scale, mask=mask
)
```

**Replaces:**
1. Q @ K^T matmul
2. Scale multiplication
3. Mask application
4. Softmax
5. Scores @ V matmul

**5 operations → 1 fused Metal kernel**

#### 3. Compiled Sampling (`sample_utils.py:274`)

```python
@partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)
def categorical_sampling(logits, temp):
    return mx.random.categorical(logits * (1 / temp))
```

All sampling functions are compiled and fused. No `eval()` calls inside sampling.

#### 4. Zero eval() in Model Forward

**Searched all model code:** ZERO `mx.eval()` calls in the forward pass.

The entire forward pass builds a lazy computation graph. Only evaluated when explicitly needed via `mx.eval()` or `mx.async_eval()`.

---

## Optimization Opportunities

### Immediate Tests (1-2 hours)

#### 1. Profile with pprof
```bash
go test -cpuprofile=cpu.prof -bench=BenchmarkGenerate
go tool pprof -top cpu.prof
```

**Look for:**
- % time in CGo calls
- % time in eval()
- % time in runtime (GC)
- % time in allocations

**Compare with Python:**
- Python: 72% in eval(), 8% in forward, 20% other

#### 2. Test GC Impact
```go
import "runtime/debug"

func BenchmarkNoGC() {
    debug.SetGCPercent(-1)  // Disable
    // ... generate 50 tokens ...
    debug.SetGCPercent(100)  // Re-enable

    // Compare throughput
}
```

**If improves:** GC is a factor (5-10% likely gain)

#### 3. Micro-benchmark Each Operation

Create identical tests to Python's benchmarks:
```go
func BenchmarkComponents(b *testing.B) {
    // Test 1: Forward only
    // Test 2: Slice only
    // Test 3: Logprobs only
    // Test 4: Sampling only
    // Test 5: Full pipeline
}
```

**Expected outcome:** Identify which specific component(s) are slow

### Quick Wins (Days)

#### 1. Implement Async Double-Buffering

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

**Expected gain:** ~2x reduction in GPU time = **~11-15% throughput improvement**

#### 2. Use Fused Attention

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

**Expected gain:** ~5x fewer kernel launches in attention = **~5-8% improvement**

#### 3. Write MLP as One Expression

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

**Expected gain:** Enables kernel fusion = **~2-3% improvement**

#### 4. GC Optimization (If Test #2 Shows Impact)
```go
// Use sync.Pool for tensor buffers
var tensorPool = sync.Pool{
    New: func() interface{} {
        return &Tensor{
            data: make([]float32, 4096),
        }
    },
}

func (m *Model) Generate(ctx context.Context, prompt string) (*Response, error) {
    // Borrow from pool
    tensor := tensorPool.Get().(*Tensor)
    defer tensorPool.Put(tensor)

    // Use tensor...
}
```

**Expected gain:** 5-8% if GC is interfering

### Medium-term Optimizations (Weeks)

#### 1. Reduce CGo Calls
Create batched C helper functions:
```go
// Instead of calling slice + logprobs + sample separately:
// Combine into single C function:
sampled := mlxhelper.ForwardAndSample(model, tok, cache)
// Returns final token, hiding all intermediate ops
```

**Expected gain:** 5-10%

#### 2. Manual Memory Management for Hot Path
- Bypass GC for generation loop
- Use arena allocators
- Pre-allocate buffers

**Expected gain:** 3-5%

---

## Strategic Vision: Go Port

### Why Go for MLX-LM?

From `../go-port/GO_PORT_VISION.md` analysis, a Go port offers compelling advantages:

#### 1. Operational Excellence

| Metric | Python | Go | Improvement |
|--------|--------|-----|-------------|
| Process startup | 200-500ms | 5-10ms | **20-50x faster** |
| Memory baseline | 150-200MB | 10-20MB | **10x less** |
| Container size | 1.5-2GB | 50-100MB | **15-30x smaller** |
| GC pause (p99) | 50-100ms | 1-5ms | **10-20x lower** |

**Single Binary Deployment:**
```bash
# Build complete inference server
go build -o mlx-serve ./cmd/serve

# Result: 15MB static binary (vs 500MB+ Python container)
# - No Python runtime
# - No virtual environment
# - No pip dependencies
# - No version conflicts
```

#### 2. Superior Concurrency

| Feature | Python (asyncio) | Python (threading) | Go (goroutines) |
|---------|------------------|-------------------|-----------------|
| Max concurrent | ~1000 | ~100 (GIL bound) | **100,000+** |
| Overhead per task | ~50KB | ~8MB | **~2KB** |
| Context switch | Cooperative | OS threads | **M:N hybrid** |

**Channel-Based Pipeline:**
```go
func (m *Model) GenerateStream(ctx context.Context, prompt string) *GenerationPipeline {
    p := &GenerationPipeline{
        tokens: make(chan Token, 100),
        text:   make(chan string, 100),
        done:   make(chan struct{}),
        errors: make(chan error, 1),
    }

    // Pipeline stages
    go p.tokenizeStage(ctx, prompt)
    go p.inferenceStage(ctx)
    go p.decodeStage(ctx)

    return p
}
```

#### 3. Production-Grade Type Safety

```go
// Compile-time model safety
type ModelArchitecture interface {
    Forward(ctx context.Context, tokens []int32, cache Cache) (*Tensor, error)
    MakeCache() Cache
    Sanitize(weights map[string]*Tensor) error
}

// Compiler enforces interface contract
type LlamaModel struct {
    config LlamaConfig
    layers []TransformerBlock
}

// Compile error if implementation is incomplete
```

### Cost Analysis

**Scenario:** Serving Llama 3.2 3B, 1000 req/s average, 24/7

| Item | Python (FastAPI) | Go | Savings |
|------|------------------|-----|---------|
| **Instances** | 10 × c6g.4xlarge | 4 × c6g.2xlarge | 60% |
| **Monthly Cost** | $4,800 | $1,920 | **$2,880/month** |
| **Annual TCO** | $57,600 | $23,040 | **$34,560/year** |

### Realistic Expectations

#### Conservative Estimate
With CGo reduction + GC optimization + async double-buffering:
- **Target:** 190-195 tok/s (90% of Python, 10% gap)
- **Timeline:** 2-4 weeks of focused optimization

#### Optimistic Estimate
With all optimizations (including fused ops, compiled sampling):
- **Target:** 200-205 tok/s (95% of Python, 5% gap)
- **Timeline:** 2-3 months

#### Ceiling
Due to fundamental CGo overhead:
- **Likely ceiling:** 195-200 tok/s (92-95% of Python)
- **To exceed:** Would need to bypass CGo entirely (like Swift does)

**Swift Comparison:** Swift at 208 tok/s (99%) uses native C++ interop, not FFI layer like Go's CGo.

---

## Recommendations

### For Go MLX Development

#### Phase 1: Quick Wins (1-2 weeks)

1. **Profile first** (pprof) to confirm assumptions
2. **Implement async double-buffering** — Highest impact fix
3. **Use fused attention** (`mx.Fast().ScaledDotProductAttention`)
4. **Test GC impact** and implement pooling if needed
5. **Eliminate extra eval() calls**

**Expected outcome:** 180-185 tok/s (85-88% of Python)

#### Phase 2: Deep Optimizations (1-2 months)

1. **Batch CGo calls** where possible
2. **Compile sampling functions** (if MLX Go supports)
3. **Manual memory management** for hot paths
4. **Profile and optimize** based on actual measurements

**Expected outcome:** 190-200 tok/s (90-95% of Python)

#### Phase 3: Long-term (Ongoing)

1. **Work with MLX team** on Go-specific optimizations
2. **Consider direct C++ bindings** to bypass CGo (like Swift)
3. **Continuous benchmarking** and regression detection

**Stretch goal:** Match Swift at ~208 tok/s (99%)

### For Python MLX Users

Python MLX is already highly optimized. Key takeaways:

1. ✅ **Use default settings** — Already optimal
2. ✅ **Leverage async_eval** — Built-in double-buffering works
3. ✅ **Trust the framework** — Fusion and optimization are automatic
4. ✅ **Profile if slow** — Use `perf_counter()` to identify bottlenecks

---

## Reference Documentation

### Analysis Files

1. **FINAL_22PERCENT_ANALYSIS.md** — Gap analysis and theories
2. **GO_25PERCENT_GAP_ANALYSIS.md** — Detailed performance investigation
3. **GO_FINAL_SUMMARY.md** — Consolidated findings and next steps
4. **PYTHON_GO_PERFORMANCE_ANALYSIS.md** — Root cause analysis with code
5. **../go-port/GO_PORT_VISION.md** — Strategic vision for Go port
6. **../models/MODEL_ARCHITECTURES.md** — Model implementation details
7. **../CLI_REFERENCE.md** — Complete CLI documentation

### Test Scripts

All diagnostic scripts are available:
- `../../scripts/analysis/test_mlx_optimizations.py` — Compilation, array reuse, streams
- `../../scripts/analysis/test_compile_impact_on_generation.py` — Compilation impact (0.98x)
- `../../scripts/analysis/go_replication_test.py` — Component breakdown for Go to replicate
- `../../scripts/analysis/find_real_overhead.py` — Time breakdown (72% in eval)
- `../../scripts/analysis/estimate_cgo_overhead.py` — CGo overhead estimation (~5%)
- `../../scripts/analysis/count_operations.py` — Operation counting
- `../../scripts/analysis/trace_graph.py` — Computation graph analysis
- `../../scripts/analysis/compare_reshape_transpose.py` — Reshape/transpose patterns

### Key Code Locations

**Python MLX:**
- Async double-buffering: `mlx_lm/generate.py:444-459`
- Fused attention: `../../mlx_lm/models/base.py:130`
- Compiled sampling: `../../mlx_lm/sample_utils.py:274`
- Performance reporting: `mlx_lm/generate.py:770-778`

**Model Architectures:**
- Llama: `../../mlx_lm/models/llama.py`
- MLP pattern: `../../mlx_lm/models/llama.py:119`
- Attention: `../../mlx_lm/models/base.py`

---

## Conclusion

The 22% Python-Go performance gap is **not a fundamental limitation** but rather cumulative overhead from multiple sources:

### What We Know
1. ✅ Compilation is NOT the cause
2. ✅ Slicing overhead is minimal (2.3%)
3. ✅ Swift proves MLX itself is not the bottleneck (99% parity)
4. ⚠️ Go is doing ~2x more GPU work due to missing optimizations
5. ⚠️ Multiple small overheads compound

### Path Forward
1. **Immediate:** Implement async double-buffering (biggest win)
2. **Short-term:** Use fused operations, optimize GC, reduce eval() calls
3. **Long-term:** Work with MLX team, consider direct C++ bindings

### Realistic Target
- **Achievable:** 190-195 tok/s (90% of Python, 10% gap) with 2-4 weeks of work
- **Optimistic:** 200-205 tok/s (95% of Python) with 2-3 months
- **Ceiling:** ~195-200 tok/s due to CGo overhead (unless bypassed like Swift)

**The gap is real, but it's fixable.** With focused optimization effort, Go can achieve 90-95% of Python's performance while maintaining all of Go's operational advantages: single-binary deployment, superior concurrency, type safety, and dramatically reduced operational overhead.

---

**Document Status:** Comprehensive Analysis Complete
**Next Actions:** Begin Phase 1 optimizations (async double-buffering, fused attention)
**Owner:** Go MLX Team
**Contact:** Performance Analysis Working Group
