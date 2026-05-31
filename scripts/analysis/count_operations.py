#!/usr/bin/env python3
"""
Count MLX operations in a forward pass.

This script instruments MLX to count how many operations are executed
during a single forward pass of token generation.
"""

import sys
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.generate import generate_step

# Monkey-patch mx.array to track operations
class OperationCounter:
    def __init__(self):
        self.operations = []
        self.count = 0

    def reset(self):
        self.operations = []
        self.count = 0

    def record(self, op_name, *args):
        self.operations.append(op_name)
        self.count += 1

    def print_summary(self):
        print(f"\nTotal operations: {self.count}")

        # Count by operation type
        from collections import Counter
        op_counts = Counter(self.operations)
        print("\nOperation breakdown:")
        for op, count in sorted(op_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  {op}: {count}")

counter = OperationCounter()

# Track primitive array operations by wrapping common functions
original_funcs = {}

def wrap_function(func_name):
    """Wrap an MLX function to count its usage."""
    if not hasattr(mx, func_name):
        return

    original = getattr(mx, func_name)
    original_funcs[func_name] = original

    def wrapper(*args, **kwargs):
        counter.record(func_name)
        return original(*args, **kwargs)

    setattr(mx, func_name, wrapper)

# Wrap common MLX operations
operations_to_track = [
    # Math operations
    'add', 'subtract', 'multiply', 'divide', 'matmul', 'power',
    'sqrt', 'exp', 'log', 'sin', 'cos', 'tanh', 'sigmoid',

    # Reductions
    'sum', 'mean', 'max', 'min', 'argmax', 'argmin',
    'logsumexp', 'softmax',

    # Shape operations
    'reshape', 'transpose', 'expand_dims', 'squeeze', 'concat',
    'split', 'stack', 'broadcast_to',

    # Indexing
    'take', 'take_along_axis', 'put_along_axis', 'gather', 'scatter',

    # Comparisons
    'equal', 'not_equal', 'less', 'less_equal', 'greater', 'greater_equal',
    'where', 'logical_and', 'logical_or', 'logical_not',

    # Other
    'arange', 'zeros', 'ones', 'full', 'eye',
    'cumsum', 'cumprod', 'argsort', 'sort', 'argpartition',
]

print("Instrumenting MLX operations...")
for op in operations_to_track:
    wrap_function(op)

# Also track fast operations
if hasattr(mx, 'fast'):
    print("Tracking fast operations...")
    fast_ops = ['scaled_dot_product_attention', 'rms_norm', 'layer_norm', 'rope']
    for op in fast_ops:
        if hasattr(mx.fast, op):
            func_name = f'fast.{op}'
            original = getattr(mx.fast, op)
            original_funcs[func_name] = original

            def make_wrapper(name, orig):
                def wrapper(*args, **kwargs):
                    counter.record(name)
                    return orig(*args, **kwargs)
                return wrapper

            setattr(mx.fast, op, make_wrapper(func_name, original))

print("Loading model...")
model_path = "mlx-community/Llama-3.2-1B-Instruct-4bit"
model, tokenizer = load(model_path)

prompt = "Hello"
prompt_tokens = mx.array(tokenizer.encode(prompt))

print(f"\nPrompt: '{prompt}' ({len(prompt_tokens)} tokens)")
print("=" * 60)

# Do one warmup pass (don't count)
print("\nWarmup pass...")
counter.reset()
gen = generate_step(prompt_tokens, model, max_tokens=1)
try:
    token, logprobs = next(gen)
    mx.eval(token)
except StopIteration:
    pass

# Now do the actual counted pass
print("\nCounted forward pass for first generation token...")
counter.reset()

gen = generate_step(prompt_tokens, model, max_tokens=1)
try:
    token, logprobs = next(gen)
    # token is already an int from generate_step
    print(f"Generated token: {token}")
except StopIteration:
    pass

counter.print_summary()

# Restore original functions
print("\nRestoring original MLX functions...")
for func_name, original in original_funcs.items():
    if '.' in func_name:
        parts = func_name.split('.')
        obj = mx
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], original)
    else:
        setattr(mx, func_name, original)

print("\nDone!")
