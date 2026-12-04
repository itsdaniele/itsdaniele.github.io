---
layout: post
title: "minidynamo: A Tiny torch.compile from Scratch"
description: Rebuilding the core ideas behind torch.compile with a small TorchDynamo-style bytecode tracer.
date: 2026-09-01 01:00:00+0200
tags: [pytorch, compilers, systems]
categories: [engineering]
toc:
  sidebar: left
_styles: >
  #markdown-content {
    line-height: 1.75;
  }

  #markdown-content .l-body {
    margin: 1.75rem 0 2.75rem;
  }

  #markdown-content h2 {
    margin-top: 3.75rem;
    margin-bottom: 1.25rem;
    padding-top: 0.25rem;
  }

  #markdown-content h3 {
    margin-top: 2.5rem;
    margin-bottom: 1rem;
  }

  #markdown-content p,
  #markdown-content ul,
  #markdown-content ol {
    margin-bottom: 1.2rem;
  }

  #markdown-content hr {
    margin: 3.5rem 0;
  }

  #markdown-content .minidynamo-figure {
    margin: 2.5rem 0;
  }

  #markdown-content .language-text pre,
  #markdown-content .language-text code {
    color: var(--global-text-color);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }

  #markdown-content .minidynamo-figure picture {
    display: block;
  }

  #markdown-content .minidynamo-figure picture,
  #markdown-content .minidynamo-figure figcaption {
    max-width: 760px;
    margin-left: auto;
    margin-right: auto;
  }

  #markdown-content .compile-animation {
    margin: 2rem 0;
  }

  #markdown-content .compile-animation iframe {
    display: block;
    width: 100%;
    height: 710px;
    border: 1px solid var(--global-divider-color);
    border-radius: 14px;
  }

  #markdown-content .compile-animation figcaption {
    margin-top: 0.75rem;
    font-size: 0.9rem;
    line-height: 1.5;
  }

  @media (max-width: 700px) {
    #markdown-content .compile-animation iframe {
      height: 930px;
    }
  }

  #markdown-content .minidynamo-figure img {
    display: block;
    width: 100%;
    height: auto;
    max-width: 100%;
    margin: 0;
    border-radius: 10px;
  }

  #markdown-content .minidynamo-figure figcaption {
    margin-top: 0.75rem;
    font-size: 0.95rem;
    line-height: 1.5;
    color: var(--global-text-color);
  }

  @media (max-width: 700px) {
    #markdown-content .minidynamo-figure picture,
    #markdown-content .minidynamo-figure figcaption {
      max-width: 340px;
      margin-left: auto;
      margin-right: auto;
    }
  }

  #markdown-content table,
  #markdown-content .table-responsive {
    margin-top: 2rem;
    margin-bottom: 2.5rem;
  }

  #markdown-content pre {
    margin-top: 1.75rem;
    margin-bottom: 2rem;
  }

  #markdown-content aside {
    margin: 2rem 0 2.5rem;
    padding: 1.25rem 1.5rem;
    border-left: 3px solid var(--global-theme-color);
    background: rgba(181, 9, 172, 0.06);
  }
---

<div class="l-body" markdown="1">

_When you decorate a function with `@torch.compile`, PyTorch intercepts Python bytecode before CPython runs it, symbolically extracts a graph of tensor operations, hands that graph to an optimizing compiler, and caches the compiled artifact behind runtime guards. This article rebuilds that pipeline from scratch with [minidynamo](https://github.com/itsdaniele/minidynamo), a small implementation (~1,500 lines including comments, guards, and an Inductor bridge) that exposes every moving part—and then benchmarks it against real TorchInductor on an NVIDIA H200._

Note: _Coding agents generated a good part of the companion codebase. I read the implementation line by line, added 244 unit, regression, and CUDA parity tests, ran reproducible H200 benchmarks, and used the toy system to build intuition._

</div>

<aside markdown="1">

**TL;DR**

- `torch.compile` follows a five-stage pipeline: **trace → compile → guard → cache → execute**. We rebuild it in ~1,500 lines of readable Python ([minidynamo](https://github.com/itsdaniele/minidynamo)).
- **TorchDynamo** captures graphs at the **CPython bytecode level**: it re-implements Python's stack machine over symbolic `VariableTracker` values, recording tensor operations into a graph IR while folding trace-time constants (Sections 3–5).
- **Guards**—checks on tensor metadata, execution modes, globals, and code identity—are the soundness contract deciding when cached code can be reused. Frequent recompilations are a primary reason `torch.compile` disappoints in practice (Section 7).
- **Graph capture alone yields no speedup.** Replaying the captured graph in Python matches eager latency (`129.6 μs` vs `129.7 μs` at `2048 × 2048` on H200). Real speedups come from backends fusing kernels and cutting HBM traffic—which we prove by plugging our mini graphs directly into real TorchInductor (Section 8).

</aside>

## 1. Why Graph Capture in Python Is Hard

PyTorch won researchers over because of **eager mode** (define-by-run): inside a module's `forward()` method, you can write ordinary Python—`if` statements, helper functions, debug `print()`s, third-party libraries—and each tensor operation executes the moment Python reaches it.

That convenience carries a hardware tax. In eager mode, PyTorch only sees one operation at a time. A chain of eleven elementwise operations followed by a reduction—the `many_ops` workload we profile in Section 8—launches twelve separate GPU kernels, traverses the C++ dispatcher twelve times, and repeatedly writes and re-reads intermediate tensors across GPU memory. As Horace He framed it in [_Making Deep Learning Go Brrrr From First Principles_](https://horace.io/brrr_intro.html), deep-learning performance falls into three regimes: **compute** (FLOPs), **memory bandwidth** (moving tensors across GPU memory), and **overhead** (Python, dispatcher, and kernel-launch latency). Eager mode leaves performance on the table in both the memory-bandwidth and overhead regimes because without seeing upcoming ops together, the runtime cannot fuse them in registers.

To optimize across operator boundaries, PyTorch needs a **computation graph**. Extracting that graph from arbitrary Python code without breaking Python semantics turned out to be a multi-year systems problem.

### The Evolution of PyTorch Graph Capture

Before PyTorch 2.0, four approaches tried to bridge eager Python and static graphs, each running into a different wall:

| Approach                             | Mechanism                                                                                                         | Core Limitation                                                                                                                                     |
| :----------------------------------- | :---------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`torch.jit.trace`** (2018)         | Runs the function on example inputs and records the tensor ops executed.                                          | **Unsound under control flow.** Captures only the single branch taken during tracing; data-dependent branches or shapes are silently baked in.      |
| **`torch.jit.script`** (2018)        | Parses Python AST into a statically typed subset of Python.                                                       | **Poor Python coverage.** Users must rewrite models into the TorchScript dialect; the PyTorch 2 paper reports it fails on over half of real models. |
| **`torch.fx.symbolic_trace`** (2021) | Runs Python with `fx.Proxy` objects standing in for tensors.                                                      | **All-or-nothing and unguarded.** Fails when Python branches on or iterates over a proxy, cannot break graphs, and does not guard Python state.     |
| **Lazy Tensors** (XLA / LTC)         | Defers tensor ops below Python until a tensor is materialized.                                                    | **Pays Python overhead every step.** Because Python still runs on every call, lazy evaluation incurs per-step tracing and graph-hashing latency.    |
| **TorchDynamo** (2023, PyTorch 2.0)  | Hooks CPython frame evaluation ([PEP 523](https://peps.python.org/pep-0523/)) and symbolically executes bytecode. | Handles arbitrary Python safely via **guards** (soundness) and **graph breaks** (partial capture), amortizing tracing across cached calls.          |

TorchDynamo's breakthrough is **where** it intercepts execution: below Python surface syntax (avoiding static-typing dialects) and above the C++ dispatcher (capturing ops before eager execution). Using PEP 523's Frame Evaluation API, Dynamo installs a C hook that intercepts eligible frames _before_ CPython runs them, symbolically executes their bytecode into an FX graph, and rewrites the frame to run compiled code—falling back to normal CPython whenever it meets something untraceable.

### Calling `torch.compile`

Walk through the full lifecycle—first call, cache hit, and recompilation after a shape change—in the interactive trace of `minidynamo`'s Python backend below:

<figure class="compile-animation" id="compile-walkthrough">
  <iframe id="minidynamo-flow" src="/assets/minidynamo-flow/index.html?v=3" title="Inside minidynamo: first call, cache hit, and recompilation" loading="lazy"></iframe>
  <figcaption>Interactive walkthrough of minidynamo’s Python backend; animation speed does not represent execution time. <a href="/assets/minidynamo-flow/index.html?v=3" target="_blank" rel="noopener">Open fullscreen</a>.</figcaption>
</figure>
<script src="/assets/minidynamo-flow/embed.js" defer></script>

The pipeline breaks into five stages:

1. **Trace**: Intercept the Python frame and walk its bytecode symbolically, recording tensor operations into an FX-style graph while evaluating trace-time constants concretely.
2. **Compile**: Hand the graph to a compiler backend—by default **TorchInductor**, which generates Triton kernels on CUDA, C++/OpenMP kernels on CPU, or calls tuned libraries.
3. **Guard**: Record the assumptions made during tracing (shapes, dtypes, devices, strides, execution modes, and Python bindings). Real Dynamo emits guards continuously during tracing and compiles many into C++; `minidynamo` creates input/context guards up front and appends global/attribute guards during tracing.
4. **Cache**: Store `(guards, compiled_fn)` together.
5. **Execute**: On later calls, scan cached entries. If all guards pass, jump directly to the compiled callable; if none match (e.g., shape changed without dynamic shapes), re-trace and compile a new entry, subject to recompilation limits.

The first call pays the compilation tax (milliseconds to seconds with Inductor). Steady-state calls with matching inputs skip tracing and compilation entirely.

<aside markdown="1">

**Scope and runtime requirements.** Real TorchDynamo handles control flow, nested function inlining, user-defined classes, graph breaks, dynamic shapes, AOTAutograd training graphs, and ~160 CPython opcodes. [minidynamo](https://github.com/itsdaniele/minidynamo) narrows scope to straight-line forward computations over plain, strided tensors passed as positional arguments—supporting body constants (e.g. `x * 2`), basic arithmetic, an allowlist of `torch` functions, and positionally called tensor methods (such as `.sum()` and `.mean()`). Keyword calls, arbitrary helpers, custom tensor attributes, in-place mutation, random ops, and `.item()` conversions are rejected explicitly.

The repository pins **Python `3.10.x`** and **PyTorch `2.10.0`**. CPython bytecode changes across minor releases—Python 3.11 collapsed `BINARY_ADD`/`BINARY_MULTIPLY` into a parameterized `BINARY_OP` instruction and redesigned `CALL_FUNCTION`/`CALL_METHOD`—so pinning Python 3.10 keeps the opcode handlers compact and predictable. Pinning PyTorch 2.10.0 likewise keeps the private Inductor entry point used in Section 8 reproducible.

</aside>

---

## 2. Architecture: Five Stages Across Six Modules

`minidynamo` implements those five pipeline stages across six core modules plus an optional Inductor bridge (`~1,540` lines total including comments and docstrings):

```
                  fn(x, y) + example args
                             │
                             ▼
              ┌─────────────────────────────┐
              │     compile() decorator     │ ← __init__.py (orchestrator)
              │  Checks guards, manages the │   Dispatches cache hits vs.
              │  cache, wires every stage   │   trace → compile → guard
              └───┬──────────┬──────────┬───┘
                  │          │          │
                  ▼          │          ▼
   ┌──────────────────────┐  │   ┌──────────────┐
   │ SymbolicInterpreter  │  │   │   GuardSet   │ ← guards.py
   │                      │  │   │  Tensor meta,│   Boolean checks on
   │ Walks bytecode,      │  │   │  modes,      │   inputs & context
   │ manipulates          │  │   │  globals     │
   │ VariableTrackers on  │  │   └──────────────┘
   │ a stack, builds IR   │  │
   └──────────┬───────────┘  │
              │              │
        ┌─────┘              │
        ▼                    ▼
   ┌──────────┐       ┌──────────────┐
   │  Graph   │──────▶│   Compiler   │ ← compiler.py (Python / JIT)
   │   (IR)   │       │   Backend    │   inductor.py → real Inductor
   └──────────┘       └──────────────┘
     graph.py
```

The package backend in `minidynamo/compiler.py` exposes the Python and JIT backends behind `@minidynamo.compile`; `minidynamo/inductor.py` provides the optional inference-only bridge that converts our graph to FX, lowers it to ATen, and calls Inductor's internal compiler.

| `minidynamo`              | Real TorchDynamo                                                | Responsibility                                                                                                                |
| :------------------------ | :-------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------- |
| `symbolic_interpreter.py` | `InstructionTranslator` (~5,000 lines in `symbolic_convert.py`) | Walks CPython bytecode instruction by instruction, building the graph and collecting global/attribute guards.                 |
| `variable_tracker.py`     | `VariableTracker` hierarchy (200+ subclasses across ~20 files)  | Symbolic values on the interpreter stack; distinguishes tensors from constants and callables so each opcode knows what to do. |
| `graph.py`                | `torch.fx.Graph` + `torch.fx.Node`                              | The computation graph IR—an ordered list of nodes forming a DAG.                                                              |
| `compiler.py`             | Compiler backends (Inductor, etc.)                              | Lowers a finished graph into a callable (`python` and `jit` backends; `inductor.py` bridges to real Inductor).                |
| `guards.py`               | `torch._dynamo.guards` (C++-accelerated)                        | Boolean predicates encoding trace-time assumptions so cached code is only reused when valid.                                  |
| `__init__.py`             | `torch._dynamo.convert_frame`                                   | Top-level orchestrator managing input validation and the guard-cache loop.                                                    |

### Why We Need Both a `Graph` and `VariableTracker`s

Two abstractions are easy to conflate on a first read:

- **The `Graph` is the artifact.** It is a pure data structure—a flat list of operations and their data-flow edges, with no Python execution semantics. Once tracing finishes, it is what the compiler receives.
- **`VariableTracker`s are the trace-time scaffolding.** They live on the interpreter's stack and in its local-variable table _only while tracing is running_, and are discarded once the graph is built.

We need both because **CPython bytecode is untyped**. When the interpreter sees `BINARY_ADD`, the opcode itself does not say whether its operands are two tensors (emit `torch.add` in the graph) or two Python integers (compute the sum concretely). `VariableTracker`s carry that type information across stack operations; the `Graph` records the tensor operations those decisions produce.

---

## 3. VariableTrackers: Symbolic Values on the Stack

Every value manipulated by our symbolic interpreter is a `VariableTracker`: not a runtime object, but a _description_ of what will exist at runtime. Real TorchDynamo has over 200 subclasses covering lists, dicts, iterators, closures, `nn.Module`s, and user-defined classes. For our straight-line tensor subset, four suffice.

### `TensorVariable`

Wraps a graph `Node` (its identity in the DAG) and an `example_value` (a real tensor carrying shape, dtype, device, and stride metadata).

When the interpreter traces `x + y` on two `TensorVariable`s, it:

1. Appends a node to the graph: `call_function(torch.add, (x.node, y.node))`.
2. Propagates metadata by computing `example_output = torch.add(x.example_value, y.example_value)`.
3. Pushes `TensorVariable(new_node, example_output)` onto the stack.

Running the example op during tracing lets us know the exact shape, dtype, and device of every intermediate tensor—even if later code queries `z.shape` or `z.numel()`. Because the generated callable runs those ops again on real execution, `minidynamo` rejects in-place mutation and random ops before touching the example tensors.

<aside markdown="1">

**Real Dynamo uses `FakeTensor`s, not real tensors.** Running eager ops on real tensors during tracing works for tiny examples, but on a large model it would allocate gigabytes of GPU memory, burn real compute, and disturb RNG state. Real TorchDynamo wraps inputs in **`FakeTensor`s**—lightweight shells that carry shape, stride, dtype, and device metadata with _no allocated storage_. Meta kernels propagate shapes through every op at near-zero memory and compute cost.

</aside>

### `ConstantVariable`

Holds a concrete Python value known at trace time: the `2` in `x * 2`, a `torch.dtype`, or a shape tuple. Constants never become graph nodes; they are inlined directly into the arguments of the operations that consume them.

Notice how this connects directly to guards: when traced code accesses tensor metadata (`x.shape`, `x.dtype`, `x.device`, `x.ndim`, or queries like `x.size()` and `x.numel()`), our interpreter reads the property from `x.example_value` and pushes a `ConstantVariable`. Downstream Python can compute with `x.shape` concretely at trace time _only because_ our guards guarantee future calls still match that exact shape and stride layout.

### `TorchVariable`

Represents the `torch` module or a supported callable looked up from globals/builtins. Encountering `LOAD_GLOBAL torch` pushes `TorchVariable(torch)` (and records a guard that `torch` has not been rebound); a subsequent `LOAD_ATTR relu` resolves `torch.relu`, guards `torch.relu`, and pushes `TorchVariable(torch.relu)`.

### `MethodVariable`

Represents a bound tensor method like `x.sum`, created when `LOAD_ATTR` or `LOAD_METHOD` resolves a supported method name on a `TensorVariable`. It remembers both the receiver tensor and the method name so the following call instruction can emit the right graph node (or evaluate metadata queries like `x.numel()`).

---

## 4. The Computation Graph IR

As the interpreter runs, it appends `Node` objects to a `Graph`—a minimal version of `torch.fx.Graph`. Each node carries five fields (schema excerpt):

```python
class Node:
    name: str       # Unique identifier, e.g. "x", "add_0"
    op: str         # One of: "placeholder", "call_function", "call_method", "output"
    target: Any     # Callable (torch.add), method name ("sum"), or placeholder name
    args: tuple     # Positional arguments -- other Nodes or inlined constants
    kwargs: dict    # Keyword arguments (supported by the IR; not captured by the tracer)
```

Nodes come in four kinds:

| `op`            | Meaning                   | Example                   |
| :-------------- | :------------------------ | :------------------------ |
| `placeholder`   | Function input            | `x = placeholder`         |
| `call_function` | Function call on tensors  | `add_0 = torch.add(x, y)` |
| `call_method`   | Method call on a tensor   | `sum_0 = mul_0.sum()`     |
| `output`        | Return value of the graph | `return sum_0`            |

We use this function as our running example through the walkthrough:

```python
def fn(x, y):
    z = x + y
    w = z * 2
    return w.sum()
```

Its captured graph is a six-node DAG:

```text
Graph:
  x = placeholder
  y = placeholder
  add_0 = torch.add(x, y)
  mul_0 = torch.mul(add_0, 2)
  sum_0 = mul_0.sum()
  return sum_0
```

<figure class="minidynamo-figure">
  <picture>
    <source media="(max-width: 700px)" srcset="/assets/img/minidynamo/graph-ir-mobile.svg">
    <img src="/assets/img/minidynamo/graph-ir.svg" alt="Python source and its captured graph: x and y feed torch.add, then torch.mul with constant 2, then .sum(), then the output.">
  </picture>
</figure>

The function name `fn`, intermediate locals `z` and `w`, and Python operator syntax have dissolved into pure data-flow edges. Notice that `2` in `torch.mul(add_0, 2)` is a plain Python integer inlined directly into the node's `args`, not a separate graph node.

---

## 5. The Symbolic Bytecode Interpreter

`SymbolicInterpreter` is the core of `minidynamo`—the direct analogue of TorchDynamo's `InstructionTranslator` (`torch/_dynamo/symbolic_convert.py`). Everything else in the codebase feeds into its dispatch loop or consumes the graph it emits.

### CPython as a Stack Machine

Every Python function compiles to bytecode targeting a **stack-based virtual machine** with a _value stack_ and a _locals array_. For `z = x + y`, CPython 3.10 emits four instructions:

| Instruction    | Stack after (bottom → top) | Effect                                       |
| :------------- | :------------------------- | :------------------------------------------- |
| `LOAD_FAST x`  | `[x]`                      | Push local variable `x`                      |
| `LOAD_FAST y`  | `[x, y]`                   | Push local variable `y`                      |
| `BINARY_ADD`   | `[x + y]`                  | Pop `right`, pop `left`, push `left + right` |
| `STORE_FAST z` | `[]`                       | Pop top of stack and store in local `z`      |

Notice the pop order on binary ops: the **right** operand sits on top of the stack and is popped first, then the **left** operand. Getting that order backward is invisible for `+` and `*`, but silently breaks non-commutative ops like `x - y` and `x / y`.

Our symbolic interpreter executes the same instruction stream with the same stack discipline, replacing real objects with `VariableTracker`s:

| Dimension                       | CPython's interpreter (`ceval.c`)                 | `SymbolicInterpreter`                                                                 |
| :------------------------------ | :------------------------------------------------ | :------------------------------------------------------------------------------------ |
| **Stack & locals hold**         | Real Python objects                               | `VariableTracker`s                                                                    |
| **`BINARY_ADD` on two tensors** | Dispatches tensor addition, produces a new tensor | Records `torch.add(x, y)`, propagates example metadata, pushes a new `TensorVariable` |
| **`BINARY_ADD` on two ints**    | Computes `a + b`                                  | Computes `a + b`, pushes `ConstantVariable(a + b)`                                    |
| **`CALL_METHOD x.sum()`**       | Invokes the bound method                          | Records `x.sum()`, propagates example metadata, pushes a new `TensorVariable`         |
| **Unsupported opcode**          | Executes it normally                              | Raises `NotImplementedError`                                                          |
| **Final output**                | A return value                                    | A completed `Graph` (plus collected guards)                                           |

At every bytecode step, the interpreter carries three central pieces of mutable state—`self.stack`, `self.locals`, and `self.graph`—alongside the function's global/builtin namespaces and the `GuardSet` accumulating trace-time assumptions.

### Initialization and the Dispatch Loop

Before the first instruction runs, [the initializer](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/symbolic_interpreter.py#L174) validates the inputs, builds initial input and execution-context guards, registers one `placeholder` node per tensor parameter, and populates `self.locals` with the corresponding `TensorVariable`s.

Then the main loop iterates over `dis.get_instructions(self.fn)` and dispatches each opcode to a handler method. In **pseudocode**:

```text
for instruction in bytecode(fn):
    handler = lookup_handler(instruction.opname)
    if handler is missing:
        reject this function
    handler(instruction)
return graph
```

Each handler transforms the stack, locals, or graph. For example, the tensor–tensor case of `BINARY_ADD` (**pseudocode**):

```text
right = stack.pop()
left = stack.pop()
node = graph.call_function(torch.add, (left.node, right.node))
example = torch.add(left.example_value, right.example_value)
stack.push(TensorVariable(node, example))
```

If both operands are constants, the handler skips the graph and pushes `ConstantVariable(left + right)`. In the codebase, this splits cleanly across [the dispatch loop](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/symbolic_interpreter.py#L199), [the binary-op handler](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/symbolic_interpreter.py#L504), and [tensor-call recording](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/symbolic_interpreter.py#L417).

### Tracing `fn(x, y)` Step by Step

For our running example `z = x + y; w = z * 2; return w.sum()`, the first four instructions illustrate how little of Python bytecode actually touches the graph:

<figure class="minidynamo-figure">
  <picture>
    <source media="(max-width: 700px)" srcset="/assets/img/minidynamo/tracing-mobile.svg">
    <img src="/assets/img/minidynamo/tracing.svg" alt="Four bytecode instructions and their stack effects. Only BINARY_ADD adds a graph node: torch.add(x, y).">
  </picture>
  <figcaption>Stack entries are symbolic values, shown from bottom to top.</figcaption>
</figure>

The full 12-instruction trace:

| Step | Instruction       | Stack after (bottom → top)        | Graph node emitted            |
| :--: | :---------------- | :-------------------------------- | :---------------------------- |
|  1   | `LOAD_FAST x`     | `[TensorVar(x)]`                  | —                             |
|  2   | `LOAD_FAST y`     | `[TensorVar(x), TensorVar(y)]`    | —                             |
|  3   | `BINARY_ADD`      | `[TensorVar(add_0)]`              | `add_0 = torch.add(x, y)`     |
|  4   | `STORE_FAST z`    | `[]`                              | —                             |
|  5   | `LOAD_FAST z`     | `[TensorVar(add_0)]`              | —                             |
|  6   | `LOAD_CONST 2`    | `[TensorVar(add_0), ConstVar(2)]` | —                             |
|  7   | `BINARY_MULTIPLY` | `[TensorVar(mul_0)]`              | `mul_0 = torch.mul(add_0, 2)` |
|  8   | `STORE_FAST w`    | `[]`                              | —                             |
|  9   | `LOAD_FAST w`     | `[TensorVar(mul_0)]`              | —                             |
|  10  | `LOAD_METHOD sum` | `[MethodVar(mul_0, "sum")]`       | —                             |
|  11  | `CALL_METHOD 0`   | `[TensorVar(sum_0)]`              | `sum_0 = mul_0.sum()`         |
|  12  | `RETURN_VALUE`    | `[]`                              | `return sum_0`                |

Three details are worth noting:

- **Mixed tensor/constant ops (Step 7):** When one operand is a `TensorVariable` and the other is `ConstantVariable(2)`, `_binary_op` emits `torch.mul(add_0, 2)` with the literal `2` inlined directly into the node's arguments.
- **Deferred method calls (Steps 10–11):** `LOAD_METHOD sum` only resolves the method and pushes `MethodVariable(mul_0, "sum")`; `CALL_METHOD 0` emits the graph node. (Real CPython 3.10's `LOAD_METHOD` pushes two stack slots—`[method_or_NULL, self]`—to avoid allocating a bound method; `minidynamo` delegates `op_LOAD_METHOD` to `op_LOAD_ATTR` and keeps a single `MethodVariable` on the stack.)
- **Graph termination (Step 12):** `RETURN_VALUE` pops the final `TensorVariable` and emits the `output` node.

### Call Dispatch and Graph Breaks

Function and method calls converge on the same three-way decision (**pseudocode**):

```text
if this is a supported tensor operation:
    record a node and compute an example result
elif this is an allowed metadata query or pure call on constants:
    evaluate it now and wrap the constant result
else:
    reject this call
```

[Call dispatch](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/symbolic_interpreter.py#L391) and [tensor-method handling](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/symbolic_interpreter.py#L450) enforce those boundaries—rejecting unsupported bytecodes, keyword calls, arbitrary helpers, and non-tensor returns.

When real TorchDynamo encounters something it cannot trace, it does not fail outright (unless you pass `fullgraph=True`)—it triggers a **graph break**.

<aside markdown="1">

**A concrete graph-break example.** Suppose your `forward()` invokes a custom CUDA kernel through a raw `ctypes` binding or a third-party C extension that bypasses the PyTorch dispatcher. Without a registered custom op, Dynamo cannot represent that call as an FX node. In default mode, it cuts the graph at that instruction: everything before becomes **graph #1** (compiled with Inductor), the opaque call runs in eager Python against materialized tensors, and everything after starts **graph #2**. Because the fuser cannot see across that boundary, eliminating graph breaks in hot paths is one of the highest-leverage `torch.compile` optimizations. Registering the kernel via `torch.library.custom_op` instead lets Dynamo keep it as a single opaque node inside an unbroken graph.

</aside>

---

## 6. Code Generation Backends

With a captured `Graph` in hand, a backend turns that IR into a callable. `minidynamo/compiler.py` includes two small educational backends before we wire our graphs into real Inductor in Section 8.

### The Python Backend

Our default backend walks the graph in topological order—placeholders become parameters, each op node becomes an assignment, and the output node becomes a `return`. For our running example, it emits:

```python
def compiled_fn(x, y):
    add_0 = __fn_add_0(x, y)
    mul_0 = __fn_mul_0(add_0, 2)
    sum_0 = mul_0.sum()
    return sum_0
```

The compiler runs `exec()` with a globals namespace binding `__fn_add_0` to `torch.add` and `__fn_mul_0` to `torch.mul`. (The [full emitter](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/compiler.py#L26) also handles nested arguments, non-literal constants, and name collisions.)

Pre-binding callables skips `LOAD_GLOBAL torch` + `LOAD_ATTR add` on explicit `torch.*` calls, while every operation still goes through Python bindings, `libtorch`'s C++ dispatcher, and separate GPU kernel launches. This backend exists to prove our captured graph reproduces the original computation—real TorchDynamo hands FX graphs straight to optimizing backends like Inductor rather than generating Python source for speed.

### The TorchScript JIT Backend

The [JIT backend](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/compiler.py#L143) adds one line after Python codegen:

```python
compiled_fn, source = compile_graph(graph)
traced_fn = torch.jit.trace(compiled_fn, example_inputs)
```

Lowering to TorchScript moves the entire op sequence into a single C++ call _and_ unlocks TorchScript's own optimizer, including its CUDA elementwise kernel fuser (TensorExpr/NNC). As the H200 profiler results in Section 8 confirm, TorchScript fuses our elementwise chain too—making it a genuinely different optimizing runtime rather than an unfused baseline. Note that TorchScript is in maintenance mode and `torch.jit.trace` is deprecated in recent PyTorch releases, so treat this backend as a comparative lowering target rather than something to build new systems on.

---

## 7. Guards, Caching, and the `compile()` Decorator

A compiled callable is only valid as long as the assumptions made during tracing still hold. A graph specialized for `(3, 4)` `float32` tensors may broadcast differently, have different memory strides, or target the wrong device when called with `(5, 6)` inputs.

### Building and Inspecting Guards

**Guards** encode trace-time assumptions as boolean predicates. Conceptually, a shape guard snapshots the example tensor's shape during tracing and compares every future call against it (**pseudocode**):

```text
during tracing:  remember expected_shape = (3, 4)
on a later call: require shape(new_x) == expected_shape
```

In practice, [`GuardSet.from_example_inputs`](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/guards.py#L109) checks far more than shape: argument count, exact tensor type, shape, dtype, device, strides, storage offset, `requires_grad`, conjugate/negative view flags, grad/inference/autocast modes, default dtype, and CUDA's current device. During tracing, the interpreter appends identity guards on every global and `torch` attribute read; before caching, the decorator also guards `fn.__code__`.

Real TorchDynamo's guards go even further—checking type IDs, object identity, dict version tags, and nested container structures—and compile hot checks into C++ to avoid Python lambda overhead.

<figure class="minidynamo-figure">
  <picture>
    <source media="(max-width: 700px)" srcset="/assets/img/minidynamo/cache-and-guards-mobile.svg">
    <img src="/assets/img/minidynamo/cache-and-guards.svg" alt="The first cache entry misses. The second matches and executes. The third is not checked.">
  </picture>
</figure>

### Wiring the Decorator and Cache Lifecycle

Each `@minidynamo.compile`-wrapped function owns its own cache list of `(GuardSet, compiled_fn)` pairs. The [full decorator](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/__init__.py#L45) follows this loop (**pseudocode**):

```text
on each call with inputs:
    validate inputs
    for (guards, compiled_fn) in cache:
        if all guards pass:
            return compiled_fn(inputs)

    graph, guards = trace(fn, inputs)
    compiled_fn = backend(graph)
    guards.add(function code is unchanged)
    cache.append((guards, compiled_fn))
    return compiled_fn(inputs)
```

Running three calls on our decorated `fn(x, y)` walks the entire lifecycle:

```python
import torch
import minidynamo

fn = minidynamo.compile(fn)

# Call 1 (cold): cache miss -> traces, compiles, records guards, caches, runs
a, b = torch.randn(3, 4), torch.randn(3, 4)
torch.testing.assert_close(fn(a, b), fn._original(a, b))
assert len(fn._cache) == 1

# Call 2 (warm, matching metadata & context): guards pass -> jumps straight to compiled_fn
fn(torch.randn(3, 4), torch.randn(3, 4))
assert len(fn._cache) == 1

# Call 3 (shape change): inspect why entry 0 misses, then trigger recompilation
x_new, y_new = torch.randn(5, 6), torch.randn(5, 6)
# Reports shape AND row-stride mismatches for both contiguous inputs:
failing = fn._cache[0][0].failing_guards(x_new, y_new)
fn(x_new, y_new)
assert len(fn._cache) == 2
```

Notice why [guard inspection](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/guards.py#L88) reports _both_ shape and stride mismatches for contiguous `(5, 6)` tensors: changing the column width from `4` to `6` changes the row stride from `(4, 1)` to `(6, 1)` as well. Future `(3, 4)` calls now hit entry 0, `(5, 6)` calls hit entry 1, and any unseen signature appends entry 2.

| Call Pattern                   | Work Performed       | Typical Latency (Real `torch.compile`) |
| :----------------------------- | :------------------- | :------------------------------------- |
| First call (cold)              | Full trace + compile | Milliseconds to seconds                |
| Steady-state call (cache hit)  | Guard checks only    | Microseconds                           |
| New shape / dtype (guard miss) | Re-trace + recompile | Milliseconds to seconds                |

This explains a common production pitfall: if a workload feeds a new sequence length or batch size on every step without dynamic shapes enabled, every call misses the cache and pays full compilation overhead (until hitting `torch._dynamo.config.recompile_limit` and falling back to eager). Checking **recompilation rate** (`TORCH_LOGS="recompiles"`) is one of the fastest ways to diagnose a disappointing `torch.compile` run.

---

## 8. Where Does the Speedup Actually Come From?

With the full pipeline built, let's measure what each layer costs and verify where `torch.compile`'s wins actually originate.

### Anatomy of an Eager GPU Operation

Between Python evaluating `x + y` and the GPU completing the addition, an eager op traverses five layers whose relative weights shift with tensor size and device—and whose host and device work can overlap asynchronously:

| Layer                                               | Paid By                     |
| :-------------------------------------------------- | :-------------------------- |
| 1. CPython bytecode dispatch                        | CPython interpreter         |
| 2. Python-level method resolution and bindings      | CPython + PyTorch           |
| 3. PyTorch C++ dispatcher (device, autograd, vmap…) | `libtorch`                  |
| 4. Kernel submission onto the CUDA / MPS stream     | Host runtime and GPU driver |
| 5. Kernel execution (compute + memory traffic)      | GPU                         |

"Removing Python overhead" usually refers to rows 1–2. Our Python backend trims only a slice of those top rows (skipping attribute lookup on explicit `torch.*` calls), leaving rows 3–5 untouched.

### The Benchmark Workload and Two Hardware Regimes

Our reproducible CUDA benchmark ([`examples/benchmark_publication.py`](https://github.com/itsdaniele/minidynamo/blob/main/examples/benchmark_publication.py)) times `many_ops`: eleven chained elementwise operations followed by a scalar reduction:

```python
def many_ops(x, y):
    a = x + y
    b = a * 2
    c = b - x
    d = c * y
    e = torch.relu(d)
    f = e + x
    g = f * 3
    h = torch.sigmoid(g)
    i = h - y
    j = i * x
    k = torch.tanh(j)
    return k.sum()
```

Running this exact function at two sizes—**`32 × 32`** and **`2048 × 2048`** (`float32`)—exposes two completely different performance regimes:

- **At `32 × 32` (`4 KB` per tensor) — overhead-bound:** Each kernel finishes in nanoseconds, so total wall time is dominated by **host dispatch, guard checks, and kernel launches**.
- **At `2048 × 2048` (`16.8 MB` per tensor) — memory-bandwidth-bound:** Twelve unfused kernels perform **18 reads + 11 writes = 29 full-tensor transfers** (~487 MB of logical memory traffic across HBM and L2 cache, with all intermediates `a`–`k` kept live in Python locals until return). A fused kernel reads `x` and `y` **once** (~33.6 MB) and keeps intermediates in registers—cutting memory traffic by an order of magnitude.

### Verified H200 Measurements

We ran all seven variants on one **NVIDIA H200** (`Python 3.10.20`, `PyTorch 2.10.0+cu128`, `CUDA 12.8`) in inference mode with CUDA graphs disabled in both Inductor paths (so the table compares kernel generation rather than CUDA-graph replay). Each entry is the median amortized wall time in **microseconds per call** across 15 randomized-order trials of 1,000 calls after 500 warmup calls, bracketed by `torch.cuda.synchronize()`. `torch.compile` uses `fullgraph=True, dynamic=False`. Full raw trials (including small-input host variation), hashes, and profiler events are archived in [`benchmarks/h200-publication.json`](https://github.com/itsdaniele/minidynamo/blob/main/benchmarks/h200-publication.json) (the same CUDA allocation passed 244 tests, with 4 MPS-only tests skipped).

| Callable                         | 32 × 32 (μs) | 2048 × 2048 (μs) | Kernels @ 2048 × 2048 |
| :------------------------------- | -----------: | ---------------: | --------------------: |
| Eager PyTorch                    |         59.4 |            129.7 |                    12 |
| Generated Python, no guards      |         59.7 |            129.6 |                    12 |
| `minidynamo` Python, with guards |         77.5 |            129.7 |                    12 |
| TorchScript, no guards           |         13.4 |             29.4 |                     2 |
| `minidynamo` JIT, with guards    |         30.8 |             39.8 |                     2 |
| `minidynamo` + Inductor, guarded |         31.3 |             47.4 |                     2 |
| `torch.compile`, static shapes   |         40.4 |             57.4 |                     2 |

Read that table carefully—every single row teaches something real about GPU systems (and keep in mind these are measurements of a single 12-op toy benchmark, not universal rankings):

1. **Graph capture alone gives 1.00×.** Raw generated Python (`59.7 μs` / `129.6 μs`) is indistinguishable from eager (`59.4 μs` / `129.7 μs`) and launches the exact same **12 compute kernels** (11 `vectorized_elementwise_kernel` + 1 `reduce_kernel`).
2. **Asynchronous GPU overlap hides host guard cost on large shapes—and exposes it on tiny ones.** Subtracting raw from guarded timings does not isolate pure guard latency because host checks can overlap earlier GPU work. At `32 × 32`, our Python lambda guards add **+17.8 μs** directly onto the critical path (`59.7 → 77.5 μs`); at `2048 × 2048`, those exact same guard checks add **+0.1 μs** (`129.6 → 129.7 μs`) because the CPU runs them while the GPU is still busy executing the previous iteration's kernels.
3. **TorchScript fused the elementwise chain too.** A separate CUDA profiler pass confirmed **2 compute kernels** for TorchScript at both sizes: one TensorExpr-fused elementwise kernel (`fused_add_mul_sub_m_...`) plus `at::native::reduce_kernel`. So TorchScript's speedup (`129.7 → 29.4 μs`) is _not_ merely "removing Python/C++ overhead"—it is kernel fusion plus a lean C++ runtime.
4. **Why raw TorchScript beat `torch.compile` on this 12-op microbenchmark—and why that reverses on real models.** Notice two things in the profiler trace:
   - At `32 × 32`, Inductor fused everything—including `sum()`—into **1 single persistent Triton kernel** (`triton_per_fused_..._0`), whereas at `2048 × 2048` it split the 4M-element reduction into **2 Triton kernels** (`triton_red_fused_..._0` + `triton_per_fused_..._1`).
   - With CUDA graphs disabled, `torch.compile` (`57.4 μs`) pays ~10 μs more fixed per-call runtime wrapper overhead than our direct `minidynamo + Inductor` bridge (`47.4 μs`), which in turn pays Triton launch/reduction overhead compared to raw TorchScript (`29.4 μs`). On a 12-op microbenchmark, 10–20 μs of host runtime scaffolding is visible; on real multi-layer models—especially with CUDA graphs enabled, backward passes, matmul epilogues, or reductions like Softmax/RMSNorm where TorchScript's legacy fuser stalls—Inductor's fusion, memory planning, and CUDA-graph replay dominate.

### Where Inductor Wins in General

Across full workloads, Inductor speeds up captured graphs through three mechanisms—none of which exist in our Python replay backend:

- **Kernel fusion:** Generates fused Triton (GPU) or C++/OpenMP (CPU) kernels across chains of memory-bound ops, keeping intermediate tensors in registers or shared memory instead of round-tripping through HBM.
- **Launch-overhead collapse (CUDA Graphs):** When shapes repeat across steps (steady-state training or autoregressive decoding), eligible CUDA graphs can be recorded once and replayed as a single launch (`mode="reduce-overhead"`), eliminating most host dispatch overhead.
- **Memory planning:** Seeing the full tensor-lifetime DAG lets Inductor allocate and reuse intermediate buffers statically instead of churning the caching allocator op by op.

### Driving Real TorchInductor with `minidynamo`

Because **graph capture (Dynamo)** and **graph optimization (Inductor)** are separate layers, we can unplug real TorchDynamo and feed `minidynamo`'s captured graph directly into real TorchInductor.

In production `torch.compile`, three stages sit in sequence:

```text
Python bytecode ──▶ TorchDynamo (FX Graph) ──▶ AOTAutograd (ATen Graph) ──▶ TorchInductor (Triton / C++)
```

Between Dynamo and Inductor sits **AOTAutograd**, which uses `make_fx` and `FakeTensor`s to decompose high-level `torch.*` ops into canonical Core ATen operators (and jointly trace backward graphs for training). For forward inference, we can replicate that lowering handoff directly:

```python
interpreter = SymbolicInterpreter(fn._original, (a, b))
graph = interpreter.run()
gm = to_fx_graph_module(graph)
aten_gm = make_fx(gm)(a, b)
compiled = compile_fx_inner(aten_gm, [a, b])
```

`make_fx` re-traces the FX module at the ATen dispatch layer, lowering surface ops like `torch.add` into `torch.ops.aten.add.Tensor` before handing the graph to `compile_fx_inner` (Inductor's private entry point, pinned to PyTorch `2.10.0`). The [complete guarded bridge](https://github.com/itsdaniele/minidynamo/blob/7d09d8953f58e93fd4c825219895c891d32a3474/minidynamo/inductor.py#L114) also validates inputs, checks guards (raising on mismatch rather than recompiling), and adapts Inductor's list-input/tuple-output calling convention. Because it bypasses AOTAutograd's functionalization and decomposition pipeline, it is an inference-only educational bridge—some ops our tracer accepts (like device-changing `.to()`) can still fail there.

On the parity tests in `tests/test_inductor_parity.py` and `tests/test_cuda.py`, feeding `minidynamo`'s graph through `make_fx` + `compile_fx_inner` produces **identical normalized ATen graphs and identical generated C++ (CPU) and Triton (CUDA) kernels** as real `torch._dynamo.export` across four small programs plus `many_ops` at `2048 × 2048` (archived in [`benchmarks/h200-inductor-evidence.json`](https://github.com/itsdaniele/minidynamo/blob/main/benchmarks/h200-inductor-evidence.json)). Once a tracer emits an equivalent FX graph, Inductor produces the exact same kernels regardless of which frontend captured it.

---

## 9. From `minidynamo` to Real `torch.compile`

`minidynamo` exposes the architectural spine of TorchDynamo, but turning a straight-line educational tracer into a production compiler for arbitrary PyTorch codebases requires solving five much harder problems:

### PEP 523 Frame Evaluation, Bytecode Rewriting, and Continuation Functions

Real Dynamo also uses `dis.get_instructions()` inside its [bytecode transformation machinery](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/_dynamo/bytecode_transformation.py), but it does not wrap functions in a Python decorator. Instead, it registers a C-level **frame evaluation hook** via [PEP 523](https://peps.python.org/pep-0523/) (`_PyInterpreterState_SetEvalFrameFunc`) that intercepts eligible frames whenever compilation is active.

Rather than returning a standalone generated Python function, Dynamo **rewrites the frame's bytecode** to call the compiled FX graph directly and attaches a linked list of `(C++ guard_check_fn, compiled_code)` entries to the function's `PyCodeObject` via CPython's `co_extra` scratch slot. On a **graph break**, Dynamo synthesizes bytecode that runs compiled graph #1, lets CPython execute the unsupported instruction eagerly, and then invokes a newly generated **resume (continuation) function** containing the remaining bytecode—which PEP 523 intercepts and compiles as graph #2.

### Function Inlining

When `fn()` calls `helper()`, `minidynamo` rejects the call. Real Dynamo **inline-traces** into callees by recursively walking `helper`'s bytecode without concretely running `helper`'s frame—flattening deep `nn.Module.forward()` call stacks into a single FX graph so Inductor can fuse across module boundaries.

### AOTAutograd and Training Graphs

Our Inductor bridge handles forward inference only. During training, **AOTAutograd** uses `FakeTensor`s and `make_fx` to trace both forward and autograd backward passes ahead of time into a joint ATen graph, runs a **min-cut partitioner** to decide which intermediate activations to save versus recompute (minimizing memory traffic), and hands separate forward and backward graphs to Inductor.

### Control Flow and Dynamic Shapes (`SymInt`)

`minidynamo` rejects jump and loop opcodes (`POP_JUMP_IF_FALSE`, `FOR_ITER`, etc.) and guards on exact static shapes. Real Dynamo handles control flow by **specializing and guarding**: if a branch checks a trace-time property like `if x.shape[0] > 5:`, Dynamo evaluates it, traces only the taken branch, and installs a guard on that condition.

To avoid recompilation storms when batch sizes or sequence lengths vary, PyTorch 2 introduces **symbolic shapes (`SymInt`)**. Instead of guarding `x.shape[0] == 32`, Dynamo binds the varying dimension to a SymPy-backed symbolic integer `s0`, propagates symbolic expressions through `FakeTensor` meta kernels, and installs looser guards (e.g., `s0 >= 2`) so one compiled Triton kernel covers many input sizes.

### Side Effects, Aliasing, and 200+ `VariableTracker` Subclasses

Real PyTorch models mutate tensors in place (`x.add_(1)`), update Python lists and dicts, modify `nn.Module` buffers, and pass views sharing storage. Real Dynamo's 200+ `VariableTracker` subclasses—paired with a `SideEffects` tracker—record Python-level mutations during tracing and emit bytecode to replay them faithfully once the compiled graph returns.

---

## 10. Summary

Stripped to its essentials, `torch.compile` is a cleanly layered compiler pipeline:

1. **Intercept** Python execution at the bytecode boundary before eager dispatch occurs.
2. **Symbolically interpret** each instruction over typed `VariableTracker` wrappers, recording tensor ops into a flat DAG (`Graph`) while folding trace-time constants.
3. **Compile** that graph with an optimizing backend (Inductor) that fuses memory-bound chains into Triton or C++ kernels, collapses launches, and plans memory.
4. **Guard** every input property and trace-time assumption so cached artifacts stay sound.
5. **Cache** compiled code behind fast guard checks, amortizing compilation cost across steady-state calls.

Building even a tiny version makes two practical lessons hard to unsee: **graph capture and kernel optimization are separate jobs**, and **steady-state performance lives or dies by guard stability, graph breaks, and whether your workload is overhead-bound or memory-bandwidth-bound**.

<div class="l-body" markdown="1">

_The full source code, 244 tests, and H200 benchmark records for minidynamo live at [github.com/itsdaniele/minidynamo](https://github.com/itsdaniele/minidynamo). Every module is heavily commented and written to be read linearly._

</div>

---

## References & Further Reading

- Jason Ansel, Edward Yang, Horace He, Natalia Gimelshein, et al. [_PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation_](https://docs.pytorch.org/assets/pytorch2-2.pdf). ASPLOS 2024 ([ACM DL](https://dl.acm.org/doi/10.1145/3620665.3640366)).
- PyTorch Documentation. [_TorchDynamo Deep-Dive_](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_deepdive.html).
- Brett Cannon and Dino Viehland. [_PEP 523 — Adding a frame evaluation API to CPython_](https://peps.python.org/pep-0523/).
- Horace He. [_Making Deep Learning Go Brrrr From First Principles_](https://horace.io/brrr_intro.html) (2022).
- PyTorch Source. [_TorchScript Overview & Fusion Backends_](https://github.com/pytorch/pytorch/blob/main/torch/csrc/jit/OVERVIEW.md).

---

<div class="appendix" markdown="1">

## Appendix: File Map

| File                                 | Purpose                                                              |
| :----------------------------------- | :------------------------------------------------------------------- |
| `minidynamo/__init__.py`             | The `compile()` decorator—ties together all five pipeline stages     |
| `minidynamo/symbolic_interpreter.py` | Bytecode walker—CPython stack emulator over `VariableTracker`s       |
| `minidynamo/variable_tracker.py`     | Four symbolic value types (`Tensor`, `Constant`, `Torch`, `Method`)  |
| `minidynamo/graph.py`                | Computation graph IR (`Node` + `Graph`)                              |
| `minidynamo/compiler.py`             | Code generation backends (`python` + `jit`)                          |
| `minidynamo/guards.py`               | Input metadata, execution-context, and global/attribute guard checks |
| `minidynamo/inductor.py`             | Shared guarded, inference-only FX/ATen/Inductor bridge               |
| `examples/benchmark_publication.py`  | Reproducible H200 measurements and profiler records                  |
| `examples/benchmark.py`              | Performance analysis: where speedup comes from                       |
| `examples/benchmark_mps.py`          | GPU benchmark: Python vs. JIT vs. Inductor                           |
| `examples/benchmark_transformers.py` | Transformer-style fusion pattern benchmark                           |
| `examples/inductor_integration.py`   | Plugging into the real Inductor backend                              |

</div>

**[Code on GitHub: itsdaniele/minidynamo](https://github.com/itsdaniele/minidynamo)**
