# The DSL question: one description, several outputs

Written 2026-11-14, companion to `../rust-core-plan.md`. Not decided, not started. (memory) marks facts about outside tools
that I recall and have not checked.

## 1. What you asked for

A core library in Rust, with Python and TypeScript bindings, where something like a Gaussian process "isn't defining anything
strictly new": it is a recipe over the core. If there were only Python bindings, such recipes would be written in Python; with
two hosts they would be written twice, so you want one description from which each host's code is generated, something like
pandoc for our use case. You also said the core library itself should end up less cluttered, and that a Stan-like way of defining
models is one idea, but needs import bindings and the like, which is not ideal. And a second idea: write everything in Rust and
translate Rust directly into the other languages.

## 2. The pandoc idea, stated precisely

Pandoc works because it has one internal document model (the AST), many readers into it and many writers out of it. For us
the equivalent is an **intermediate description of the library's surface**, and the question is who writes it and what the
writers are.

```
 readers (where the description comes from)         writers (what is generated)
 ------------------------------------------         ------------------------------------------
 Rust attributes on functions and types   ----+--->  PyO3 module + .pyi stubs
 recipe files (data, schema-checked)      ----+--->  wasm-bindgen module + .d.ts + TypeScript wrapper
 model-language files (.omai, Stan-like)  ----+--->  documentation pages, agent index (llms.txt), api-surface
 embedded builders (Python/TS code that       |      cross-language examples and conformance tests
 build the same IR)                       ----+--->  JSON Schema, C header (if ever)
                                                IR
```

The IR is not one thing. There are three kinds of content with three different best representations, and treating them as one
is the trap (section 3).

## 3. Three needs, not one

### A. The API surface (what functions, estimators, algorithms and types exist)

Who writes it: the library author, in Rust. Who reads it: the generators.
Best tool: **Rust is the source.** An attribute on a function or type records its name, argument types and defaults, docs and
examples into a registry, and also generates the glue. No second language to learn and no file that can disagree with the code.

```rust
/// Log of the sum of exponentials, stable for large inputs.
///
/// @example logsumexp([1000.0, 1000.0]) // => 1000.6931471805599
#[omai::export(name = "logsumexp", since = "0.2")]
pub fn logsumexp(x: &Tensor, axis: Option<i64>, keepdims: bool /* default false */) -> Result<Tensor> { ... }
```

The macro produces: a PyO3 function with keyword arguments and defaults, a wasm-bindgen function plus an options-object
wrapper in TypeScript, the `.pyi` and `.d.ts` entries, a docs entry, and a test that runs the example in each host.

Rust has no default arguments and no overloading, so defaults come from `Default` config structs: the Python wrapper makes them
keyword arguments, the TypeScript wrapper an options object. This matches how the library already treats hyperparameters (a
`Space` with defaults), so it is natural here.

Limits to design for: only a **boundary type set** can appear in an exported signature (`f64`, `i64`, `bool`, `String`,
`Tensor`, `Vec<T>`, `Option<T>`, `Key`, `HostFn`, and structs or enums that derive `Contract`). Generics, lifetimes and trait
objects stay inside the crates; the registry exposes them through names (a string selects an implementation).

### B. Recipes (an estimator is a configuration of the core)

Your Gaussian process example. In omai an estimator is already "a configuration (a `Space`), slots filled from tables of
library options, a contract of paths on the tape, and probes." That _is_ a recipe language; it is simply written in
TypeScript today. The step is to make it **data**: a tree of choices that validates against the estimator's `Space`.

```yaml
# gp-regression.recipe.yaml  (a sketch; the schema comes from the Space, so it can be checked and autocompleted)
estimator: gp
kernel: rbf(lengthscale=1.0) * periodic(period=7.0, lengthscale=0.5) + white(noise=0.1)
likelihood: gaussian
mean: constant
solver: { kind: cholesky, jitter: 1e-9 }
hyper: # an outer loop over kernel hyperparameters, as in ep-grid
  method: evidence
  optimiser: lbfgs
```

Python builds the same thing as `omai.gp(kernel="rbf(1.0) * periodic(7.0)", ...)` (generated keyword arguments), TypeScript as
`gp({ kernel: '...', ... })` (generated options type), and a file loads it with `omai.load("gp-regression.recipe.yaml")`. All
three produce the same `Config`, so the same result. No new "estimator" code in either host; they only fill the config.

A small **expression syntax inside recipes** is worth having for kernels, bijector chains and transformations, where algebra is
the natural notation: `rbf(ls=1) * periodic(p=7) + white(0.1)`, `exp ∘ affine(2, 1)`. This is a tiny grammar (a few dozen
lines of parser), not a language.

### C. Probabilistic models (equations)

Who writes it: a modeller. This is where a text language earns its keep, because the model is the thing the user is
thinking about. Stan is the reference; the idea in omai is that the output is not a program to be run by one engine but the
existing **factor graph** (`ModelSpec`: ranges, plates, nodes, factors, data) that every engine, EP and VMP, the variational
suite and the samplers, can read.

A sketch of a hierarchical logistic regression, close to the plated logistic model of the EP work:

```
model logistic_regression
  range row  = 150
  range feat = 3
  data  X[row, feat]
  data  y[row]  in {0, 1}

  w[feat] ~ Normal(0, 3)
  y[row]  ~ Bernoulli(sigmoid(X[row, :] . w))
end
```

and the same graph written with an embedded builder (the route that needs no new syntax; this is how PyMC and Pyro feel):

```python
with omai.Model("logistic_regression") as m:
    row, feat = m.range("row", 150), m.range("feat", 3)
    X, y = m.data("X", [row, feat], X_values), m.data("y", [row], y_values, support=(0, 1))
    w = m.node("w", Normal(0, 3), dims=[feat])
    m.observe("y", Bernoulli(sigmoid(X @ w)), plate=row, value=y)
posterior = omai.infer(m, method="ep", damping=0.2)
```

```ts
const m = model('logistic_regression', ({ range, data, node, observe }) => {
  /* the same, as a builder */
})
```

Both the text file and the two builders produce the same `ModelSpec` JSON; the Rust compiler front end validates it, derives
the structure (plates, conjugacy, which operators apply) and hands it to an engine. Anything the graph cannot express stays
possible through a host callback or a Rust-implemented operator (the "custom factor" route the EP engine already has).

Why a text language at all, given the builders: (1) a model in a file is readable, diffable, citeable and can be put on a
documentation page and run in the browser or from the command line; (2) it is one syntax for both hosts; (3) it makes the
model a **value** that tools can inspect (draw the plate diagram, list the conjugate pairs, say why an engine was chosen),
which fits the library's inference planner. Why not only a text language: tooling cost (parser, errors, editor support) and
the risk of building a worse general-purpose language. The recommendation is to do the builders first, because they produce
the IR with no parser, and add the text front end later if people want files.

## 4. Options compared

| option                                                                                              | single source of truth    | expressive                                     | tooling cost                                         | host-language feel    | risk                                                                                                 |
| --------------------------------------------------------------------------------------------------- | ------------------------- | ---------------------------------------------- | ---------------------------------------------------- | --------------------- | ---------------------------------------------------------------------------------------------------- |
| **O1** Rust attributes generate the bindings (A)                                                    | yes, the Rust             | high (any Rust inside, boundary types outside) | macro work, once                                     | generated, thin       | proc-macro complexity; only the boundary type set is exposed                                         |
| **O2** External interface file (a `.omai`/UDL/protobuf-like IDL) generates Rust traits and bindings | yes, the file             | limited to the IDL                             | an IDL, a generator, plus Rust glue                  | consistent            | a second language for the author; can drift from the Rust unless the Rust is generated too           |
| **O3** Stan-like model language (C)                                                                 | the model file            | for models only                                | parser, type checker, errors, editor support         | one syntax everywhere | becomes a half-language; users want loops, functions, imports                                        |
| **O4** Embedded builders in each host (C)                                                           | the IR (JSON)             | as much as the host language                   | small: a builder per host, generated from the schema | idiomatic in each     | builder code is written per host unless generated                                                    |
| **O5** Recipes as schema-checked data (B)                                                           | the schema (from `Space`) | choices and small expressions                  | JSON Schema, a validator                             | easy                  | does not express new algorithms, only compositions                                                   |
| **O6** Write Rust and transpile Rust into the other languages                                       | the Rust                  | all                                            | Rust-to-TS and Rust-to-Python translation            | poor                  | not feasible in general (traits, lifetimes, ownership); and the bindings are already the translation |

On your second idea, O6: the bindings _are_ the "translation of Rust into the other languages". What differs between
a binding and a transpiler is that a binding calls the Rust, it does not reproduce it. That is the right result, since
reproducing it would put the logic back in each host. The only thing to translate is the **host-side ergonomics** (keyword
arguments, options objects, types), and the attribute macros generate that.

## 5. What this avoids (the "degenerate situations")

- Defaults, enum names and option names differing between Python and TypeScript. One definition, generated.
- Docs and examples that no longer match the code. Examples are run in every host in CI.
- Type stubs that lie. They are generated from the same description.
- An estimator implemented once in the core and again, slightly differently, in a host. Hosts hold no logic.
- Error messages and exception kinds that differ. One `OmaiError`, mapped.
- A third and fourth wrapper later (R, Julia, C) costing another full rewrite. A new writer on the registry, not a new port.

## 6. What could go wrong

- **Lowest-common-denominator API.** Rust idioms (generics, traits, lifetimes) do not map to Python or TypeScript. The
  boundary type set is small by design; richer Rust stays internal. The risk is an awkward API in a host; mitigated by a thin
  hand-written layer for the few places where the host deserves better (sessions as iterators, plotting helpers).
- **Generated code is hard to debug.** Keep the generated shims tiny and readable (they should look like what one would write
  by hand); put the logic in ordinary functions.
- **Macro and build time.** Proc macros add compile time, which matters on this laptop. Keep the macro thin and measure.
- **Versioning.** The registry should carry `since` and deprecation so that host packages can evolve; a schema version for the
  contracts.
- **A language grows.** A model language needs loops, functions, imports. Decide early what it will refuse (arbitrary
  computation); the escape hatch is a Rust operator or a host callback, and the builders.
- **Overlap with existing tools.** UniFFI (Mozilla; generates Python, Kotlin, Swift from one description) and Diplomat (ICU4X;
  generates C, C++, JavaScript/WebAssembly, Dart and others) solve the "one description, several bindings" part (memory). Neither
  was designed for numerical arrays and DLPack, and I do not know their current Python and WebAssembly support in the form
  we need. A **one-day spike** should check whether one of them can replace the generator for the surface (A), leaving us to
  build only what is specific (tensors, sessions, `Space`).

## 7. A staged path

1. **Registry and `#[omai::export]` for plain functions** (spike S1 in the plan): Python and WebAssembly, stubs and docs
   generated, one conformance case run in three hosts. Decide against UniFFI and Diplomat at this point.
2. **Contracts crate and `Contract` derive** (Tier 1 types): TypeScript and Python types generated from the Rust structs.
3. **Registry for algorithms and estimators**: `omai.algorithm(name, config)` and the `Config` trees; session handles; trace
   batches.
4. **Recipe files and the kernel expression syntax.**
5. **Embedded model builders** (Python, TypeScript) that emit `ModelSpec`, run on the EP engine first.
6. **Text model language**, only if the builders show the demand. Start from a grammar for the sketch in section 3C; reuse
   the existing `ModelSpec` validation as the type checker.

## 8. Questions for you

1. Is the three-way split (A surface by Rust attributes, B recipes as data, C models as builders first and text later) what you
   had in mind, or do you want one syntax to cover all three?
2. For models, do you prefer the Stan-like text file as the primary form (with builders generated from it), or the builders as
   primary (with the text file as an optional front end)? My recommendation is the second.
3. Should recipes be files users edit (YAML or TOML, JSON Schema in the editor), or only values built in code?
4. How far should the model language go: only distributions and plates, or also user-defined functions and loops? (My advice:
   distributions, plates, scans and named sub-models; nothing else.)
5. Do you want additional host languages (R, Julia) kept in mind when choosing the generator? It argues for a neutral
   registry format over PyO3- and wasm-specific macros.
