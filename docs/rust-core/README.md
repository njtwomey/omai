# Rust core notes (index)

Everything about the Rust-core idea lives in this folder (git-ignored scratch). Newest and most important first.
- `TOP-LEVEL-AND-DTYPES.md`: a re-cut of the top-level structure, op identity without numeric ids, and the dtype and promotion design.
- `CORE-v2.md`: the short coherent statement (mental models, profiles and backends, rewrite versus port, pushback, gaps, spikes).
- `PLAN-core-design.md`: the design plan (evidence from the code, tensors, probability, optimisation, determinism, propagation,
  observability, method for deriving the structure, prep work, phases, decisions).
- `skeleton.md`: the shape rules and top levels used to build the complete TOC.
- `TOC.md`: the table of contents at crate level, generated from the maps (version 2, all 2,275 TypeScript files mapped once).
- `QUESTIONS.md`: every open question in one place, each with a recommendation.
- `crosswalk.json`: old crate path to new crate path. `map-v1/` and `toc-v1/`: the first draft before the re-cut.
- `toc/`: the module-level trees of the four parts (their prose still uses the first draft's tier names; crate paths are current). `map/`: every TypeScript file mapped to its Rust module. `inventory/`: the TypeScript files
  with one-line summaries (generated).
- `review-inference-interface.md`, `review-redundancy.md`: the two reviews the plan rests on.
- `background/`: earlier notes (`rust-core-plan.md` first plan, `ep-native-core-rust-cpp.md`, `ep-on-the-gpu.md`, `DSL/` parked).

The proof of concept is not here: it is `poc/` at the repository root (yours; not touched).
