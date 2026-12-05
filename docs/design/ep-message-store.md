# The EP message store

How the message-passing engine keeps the message on every edge so that a step does not copy all of them. Today each step
makes a new state with a new array of messages (`messages.slice()`), which costs time in the number of edges $E$ whatever
the step changed. At 10,000 matches of TrueSkill through time (118,046 edges) the copy and the garbage it leaves are about
85% of a stepped run, 0.56 ms a step. This note designs a persistent store, with structural sharing, that keeps the
checkpoints and the replay exact. The passing agent left it as a decision ("batch a block's inner steps into one copy, or a
structural-sharing message store", in its report), and `docs/code-review/decisions.md` ("Design items")
asked for it with the live-run design (`live-run-without-copies.md`), which it helps: a persistent state can be a checkpoint
by reference.

## Recommendation

1. Replace the array of messages by a persistent two-level array, `MessageStore`: a top array of references to chunks of 256
   messages. Reading is two loads. A write copies the top array and one chunk ($E / 256 + 256$ references, about 720 for
   118,046 edges, not 118,046) and shares the rest. A step that writes several edges (a sweep, a factor, the refresh of
   deterministic factors) uses a builder that copies each chunk it touches once and freezes into the next store.
2. Use the same class for `candidates` and `residuals` of the residual schedule, which a step also copies (three copies a
   step, not one).
3. Leave the checkpoint format alone. `serialise` writes the messages as the nested arrays it writes now; `deserialise`
   builds the store from them. The JSON is byte for byte what it is, so every saved tape loads and the pinned
   trajectories and tapes (`testing/pins.ts`) must come out unchanged; that is the test of exactness.
4. Make the engine's functions take a small reader interface (`{ length, get(edge) }`) that the store and the builder both
   satisfy, so the arithmetic of the engine is not touched: only where a message is read or written changes. Bits are
   unchanged because no number is computed differently.
5. After the store, a persistent state can be a checkpoint by reference (`persistent: true` in `live-run-without-copies.md`):
   the 9.5 ms that serialising 14,998 edges takes at each checkpoint becomes nothing.

What it does not do: an observed step still costs $O(V + E)$ for the marginals and the evidence (200 ms at 14,998 edges,
twenty thousand times the step), so a run that records every step gains nothing; the gain is for runs that step and observe
rarely (TrueSkill through time, `iterate`, sessions that log every $n$ steps, a verdict check at each step). Under variational
message passing with deterministic factors `refreshDefined` loops over every factor each step (`_arguments.ts:53`), a cost
the store does not touch.

## What there is

`MpState` (`message-passing/engine/state.ts:72-104`) holds `messages`, a message (an array of natural parameters) for each
edge (`:75`), `start`, the beliefs at the start of the sweep (`:77`), `frozen`, the messages flooding computes from
(`:79`), and for the residual schedule `candidates` and `residuals` (`:92-93`).

A step is `advance` (`_advance.ts:98-174`). It copies the messages array (`messages = state.messages.slice()`, `:104` for
the residual schedule, `:153` for the others), writes the message of each edge of the group into the copy (`:115`, `:158`),
lets `refreshDefined` write the outputs of deterministic factors into it (`_arguments.ts:44-67`), and returns
`{ ...state, messages, ... }`. The residual schedule copies `candidates` and `residuals` as well (`:109-110`). A message
array is never written once its state is made; the engine depends on it: `knownFinite`, a weak set of arrays known to hold
no NaN (`_restart.ts:28-54`), `knownLargest`, a weak map from a residuals array to its largest value (`_restart.ts:60-72`),
and the priority queue of edges, which is reused while the residuals array is the one it was made for (`_advance.ts:43-55`),
are all keyed by the identity of an array.

`messagePassingAlgorithm` (`engine/run.ts:72-236`) builds the initial state from nested arrays (`:82-125`), steps and
restarts (`:127-130`), observes (`:170-221`), and serialises with `stateToJson(state)` and deserialises with
`stateFromJson` (`:222-234`), which is where the checkpoint format is fixed.

Consumers read `state.messages[e]` in these places:

| Where                                                                                                                                                    | What it does                                                                           |
| -------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `engine/_update.ts:29,66,127,158-161`, `_arguments.ts:21,47,72`, `_cavities.ts:18,48,66`, `cavity.ts:15,51`                                              | read a message, a belief (the product of the messages of a variable's edges), a cavity |
| `engine/evidence.ts:37,90,96,108`, `verdict.ts:41,58`, `_restart.ts:31,46,116`                                                                           | evidence, the verdict, finiteness                                                      |
| `engine/run.ts:77,83-98,127,203,222-234`                                                                                                                 | initial state, observe (`eta: [...state.messages[e]]`), serialise                      |
| `algorithms/skills.ts:312,432`                                                                                                                           | TrueSkill through time reads beliefs; copies its own `skills` array each step          |
| `algorithms/structured.ts:185,327-341,405` and `stochastic-vmp.ts:217,249,370,396,438,471,574`                                                           | states that extend `MpState`; the latter copies the messages row by row (`copyOf`)     |
| `probprog/inference/ep-multistart.ts:299,309,527`, `ep-grid.ts:657,675`, `_ep-grid-warm.ts:12-52`, `variational/methods/svi-collapsed-method.ts:214,241` | read the messages of a finished state, warm-start another run                          |
| `apps/showcase/.../how-expectation-propagation-works/compute.ts:158,256,287`, `.../how-long-until-it-fails/compute.ts:225`                               | read `stateAt(step).messages` as nested arrays (one makes a tensor of them)            |
| 53 test files that name `MpState` or compare `.messages`, `testing/pins.ts`, `testing/mp-variants.ts`                                                    | compare states and their JSON                                                          |

`algorithms/regions.ts` has a state of its own (`RegionState`, `:347`) with the same pattern (`state.messages.slice()`, `:674`,
and a `done` that scans every message for NaN, `:688`). The alpha, power, consistent, numerical and named algorithms
(`alpha.ts`, `power.ts`, `consistent.ts`, `numerical.ts`, `named.ts`) return the engine's `MpState` and need no change.

## Measurements

Node 24.22 on macOS, the engine source run directly, the machine shared (load average 8 to 30, figures carry 20 to 30% noise).
The scripts are in the session's scratchpad.

A chain of Gaussians (a prior on each variable, a coupling between neighbours), one message a step, serial schedule, on the
real engine:

| variables | edges  | step    | `messages.slice()` | step, residual schedule | three slices (`messages`, `candidates`, `residuals`) |
| --------- | ------ | ------- | ------------------ | ----------------------- | ---------------------------------------------------- |
| 250       | 748    | 5.6 µs  | 0.4 µs             | 50 µs                   | 0.9 µs                                               |
| 1,000     | 2,998  | 2.1 µs  | 1.7 µs             | 29 µs                   | 2.2 µs                                               |
| 5,000     | 14,998 | 12.3 µs | 4.1 µs             | 60 µs                   | 10.8 µs                                              |

TrueSkill through time, 10,000 matches among 500 players (59,273 factors, 118,046 edges, 19,273 skills), one block of the
schedule a step (`trueskillThroughTimeAlgorithm`, as the passing agent measured it): 560 to 630 µs a step. One
`messages.slice()` of 118,046 references costs 162 µs and a block takes two or three inner steps. Profiled over 600
steps with the sampler's own overhead left out: `advance` 65%, garbage collection 22%, the step of `skills.ts` 5%; so the copy
and its garbage are about 85%. `skills.slice()` (`skills.ts:432`, 19,273 estimates) costs 46 µs a step and is the next
cost after this one.

Where the time goes in an observed step, at 14,998 edges: step 9.5 µs, `done` 0.1 µs, `serialise` 9.5 ms, `deserialise`
16 ms, `observe` 200 ms.

A prototype of the stores in plain JavaScript (Eta arrays of 2 numbers), a step being one write and twelve reads at random
edges (a cavity and a belief), and a read of one message:

| edges   | array copy, step | chunks of 64 | chunks of 256 | chunks of 1,024 | 32-way trie | read: array | chunks of 256 | trie |
| ------- | ---------------- | ------------ | ------------- | --------------- | ----------- | ----------- | ------------- | ---- |
| 100     | 0.24 µs          | 0.15         | 0.17          | 0.11            | 0.10        | 1.5 ns      | 3.0           | 3.4  |
| 750     | 0.27 µs          | 0.16         | 0.34          | 0.36            | 0.10        | 1.8 ns      | 2.4           | 4.3  |
| 3,000   | 1.68 µs          | 0.10         | 0.17          | 0.71            | 0.13        | 2.1 ns      | 6.3           | 5.1  |
| 14,998  | 7.4 µs           | 0.17         | 0.23          | 0.53            | 0.15        | 4.2 ns      | 6.6           | 11.0 |
| 118,000 | 200 µs           | 1.45         | 1.05          | 1.09            | 1.11        | 8.0 ns      | 15.7          | 60.9 |

At 118,000 edges the step goes from 200 µs to 1.05 µs, 190 times, and a read costs about twice what an array read does (8
to 16 ns). At the sizes of the pages' graphs (under a thousand edges) the two are the same within the noise. The trie
writes as fast and reads four times slower at 118,000 edges (cache misses through four levels), so chunks are the better
shape. A write copies $E/B + B$ references for a chunk of $B$, least at $B = \sqrt{E}$ (343 at 118,000 edges); 256 costs
about 720 references there against 690 at the optimum, and for a small graph the chunk is the whole array, so the step
costs what it does now.

Predicted, not measured: the stepped TrueSkill run at 10,000 matches would go from 560 µs to about 90 µs a step (6 times),
the rest being the copy of `skills` and the work of the step.

## Design

### The store

```ts
/** A message on every edge, immutable: the next store shares what a step did not change. */
export class MessageStore<T = Eta> {
  readonly length: number
  get(edge: number): T
  /** A store with one message changed: copies the top array and one chunk. */
  with(edge: number, value: T): MessageStore<T>
  /** A builder for a step that writes several edges: each chunk is copied on its first write. */
  edit(): StoreEdit<T>
  /** The nested arrays, as the checkpoint writes them. */
  toArrays(): T[]
  static from<T>(rows: readonly T[]): MessageStore<T>
}
```

The chunk size is 256, a constant. A store of 256 messages or fewer is one chunk, so a small graph copies what it copies now
(one chunk, plus the top array of one reference). The builder reads through the same interface as the store:
`interface MessageReader<T> { readonly length: number; get(edge: number): T }`. `propose`, `argsOf`, `beliefOf`, `resolve`,
`beliefWithout`, `sweepChange`, `evidenceOf` and the verdict take a `MessageReader` where they take
`readonly (readonly number[])[]`, and index with `.get(e)` where they index with `[e]`. TypeScript finds every site: a class
has no index signature, so each `messages[e]` stops compiling.

`advance` opens a builder from the state's store (`state.messages.edit()`), writes into it where it writes into the copy now
(`messages[best] = resolve(...)` becomes `edit.set(best, ...)`, and `refreshDefined` takes the builder), reads from it as it
reads the copy, and freezes it into the new state. Flooding's `frozen` is the previous store, kept by reference as it is now.

`knownFinite` and `knownLargest` stay keyed by identity, now of the store; `carryFinite(previous, next, written)` means what
it means. `allFinite` scans the chunks. The priority queue's "made for this residuals array" test compares stores. None of
this changes.

### Checkpoints and replay

`MpState` is a type of the engine and the checkpoint is its JSON, so the JSON is the format: `serialise` is
`stateToJson({ ...state, messages: state.messages.toArrays(), candidates: ..., residuals: ... })` and `deserialise` builds the
stores with `MessageStore.from` after `stateFromJson`. A tape saved before the change loads, and a tape saved after it loads
in a build from before. A resumed run starts from the same numbers and takes the same steps, so replay is exact; the pins
that hash every state of a run (`trajectoryPin`, `tapePin` in `testing/pins.ts`) must be unchanged, with `trajectoryPin`
hashing `alg.serialise(state)` where it hashes `stateToJson(state)` now (a store is a class instance, which `stateToJson`
refuses, so the old call fails loudly rather than hashing the wrong thing).

Once `live-run-without-copies.md` lands, the engine declares `persistent: true`: a state is never changed after a step, and a
store is shared, not copied, by the next one. A checkpoint is then the state itself.

### Where it stays $O(E)$

- `observe`: the marginals of every variable and the evidence. A run that records a metric every step is dominated by it.
  An evidence kept as a sum over factors and updated for the factors a step moved would make it $O(\text{touched})$;
  that is a separate design.
- `endOfSweep` computes the beliefs of every variable ($O(V + E)$ once a sweep, as now).
- `refreshDefined` under VMP with deterministic factors (`_arguments.ts:53`), and `regions.ts`'s `done` (`:688`).
- `skills.slice()` in TrueSkill through time (`skills.ts:432`): the estimates also want a persistent array, which is the same
  class (`MessageStore<SkillEstimate>`).

## The running sums of the beliefs

Written after this note, by the change that stopped a variable with many edges from summing all its messages twice per update (the
review's DS-3). `MpState.sums` (`engine/_sums.ts`) holds, for each variable of an additive family with 64 edges or more, a row: the
sum of its messages and a bound on the rounding error of each entry. A step reads the belief and the belief without an edge from the
row (`RunningSums.belief`, `RunningSums.without`) and changes the row by the difference of the message it writes and the one it
replaces (`RunningSums.moved`), so only the one message `without` subtracts is read from the messages. What the store must keep in
mind:
- A step copies the array of rows (one entry per such variable, far fewer than the edges) and a row on its first write in the step.
  The array of rows is the same kind of thing as `messages`: a persistent `MessageStore<number[] | null>` can hold it, and `RunningSums`
  reads it through `get` and writes it through the builder.
- The rows belong to one array of messages: `RunningSums.of` uses a state's rows only when `madeWith` (a weak map from an array of
  messages to the rows made with it) says so, so a state whose messages were copied and changed elsewhere (the structured and the
  stochastic runs) is stepped from rows added up when first read. With the store the key is the store, by identity, as it is for
  `knownFinite`.
- The checkpoint holds the rows (`sums` in the state JSON; `adoptSums` checks them against the graph on reading, and a tape from
  before has none), so a run resumed in the middle of a sweep takes the steps of the original. `serialise` and `deserialise` through
  `toArrays` and `from` must carry the rows as the nested arrays they are now. A state of a graph with no such variable has no `sums` field,
  so its JSON and the pins of its runs are what they were.

## Migration

1. `message-passing/core/store.ts` (new): the class, the reader interface, the builder; unit and property tests against a
   plain array as the model (random writes, builders, structural sharing: a write copies at most one chunk).
2. The engine internals (`engine/*`) on the reader interface, the state on the store, `serialise` and `deserialise` through
   `toArrays` and `from`; the pins unchanged. This is one commit: the types change together.
3. `skills.ts` and `structured.ts`, `stochastic-vmp.ts` (which already copies rows; it builds a store from its rows).
4. `ep-multistart.ts`, `ep-grid.ts`, `_ep-grid-warm.ts`, `svi-collapsed-method.ts` and the two showcase files read
   `state.messages.toArrays()` or `.get(e)`.
5. The 53 test files: a comparison `expect(state.messages).toEqual(rows)` becomes `expect(state.messages.toArrays())...`; the
   helper `testing/mp-variants.ts` needs nothing (it compares `serialise` output).
6. `regions.ts` on the same store as a follow-up.

Verification, with the owner's limits on running tests: the engine's test files for `message-passing/engine` one at a time
(`_restart`, `engine`, `trajectory`, `reproduce`, `variational`, `verdict`, `flat-cavity`), `skills.test.ts`, and the EP
digest with `--only` for the programs a change can move, never the full suite.

## Where it would break

- A caller that indexes `state.messages[e]`, spreads it, `.map`s it or compares it with `toEqual`: the compiler finds the
  first three; the last fails in the test it is in. Nothing outside the repository reads it (the package's public surface
  is the type, and the type changes).
- `structuredClone` and `postMessage` of a state: a store is a class instance and loses its prototype in a clone. Sessions
  post tape deltas (events with JSON payloads), never states, so no code does this; the state is not posted.
- `stateToJson(state)` on a state is refused (a class instance). Code that serialises states generically
  (`testing/pins.ts`) uses `alg.serialise`.
- Reading is two loads, not one: 3 to 8 ns more a read. The inner loop of the belief of a variable with hundreds of edges
  (`cavity.ts:22-25`, which the comment calls "the innermost operation of a sweep") reads once for each edge; a step that
  reads a dozen messages pays about 50 ns more, 0.5% of the 9.5 µs a step costs on the chain above.
- Memory: a state kept by a checkpoint or a history keeps its chunks alive; consecutive states share almost all of them, so a
  history of $n$ states holds about $E + n (E/256 + 256)$ references where it held $n E$.

## Decisions

**D1. A two-level chunked array.**
Recommendation: chunks of 256 behind a reader interface, with a builder.
For: a step costs $O(E/256 + 256)$; reads cost two loads and measure 8 to 16 ns at 118,000 edges against 60 for a trie; the
shape is simple (a hundred lines) and keeps the immutable contract the engine's side tables depend on; small graphs are one
chunk and do not change.
Against: it is a new type in a hot path; every message read becomes a method call; a graph of a million edges has a top array of
about 4,000 references that a step copies (a few microseconds, not measured).
Alternatives, with what they cost:
- A persistent vector (a 32-way trie): the same writes, reads four times slower at 118,000 edges, more code.
- Change the array in place and give the algorithm a `snapshot` (the protocol allows it): no copy at all and no change of type;
  but every consumer that keeps a state across steps (a history, `iterate` callers, the tests that collect states, `stateAt` of
  the live step) must take a snapshot (an $O(E)$ copy each), and the identity-keyed side tables are wrong for an array that
  changes.
- Batch the inner steps of a TrueSkill block into one copy (an internal entry point `advanceMany`): about 3 times on
  TrueSkill through time and nothing elsewhere; a few lines. It can come first, and is worth having if the store waits.
- Do nothing: the copy is 0.3 µs at the sizes the pages use.

**D2. The same class for `candidates`, `residuals` and `skills`.**
Recommendation: yes, one generic class.
For: the residual schedule copies three arrays a step (10.8 µs against 4.1 µs at 14,998 edges); one implementation to test.
Against: `residuals` holds numbers, for which a chunk of 256 doubles in a typed array would copy faster than references to
boxed numbers; not worth a second class unless a measurement asks for it.

**D3. The checkpoint format stays the nested arrays.**
Recommendation: unchanged JSON through `toArrays`.
For: old and new tapes load in both directions; the pins are the test of exactness; no migration of saved runs.
Against: serialising still costs $O(E)$ (9.5 ms at 14,998 edges) until a checkpoint can be taken by reference
(`live-run-without-copies.md`, D4a); a chunk-wise format would be smaller where chunks repeat and is not needed.

**D4. `MpState` changes type.**
Recommendation: yes; the type is the engine's and the compiler lists the consumers.
For: no wrapper and no second state; the ten files of the engine folder, seven algorithm and inference files, two showcase files and
53 test files are mechanical edits found by the compiler.
Against: a public type changes (`MpState.messages` is read by two showcase stories and by anyone who read a state);
`stateAt(step).messages` is no longer an array of arrays: the showcase calls `toArrays()`.

**D5. Do not change `observe` in this change.**
Recommendation: leave it; design the incremental evidence separately.
For: the store is useful for the runs that do not observe every step, and the evidence is its own algorithm.
Against: a run that records every step (the default for pages) sees no speed-up from this change.

### Needing the owner

1. D1: the chunked store (recommended) against the cheap interim of batching a block's inner steps (3 times on TrueSkill
   through time only).
2. D4: whether `MpState.messages` may stop being an array in the public surface (the type and the two showcase readers).
3. Whether to do the incremental evidence (D5) in the same piece of work: without it a recorded run does not speed up.
