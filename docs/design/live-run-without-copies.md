# A live run without copies

How a run that is still being computed is read without copying it on every read, and how its checkpoints are kept without
being encoded to JSON as they are made. It answers two items of the autodiff efficiency review
(`docs/code-review/findings/core-autodiff-trace-efficiency.md`): AT-10 (tape reads copy and scan the whole tape) and
AT-6b (checkpoints kept as structured copies, JSON only at export). The owner approved both in principle
(`docs/code-review/decisions.md`, "Interfaces and defaults" 3 and "Design items"); this note is the design they asked for
before any code.

## Status

Items 1 to 3 of the recommendation are built (the indexed tape and the view, the readers and `seek` on the index, the lazily
encoded checkpoint); the worker's delta and `RemoteSession` on `since` (item 4's third commit) are not. Where the build differs from
the design: `resume` and `seek` decode the checkpoint's JSON (encoded once on first read and kept), not the copy, because a
`deserialise` need not be the exact inverse of a `serialise` and a seek must return what it returned before; `stepsOf` still
copies its list (it is the scheduler's, not the tape's); the tape behind `session.run()` is reached with `tapeOf(run)`, not a `Session.tape` member (the render package's `ReplaySession`
already has a private `tape`, and no session of it needs to change); `persistent` is declared by no algorithm yet (`testing/checkpoints.ts` is the test that has to pass first).

## Recommendation

1. Make the recorder's tape an append-only log with an index per path that is built on read, not on write: a read
   catches the index up over the events added since the last read, so recording pays nothing and a read costs
   $O(\text{new} + \text{points asked for})$ instead of $O(\text{tape})$. An event that a `keep` window forgets becomes a
   tombstone; the log is compacted when a quarter of it is dead.
2. Make `session.run()` return a view of the tape as it stood at the call, in constant time. The view is a `Run`
   exactly as today (its `events` is built from the log on first use), and `metricSeries`, `tensorSeries`, `messages`,
   `subSteps`, `frames`, `episodes` and `summary` answer from the index when the run they are given is a view. No call site
   changes (about 60 calls to `session.run()` outside tests). `seek` finds its checkpoint in an index of checkpoints. Code
   that wants only what is new asks the tape: `tape.since(cursor)`.
3. Capture a checkpoint as a copy of the state, not as JSON: the algorithm's `snapshot` when it has one, else a generic
   copy of the domain `stateToJson` already accepts (plain objects, arrays, typed arrays, tensors, keys). The event keeps
   the copy beside a `state` that calls `serialise` on the copy the first time someone reads it (export, worker transfer,
   a byte budget). `serialise` and `CheckpointEvent.state` keep their types and their JSON; what changes is when the
   encoding runs. A state that is persistent (the EP engine once it has the message store of `ep-message-store.md`) is
   captured by reference.
4. Do it in four commits that each pass the trace and render tests: the indexed tape and the view; the readers and `seek`
   on the index; the worker's delta and `RemoteSession` on `since`; the lazy checkpoint. The third and fourth are
   independent of each other.

What it buys depends on the length of the run. At 2,000 steps a read of the whole tape costs 0.1 ms and nothing needs
changing. At 20,000 steps a page with three charts spends 1.1 ms on each version of the tape (10 a second at most), about
1% of a core. At 200,000 steps it spends 12 ms (12% of a core), the worker that computes the run spends 8 ms on each of
the up to 25 deltas a second (20% of its thread), and the total over a run grows with the square of its length. The change
is for long runs and for the worker; it is not worth doing for the short runs of most pages.

## What there is

The recorder (`trace/tracer.ts:64-79`) keeps the events in an array. `run()` returns `{ schema, events: [...events] }`
(`tracer.ts:77`), a copy of the whole array. `forget` (`tracer.ts:72-76`) looks for the event from the end and splices it
out; the gating tracer calls it for the oldest event of a path that keeps a window (`trace/logging.ts:331-353`).

`session.run()` is `rec.run()` (`trace/session.ts:379`) and `stepsOf` copies its array (`session.ts:380`). `stateAt` passes
the recorder's live events to `seek` without a copy (`session.ts:333`), and `seek` scans every event for the last
checkpoint at or before the step (`trace/checkpoint.ts:92-98`).

The readers of `trace/query.ts` each scan every event: `metricSeries` (`query.ts:46-56`), `tensorSeries` (`71-73`),
`messages` (`87-89`), `subSteps` (`121-140`), `episodes` (`154-156`), `frames` (`170-174`), `runTree` (`194-203`) and
`summary` (`216-220`).

A checkpoint is made by the stepper: `run.checkpoint(t, algorithm.serialise(state))` (`trace/algorithm.ts:270-274`), and by
the session for a fork's first state (`session.ts:303-308`). `CheckpointEvent.state` is `Json` (`trace/events.ts:172-178`)
and `RunSchema` checks it as JSON (`events.ts:287`). It is read by `resume`, which hands it to `deserialise`
(`checkpoint.ts:57-69`, `algorithm.ts:349-354`), by `seek`, by the worker's delta (`render/src/producer/serve.ts:135`
leaves checkpoints out unless the page asks) and by `exportRun`, which is `JSON.stringify(run)` (`trace/replay.ts:21-23`).

The rule on state is in `trace/algorithm.ts:86-95` and `128-133`: a state need not be immutable, but an algorithm that
changes its state in place gives a `snapshot`, and "omitted, a state is kept as it is". Only 4 of the 509 definitions of
`serialise` in the engine sit beside a `snapshot` (`nn/decoding/beam.ts:243`, `signal/decompositions.ts:784`,
`learn/theory.ts:558` and `1420`); the rest follow the rule by not changing a state after `step` returns. Of the 509, 386
write `serialise: (s) => stateToJson(s)` verbatim and 16 more call `stateToJson` on something derived from the state; about
100 encode by hand.

The page reads the tape in `render/src/react/session/useSession.ts`. The tape grows on the worker or the main thread, and the
version the panels memoise on moves at most every `BUMP_MS` = 100 ms (`useSession.ts:249`). On each version the panels call
`session.run()` (`SessionPanels.tsx:401`, `TapeView.tsx:92`, `RowsPanel.tsx:187`, `Multiples.tsx:33`, `overlays.ts:67`) and
read a series for each chart (`scrub.ts:24`, `facets.ts:76`, `compare.ts:43-76`, `families.ts:128-226`, `trajectory.ts:24`).

When the session runs in a worker, `deltaOf` (`render/src/producer/serve.ts:127-156`) calls `session.run()`, filters out the
checkpoints (a second copy), compares the new events with the ones already sent, by identity from the start, to find the
common prefix, and slices off the rest; it runs at most every `postMs` = 40 ms (`serve.ts:106`, `279`). On the page,
`RemoteSession.run()` copies its events again (`render/src/producer/remote.ts:217-220`) and `applyDelta` truncates and
appends (`remote.ts:134-145`).

## Measurements

Node 24.22 on macOS, the engine source run directly, the real `session` with two scalar paths logged at every step and about
a hundred checkpoints. The machine was shared (load average 8 to 30), so each figure is the median of seven rounds and
carries 20 to 30% noise. The scripts are in the session's scratchpad; nothing in the repository changed.

| steps   | events  | `run()` | `metricSeries(run, 'a')` | `stateAt(0.75 n)` | worker delta (`run`, filter, prefix compare) |
| ------- | ------- | ------- | ------------------------ | ----------------- | -------------------------------------------- |
| 2,000   | 4,103   | 2.9 µs  | 37 µs                    | 17 µs             | 54 µs                                        |
| 20,000  | 40,103  | 68 µs   | 358 µs                   | 77 µs             | 598 µs                                       |
| 200,000 | 400,103 | 842 µs  | 4.1 ms                   | 1.76 ms           | 8.1 ms                                       |

Every column grows in proportion to the tape. The cost of a page on each version is `run()` plus one `metricSeries` for each
chart: 1.1 ms at 20,000 steps with three charts, 12 ms at 200,000.

A prototype of the index in plain JavaScript over events of the same shapes (a list of positions and two columns per metric
name, a sorted list of checkpoints):

|                                                                 | 40,101 events | 401,001 events |
| --------------------------------------------------------------- | ------------- | -------------- |
| `push` of an event                                              | 9.9 ns        | 7.8 ns         |
| `push` and index it as it is written                            | 39.5 ns       | 49.5 ns        |
| `metricSeries` by scan                                          | 298 µs        | 3.64 ms        |
| the same from the index (copies the column, $O(\text{points})$) | 62 µs         | 395 µs         |
| the last 100 points of a path (`since`)                         | 0.21 µs       | 0.12 µs        |
| `seek` by scan                                                  | 73 µs         | 842 µs         |
| `seek` from the checkpoint index                                | 0.014 µs      | 0.041 µs       |

Indexing as events are written adds 35 to 40 ns an event, which is 80 ns a step with two metrics, 6 to 10% of the 0.7 to 1.4
µs that recording a step costs now (measured on the session of the first table: 1.4 µs a step at 20,000 steps, 0.73 µs at 200,000). Building the index on read
moves the same work to the first read after the events arrive and leaves recording at today's cost.

Checkpoints, on the current code (the one-walk `stateToJson` of the tape batch has landed):

| state                                        | `stateToJson` | generic copy                | `stateFromJson` |
| -------------------------------------------- | ------------- | --------------------------- | --------------- |
| `{ x: Float64Array(1000), t }`               | 12 to 14 µs   | 1.4 µs                      | 21 to 28 µs     |
| two tensors of 1000 and 10 values, a counter | 14.3 µs       | 0.2 µs (tensors are shared) | 27 µs           |
| 3,000 messages of 2 numbers                  | 345 µs        | 139 µs                      | 359 µs          |
| 15,000 messages of 2 numbers                 | 2.1 ms        | 0.8 ms                      | 1.8 ms          |
| a history of 5,000 numbers                   | 66 µs         | 47 µs                       | 131 µs          |

The copy is 1.4 times cheaper for plain number arrays, 10 times for typed arrays and about 70 times for tensors, which a
copy can share because tensors are immutable by contract. The EP engine's whole state at 14,998 edges takes 9.5 ms to
`serialise` and 16 ms to `deserialise`; as a persistent state captured by reference it costs nothing. The copy is not
`structuredClone`, which throws on a tensor (a tensor holds its backend, and the backend holds functions).

A run makes about a hundred checkpoints (`checkpointEvery` defaults to a hundredth of the budget), so the saving is 0.1 to 1.5
ms a run for small states and up to a second for a run whose state takes 10 ms to encode. Fits no longer keep checkpoints
(`past: false`), so this is for sessions, which pages use.

## Design

### The tape

`recorder()` keeps its `events` getter and gains a `tape`. The tape holds:
- `log`: an array of events (or `undefined` where one was forgotten), appended to by `emit`, never spliced;
- `dead`, the count of tombstones, and `version`, a counter that moves on every append, forget and compaction;
- `indexed`: how many positions of `log` the index has read;
- an index per path: a metric name, a tensor name or a message kind maps to the positions of its live events, in order, with
  a head that moves when its oldest event is forgotten; a metric path also keeps its steps and values as two columns, so
  `metricSeries` is a copy of the columns;
- the checkpoints, as a list sorted by step.

A read first catches the index up: it walks `log` from `indexed` to the end, switches on the type of each event, appends to
the path it belongs to and moves `indexed`. This is the loop `metricSeries` runs today (8.4 ns an event, from the review),
run once for each event instead of once for each read.

`forget(event)` finds the event from the end as it does today, sets its slot to `undefined`, adds one to `dead` and, if the
event was indexed, moves the head of its path. When `dead` passes a quarter of the log, the log is rewritten without the
tombstones and the index is reset to read again from the start; windows are rare and a window slides by one event at a time,
so this happens once for every quarter of a log's worth of forgotten events. `recorder().events` returns the log itself while
nothing was forgotten (the common case, so the tests and doc examples that read `rec.events` still cost nothing) and a
compacted array otherwise.

There is one tape per session, as there is one recorder now. A fork has its own.

### The view

`recorder().run()`, and so `session.run()`, returns a `RunView`: `{ schema: 'omai.run/1' }` with an own enumerable accessor
`events` (defined on the instance, so `{ ...run }` and `JSON.stringify` read it as they read a data property) that builds the
array from the log on first use, and a hidden handle (`readerOf(run)` in a new `trace/tape.ts`) to `(tape, length, version)`.
Making a view takes constant time and holds no events.

The readers of `query.ts` test for the handle. With one, they answer from the index, bounded by the view's length (the
positions of a path are sorted, so the bound is a binary search, or a comparison with the last position when the view is at
the head). Without one (a run parsed from a file, a test literal, `mergeRuns`) they scan, as now. The results are the same;
that is the property to test, with the scan as the oracle, on random tapes with windows, several runs and children.

A view is the tape as it stood at the call, with one difference from today's copy: an event that a window forgets later is
gone from every view that reads through the index. A view that has already built its `events` array keeps its events.

`subSteps` numbers the events of a step by their place among all messages of that step and run, whatever the filters
(`query.ts:131-134`). From the index of messages, which is in step order, it finds the first message of the step by binary
search and numbers from there: $O(\log n + k)$.

### Reading what is new

`tape.since(cursor)` returns the live events from a cursor (a position in the log) and the new cursor, and `tape.forgotten`
counts the events forgotten so far, so a consumer that keeps copies can tell when it must rebuild. The worker's `deltaOf`
becomes: read `since` the cursor of the last delta; if `forgotten` has not moved, `truncate` is the number already sent and
`events` is what `since` returned, both $O(\text{new})$; if it has moved, take the prefix comparison as today.
`RemoteSession` holds a tape of its own and `applyDelta` appends to it, so its `run()` is a view too and its index catches up
over the delta.

### Checkpoints

The stepper's `mark` becomes `run.checkpoint(t, capture(algorithm, state))`, where `capture` returns the event's copy and the
function that encodes it. The event is built with its fields as today and `state` as a configurable accessor on the
instance: the first read calls `algorithm.serialise(copy)`, replaces the accessor with the value and returns it. So
`JSON.stringify`, `structuredClone` of an event (a worker post), `RunSchema.parse` and `diffRuns` read JSON as before, and
`exportRun` and a worker transfer do the encoding, once, when asked.

What is copied, in order of preference:
1. The algorithm declares `persistent: true` (new, optional): its states are never changed after `step` returns and it owns
   no mutable structure (the EP engine, once its messages are a store). The copy is the state itself.
2. The algorithm has `snapshot`: its copy.
3. Otherwise `copyState` (new, in `trace/serialise.ts`, next to `stateToJson`): plain objects and arrays are rebuilt, typed
   arrays sliced, tensors and keys shared. It refuses what `stateToJson` refuses (a map, a set, a function, a class
   instance); then the checkpoint is encoded at once, as now, and the algorithm is marked so that it does not try again.

`seek` and `resume` take the copy: `resume` starts the run from a copy of the captured copy (`snapshot` when the algorithm has
one, `copyState` otherwise, nothing for a persistent state), so a resumed run that changes its state in place cannot change
the checkpoint. `stateAt` returns such a copy each time, as it returns a freshly decoded state now. A checkpoint of a run read
from a file has only JSON; it is decoded by `deserialise`, as now.

The byte budget (`tracer.ts:207-211`) measures `JSON.stringify(event).length`. With a finite `maxBytes` a checkpoint is
encoded when it is made, as now.

## Consumers and the migration

| Where                                                                                                                                    | Change                                                                                                                                                                                                                                                                                                                                                                                            |
| ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `trace/tracer.ts`                                                                                                                        | `Recorder` gains `tape`; `recorder()` builds it; `forget` leaves a tombstone; `RunHandle.checkpoint` takes a capture as well as `Json`; the byte budget encodes.                                                                                                                                                                                                                                  |
| `trace/events.ts`                                                                                                                        | None to types; the doc of `CheckpointEvent` says `state` is encoded on first read.                                                                                                                                                                                                                                                                                                                |
| `trace/query.ts`                                                                                                                         | Each reader tests for the handle and answers from the index. Signatures unchanged.                                                                                                                                                                                                                                                                                                                |
| `trace/session.ts`                                                                                                                       | `run()` and `stepsOf` return without copying; `tape` and `version` are added to `Session`; `stateAt`, `fork` and the first-state checkpoint (`303-308`) use the capture.                                                                                                                                                                                                                          |
| `trace/checkpoint.ts`                                                                                                                    | `seek` reads the checkpoint index; `resume` takes the copy.                                                                                                                                                                                                                                                                                                                                       |
| `trace/algorithm.ts`                                                                                                                     | `mark` captures; `persistent` is added to `Algorithm`; the "State and mutation" text (`86-95`) says a checkpoint is a copy and when `serialise` runs.                                                                                                                                                                                                                                             |
| `trace/serialise.ts`                                                                                                                     | `copyState` is added. `stateToJson` and `stateFromJson` are unchanged.                                                                                                                                                                                                                                                                                                                            |
| `trace/replay.ts`                                                                                                                        | None: `exportRun` stringifies a view and reads its accessors.                                                                                                                                                                                                                                                                                                                                     |
| `render/src/producer/serve.ts`                                                                                                           | `deltaOf` reads `since`.                                                                                                                                                                                                                                                                                                                                                                          |
| `render/src/producer/remote.ts`                                                                                                          | `RemoteSession` keeps a tape; `run()` is a view.                                                                                                                                                                                                                                                                                                                                                  |
| `render/src/producer/tape.ts`                                                                                                            | `ReplaySession.run()` returns the file's run as it does; `tapeOf` stringifies a view.                                                                                                                                                                                                                                                                                                             |
| `render/src/producer/_fake.ts` and the producer tests                                                                                    | The test double returns a view.                                                                                                                                                                                                                                                                                                                                                                   |
| `render/src/react/session/*`                                                                                                             | No change to the roughly twenty call sites there that call `session.run()` or a reader. Three read the array itself and stay $O(\text{tape})$ on each version: `TapeView.tsx:97-102,141,153`, `SessionPlayer.tsx:109` (a count by type) and `SessionPanels.tsx:782-783` (a filter by step). They move to `tape` queries (`kinds`, `countByType`, `upTo(step)`) as a follow-up.                    |
| `render/src/trace/*` (`metrics.ts:91`, `tensors.ts:32-188`, `messages.ts:30,78`, `optimisation.ts:35`, `episodes.ts:60`, `tables.ts:47`) | None: they take a `Run` and call the readers.                                                                                                                                                                                                                                                                                                                                                     |
| engine users (`learn/bases/{iterative,agent,sweep,trainer}.ts`, `probprog/ep/run.ts:34,160`) and the calls in `examples/` and `apps/`    | None: each calls `run()` once, at the end.                                                                                                                                                                                                                                                                                                                                                        |
| the 509 `serialise` and 478 `deserialise` definitions                                                                                    | None. The 100 or so that encode by hand work on the copy; one that closes over data that changes after the checkpoint is made would encode the wrong thing (see below).                                                                                                                                                                                                                           |
| tests                                                                                                                                    | `trace/{tracer,session,serialise,algorithm}.test.ts` and the render producer and session tests change where they read `rec.events` after a `forget` or check the identity of a checkpoint. New: a property test of the index against the scan, tombstones and compaction, `since`, and that a lazily encoded checkpoint equals an eagerly encoded one for the algorithms of `testing/methods.ts`. |

## Where it would break

- A reader that holds a `Run` and expects an event that a window has since forgotten to stay in it. Today the copy keeps it. No
  caller does this now (each reads and drops the run), but the rule changes.
- A `serialise` that is not a function of the state alone: one that reads a variable of its closure that changes after the
  checkpoint is made would encode the later value. The ones read (`text/retrieval.ts:128` bounds its corpus by `s.next`;
  `geodesics.ts:307` and `crf-estimator.ts:532` call another algorithm's function) are fine. The test above, an eager run
  against a lazy one over every algorithm that has an example, finds the rest; an environment switch
  (`OMAI_EAGER_CHECKPOINTS=1`) returns to today's behaviour while a failure is looked into.
- An algorithm that changes its state in place and has no `snapshot`. Copy at capture makes it safe (the copy is made when the
  checkpoint is, not when it is read). Only `persistent: true`, which nothing has by default, captures by reference.
- A state outside the codec's domain with a hand-written `serialise` (a map, a class instance). The copy refuses it and the
  checkpoint is encoded at once: correct, and no faster.
- `{ ...run }` and `Object.keys(run)` see `events` because it is an own accessor; a prototype accessor would not be seen by the
  spread. The class must define it on the instance.
- Memory: a checkpoint holds its copy and, once it has been exported, its JSON. A run that was exported keeps both until it is
  dropped. A state of typed arrays is 8 bytes a value either way; V8 packs the numbers of a JSON array the same.

## Decisions

**D1. Build the index when a read asks, not when an event is written.**
Recommendation: on read, by catching up over the new events.
For: recording stays at today's cost (an index built on write adds 35 to 40 ns an event, 6 to 10% of a step with two
metrics); a session that nobody reads pays nothing; the work is the same as a write-time index's, moved to the first read
after the events arrive.
Against: the first read after a burst of events pays for them, so a read can take longer than the one before it; the index is
state that a read changes, which a test of "a read has no effect" must allow.

**D2. `run()` returns a view that is a `Run`, not a new type the call sites must be moved to.**
Recommendation: a view; give the tape its own methods for new code.
For: the 60 call sites and the examples do not change; `exportRun`, `RunSchema.parse`, `mergeRuns` and the spread keep working;
the render `trace/` views, which take a `Run`, get the speed without a change.
Against: the speed sits behind a hidden handle, so a `Run` that looks the same (one built by hand) is slow and nothing says so;
`events` being an accessor that builds an array is a cost a reader does not see.

**D3. Forgotten events leave tombstones; the log is compacted when a quarter of it is dead.**
Recommendation: tombstones, compaction at a quarter.
For: positions stay valid between compactions, so the index survives a window sliding; `forget` stays as cheap as it is.
Against: a log that holds forgotten events holds up to a third more slots than it has events; a consumer of `since` must watch
`forgotten`.

**D4. A checkpoint is a copy and a lazy encoder, and the type of `CheckpointEvent.state` does not change.**
Recommendation: as in the design.
For: nothing that reads `state` changes, so the wish of the decision ("changes what `serialise` returns") is met without
changing it; `exportRun` and the worker still see JSON; the 386 verbatim and 16 near-verbatim `serialise` functions need no
edit; an algorithm that cannot be copied falls back to today's behaviour.
Against: `serialise` now runs later than the step, so one that depends on more than the state breaks silently; the event has
an accessor, so code that freezes an event or compares events by structure meets it.
Alternative: make `state` a new type (`unknown`, or a `Checkpoint`) and have `serialise` return it. It is cleaner and is the
decision as worded, but it touches every reader of the event and of the schema and the 100 hand-written encoders.

**D4a. Capture by reference only for states that declare it.**
Recommendation: `persistent: true`, opt in, for the EP engine after its message store and for any algorithm that is
copy-on-write by construction.
For: the largest states (EP at 15,000 edges: 9.5 ms to encode) cost nothing; safe by default.
Against: one more member on `Algorithm` and a declaration that nothing checks. A test can: run twice, once capturing by
reference and once by copy, and compare the encodings.

**D5. The worker's wire format stays as it is (`truncate` and `events`).**
Recommendation: keep it in this change; give events a serial number and send `{ from, events, forgotten }` in a second step
if windowed logs matter in a worker.
For: no protocol change, so a page and a worker of different builds still work; `since` gives the common case in
$O(\text{new})$.
Against: a window that forgets an old event makes the delta resend everything after it, as it does now; that case stays
$O(\text{tape})$ on the wire.

**D6. The readers answer from the index only when given a view; a hand-built `Run` is scanned.**
Recommendation: as in the design.
For: one function for both, no flag, and the property test has an oracle (the scan).
Against: the two paths can drift; the property test is what holds them together.

### Needing the owner

1. Whether the gain (nothing under about 20,000 steps, 12% of a core at 200,000 steps, 20% of the worker's thread) is worth a
   change to the recorder, the session, the worker's delta and the checkpoint: it is a feature for long runs.
2. D4: lazy encoding of `serialise` on a copy (recommended), or a new type for `CheckpointEvent.state` (cleaner, larger).
3. Whether `persistent` may be declared by an algorithm with no check beyond the test, or must wait for a freeze of the state
   in development builds.
