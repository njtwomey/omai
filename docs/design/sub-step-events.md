# Sub-step events

How an `Algorithm` records what happened inside one of its steps, so that a player can show it: the clauses tried in
one round of an ILP learner, the literals grown and pruned in one rule of a covering learner, the substitutions made by
one rule of a unification, the candidates kept and dropped by one step of a beam search. This is change 4 of the review
of the ml-concepts engine gaps (`docs/aifn/gaps-review.md`, decision D4: algorithms emit typed events within a step
into the trace).

## What there is

- A step receives a `StepContext` whose `emit(path, payload)` fires an event: hooks run, schedules advance, and when the
  path is subscribed the event is recorded as a `message` event of the tape, with the step and the payload (JSON).
  `ctx.log(path, value)` with a non-numeric value records a message as well. A step may emit any number of them, and the
  tape keeps them in the order they were emitted.
- Contracts declare message paths with a description of their payload (`message({ payload: { rule: 'name' } })`), and
  sessions refuse an emit to a path the contract lacks.
- `messages(run, kind)` reads them back, by kind, across all steps.
- What is missing is a reader by step (the events of step t, in order, numbered within the step), a rule that these
  events are where an algorithm says what happened inside a step (some algorithms instead keep a "last event" field in
  their state, such as `MMState.last` of the Martelli-Montanari unification, which only shows the last state's), and a
  type for the payloads.

## Design

1. A sub-step event is a `message` event emitted with `ctx.emit(path, payload)` during the step. No new event type, no
   new field of the tape.
2. The order of the events within a step is the order of the tape. `subSteps(run, { step, kind, runId })` in
   `trace/query.ts` returns them as `{ step, index, kind, event }`, `index` counting from 0 within each step.
3. An algorithm exports the type of its events (a union of payload shapes) and builds each payload as that type; the
   reader takes the type as a parameter: `subSteps<UnificationEvent>(run, { step: 3 })`.
4. The events live on the tape, not in the state. A player that wants them records the run (a session or a recorder
   whose policy keeps messages); `iterate` without a recorder does not keep them. State fields that already carry the
   last event (`MMState.last`) stay for their callers.

The first consumer is the Martelli-Montanari unification (ST-7): every step emits the rule it applies, then the
equations a decomposition creates and the substitutions an elimination makes, and `occursCheck: false` turns the occurs
check into an elimination (Prolog's `=/2`, which binds `Y` to `g(Y)`).

## Decisions

**D1. Sub-step events are message events.**
Recommendation: emit them with `ctx.emit` as messages of the contract; add no event type.
For: the tape, the policies (`messages: true`), the budgets, the contract's message paths, the session's checks and the
replay already handle them; every algorithm that emits messages today already has sub-step events.
Against: a player cannot tell a sub-step event from any other message by its type alone; it knows them by path.

**D2. The order within a step is the order of the tape.**
Recommendation: number the events of a step when they are read, not when they are written.
For: nothing new is stored; recording and replay are unchanged.
Against: when a policy or a byte budget drops some events of a step, the indices count the events that were kept, so
they are positions on the tape, not in the algorithm.

**D3. Payload types belong to the algorithm, not the contract.**
Recommendation: each algorithm exports a union type of its events and the reader is generic in it.
For: no change to contracts or to the types of `ctx.emit`; a page that draws the events imports one type.
Against: the compiler does not tie a path to its payload type, so a reader can ask for the wrong type; a payload type in
`message<P>()` that `ctx.emit` checks would close that gap, at the cost of a change to the contract types (left for
when a second consumer needs it).

**D4. Events on the tape, not in the state.**
Recommendation: new algorithms do not keep the events of their last step in their state; existing fields stay.
For: the state stays what the next step needs; events of every step are kept, not only the last one; serialised
checkpoints do not grow.
Against: a player that iterates without recording sees no events; it has to record (the session layer does).
