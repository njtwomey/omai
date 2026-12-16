# Compiled gradients

Status, 2026-12-16: approved and built for one case, the radon regression through NUTS. It is off by default. The other
models, HMC and further loops come next. What was built differs from this note in the ways listed under "As built".

A sampler asks for the value and gradient of the same function thousands of times. Today every call runs the model
program again, builds the backward pass again, and dispatches every array operation again. This note proposes recording
one call and replaying the recorded operations.

## Recommendation

1. Add `compileValueAndGrad` to `lib/autodiff`: the first call records the array operations of an ordinary call, later
   calls replay them.
2. Make it opt-in, and switch it on first for NUTS and HMC only, where nothing but the parameters changes between calls.
3. Refuse to use a recording when in doubt, and compute that call the ordinary way. A wrong fast answer is worse than a
   slow one.
4. Build it in two stages: replay through the existing kernels first, then loops with the shapes fixed.

## The problem

One gradient of the radon regression (57 observations, 12 parameters), measured on one Mac:

| What runs                                                                     | Array operations |    Time |
| ----------------------------------------------------------------------------- | ---------------: | ------: |
| A hand-written loop                                                           |             none | 0.45 µs |
| The same density in library array operations, slightly simplified, value only |               30 |    9 µs |
| The same, with its gradient                                                   |               81 |   37 µs |
| The model, value only                                                         |               88 |   49 µs |
| The model, value and gradient (what NUTS calls)                               |              215 |  121 µs |

The time of one gradient is roughly

$$t \approx N_{\text{ops}} \, (c_0 + c_1 n)$$

where $n$ is the size of the arrays and $c_0$, the cost of an operation before any arithmetic, is about 0.2 to 0.5 µs.
For small data $c_0$ dominates: the simplified density's gradient takes 20 µs with 1 observation and 24 µs with 57. A
profile of the model's gradient gives dispatch, type and shape checks 30%, allocation and garbage collection 19%, the
model layer 12%, and the arithmetic itself 11%.

At large $n$ a second cost remains, which this note does not remove: every operation is a full pass with a new array, so
at 100,000 observations the library is still about 10 times slower than one loop.

## How it works

```mermaid
flowchart TD
    A[value and gradient at x] --> B{a recording?}
    B -- no --> C[run the ordinary way, noting each operation]
    C --> D{safe to reuse?}
    D -- yes --> E[keep the recording]
    D -- no --> F[always use the ordinary way]
    B -- yes --> G[put x in, run the recorded operations]
    G --> H{a check failed, or not finite?}
    H -- no --> I[return]
    H -- yes --> J[compute this x the ordinary way]
```

A recording is a list of `(primitive, parameters, input slots, output slots)`, forward and backward together. It can
hold both because this library's derivative rules are written in the same primitives as the forward pass, and no
primitive modifies its inputs. The model code, the handlers, the dispatcher, the shape checks and the backward graph are
all absent from a replay.

Switching it on (a sketch; the names are proposals):

```ts
// today, unchanged
const um = potentialEnergy(model, data)

// compiled
const fast = potentialEnergy(model, data, { compile: true })

// or through a method
session(nutsMethod(model), { config: { compile: true } })
```

## What a recording gets wrong, and the defence

A recording treats everything except its declared inputs as fixed.

| Risk                                                                                                                                                                  | Defence                                                                                                                                                |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Model code decides something from a parameter's value                                                                                                                 | Already impossible: `item()` and `toFlat()` refuse a traced value                                                                                      |
| Library code does so, through `primalOf`                                                                                                                              | While recording, such a read refuses the recording, except the two parameter checks in `dists/_validate.ts`, which become operations that raise a flag |
| An invalid parameter, which today gives a log density of minus infinity                                                                                               | A raised flag or a result that is not finite sends that call the ordinary way, which behaves as today                                                  |
| Something other than the parameters changes between calls: random draws, data batches, a tempering temperature, discrete values in a hybrid sampler                   | Only methods where nothing else changes may compile: NUTS and HMC first                                                                                |
| A closed-over value changes anyway                                                                                                                                    | Compare with the ordinary gradient at a second point when recording, and again every 1,000 calls; on a difference, drop the recording                  |
| Code that computes without going through `bind`, so it is not recorded (the scalar shortcut in `tensor/ops/arithmetic.ts`, a few helpers in `tensor/ops/indexing.ts`) | Audit them; switch shortcuts off while recording; the second-point comparison catches a miss                                                           |
| A replay holds every intermediate array, which is large for large data                                                                                                | Release each one after its last use, so memory stays near today's                                                                                      |

## What changes

| Where                                                                           | Change                                                                                                                            |
| ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `lib/autodiff/compile.ts`                                                       | New: record, replay, the fallbacks                                                                                                |
| `tensor/primitive.ts` (`bind`), shortcuts in `tensor/ops`                       | A hook to record through                                                                                                          |
| `tensor/traced.ts` (`primalOf`)                                                 | A hook that notices a value read while recording                                                                                  |
| `dists/_validate.ts`                                                            | The two checks become operations                                                                                                  |
| `sampling/target.ts` (`target`), `probprog/density.ts` (`potentialEnergy`)      | The option, passed through                                                                                                        |
| `probprog/inference/nuts-method.ts`, `mcmc-methods.ts` (HMC), `_mcmc-driver.ts` | The method setting. The tempering and hybrid samplers share the driver and change things between calls, so it must not reach them |
| Stage 2 only: a file of fixed-shape loops                                       | Added a few operations at a time; the rest use today's kernels                                                                    |

Models, distributions' formulas and the sampling algorithms are not touched. The optimisers, the neural networks and the
other callers of `grad` keep today's path. With the option off, behaviour is the same.

## Stages

**1. Record and replay through today's kernels.** Measured gain on radon: 121 to 49 µs (2.4 times). It passes when the
value and gradient are identical to `valueAndGrad` for every benchmark model at several points, and when a function that
reads a value, an invalid parameter and a changed closed-over value each fall back.

**2. Loops with fixed shapes** for the common operations (add, subtract, multiply, divide, select, exponential,
logarithm, sum, take, slice, reshape, broadcast). Measured gain on radon: 121 to 11 µs (11 times). Each loop passes when
it equals its library kernel on random shapes, broadcasting included.

**3. On by default for NUTS and HMC**, decided separately after benchmarks of every model.

A separate small change does not depend on this one: make each distribution's NaN and infinity guards a single
operation. They are 36 of the 215 operations and about a fifth of the time today. They must not be skipped by looking at
values, because a recording cannot repeat that choice.

Not in scope: variational inference and minibatch training (their draws and batches would have to become inputs), value
only calls such as the ensemble sampler's, `vmap`, and generating fused code.

## Evidence, and its limits

A throwaway prototype outside the repository recorded one gradient and replayed it.
- **Correctness:** all 26 benchmark models with continuous parameters gave the same value and gradient as today at three
  points other than the recorded one (relative tolerance 1e-8). The 27th, `gaussian-hmm`, has none. Recordings ranged
  from 49 to 1,855 operations.
- **Value reads:** across those gradients, only `dists/_validate.ts` read a traced value, in two places.
- **Speed:** measured on radon only, with 57 observations. The fixed loops in the prototype still called the library for
  four operations.
- **Not tried:** the fallbacks, the releasing of intermediate arrays, large data, and any sampler run end to end.

## As built

Measured on the radon regression with 57 observations, on one Mac.

| What                    |           Switch off |          Switch on |
| :---------------------- | -------------------: | -----------------: |
| One value and gradient  |         about 115 µs |        about 12 µs |
| NUTS, 2 chains of 1,000 | 3.5 s (centred form) | 0.44 s, same draws |

Values, gradients and draws are identical to the bit with the switch on, off, and on the code from before.

Where it departs from the sections above:
- `bind` has no hook. The recorder is a second trace under the reverse-mode one, so nothing runs when the switch is off.
- A value read is refused by the recorded value itself.
- A primitive offers its fixed-shape loop through an optional field, `Primitive.fixed`. The loops are in
  `tensor/ops/_fixed.ts` and are used for arrays of up to 1,024 elements.
- The two checks in `dists/_validate.ts` are not recorded yet. A model that needs them is computed the ordinary way.
- HMC does not take the setting yet.

One limit is real and worth knowing. A recording treats a closed-over value as fixed. If one changes, up to 1,000 calls
use the old value before the periodic comparison notices and drops the recording. NUTS builds a fresh recording for each
run, and nothing but the parameters changes within a run.

## Decisions

**D1. Opt-in or on by default?** Recommendation: opt-in until stage 3.
For: nothing changes for anyone who does not ask, and saved sample fixtures stay valid. Against: most users will not know
the option exists, and the slow tests stay slow until they ask for it.

**D2. How careful?** Recommendation: all three defences: refuse on a value read, compare at a second point, and compare
again every 1,000 calls.
For: each catches what the others miss, and together they cost about 1% of a long run. Against: more code, and a first
call that costs a little over two ordinary ones.

**D3. Loops written by hand, or generated as source and evaluated?** Recommendation: by hand.
For: no `new Function`, which a browser's security policy can forbid, and each loop can be tested on its own. Against:
generated code could fuse operations and close much of the remaining 25 times to the hand loop.

**D4. Large arrays.** Recommendation: use the fixed loops only below a few thousand elements, and today's kernels above.
For: the fixed loops index through a table, which may be slower than a contiguous kernel on large arrays, and the fixed
cost no longer matters there. Against: one more threshold to choose by measurement.

**D5. When?** Recommendation: stage 1 as soon as the running typed-observables round (cluster and decomposition) is
merged, then stage 2, then back to observables.
For: NUTS, HMC and the tests that run them gain, and the change is contained. Against: the typed observables pause, with
most estimators still untyped.
