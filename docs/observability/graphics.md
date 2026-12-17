# Observability audit: graphics

Written 2026-12-16 on branch `agent-o22-gaps`: audit and fix in one pass over `packages/engine/src/lib/graphics`. The definitions are in [README.md](README.md). Gaps are `GR-F01` to `GR-F04`.
Searched first and reused: the case builders, `failureFixture`, `divergedIfNotFinite`, `runFor` with a run handle (the sliced driver a session uses) and `startRun`.

## 1. Numbers

| what                              | count                                                                  |
| --------------------------------- | ---------------------------------------------------------------------- |
| entries tagged `@index algorithm` | 3 (path tracer, ray caster, Whitted ray tracer)                        |
| cases                             | 7: the 3 algorithms, their 3 one-call forms and the progressive render |
| indexed, not covered              | 0                                                                      |
| exemptions left                   | none                                                                   |
| failure fixtures                  | 3                                                                      |

## 2. Judgements

- A render is a simulation: it has no objective. Its standard error describes noise and is not a stationarity measure.
- The rasteriser, the BVH, shading, textures and tone mapping return at once; none of them is a run.

## 3. Gaps, ranked, all fixed

- **GR-F01.** A scene with a background that is not a number rendered to the end and said `converged`, in the path tracer and in the Whitted tracer. Both say `diverged` and why. The check is made at the end, so a render is never cut short.
- **GR-F02.** A ray caster given a heading that is not a number missed with every column and said `converged`. It says `diverged`.
- **GR-F03.** `progressiveRender` took no tracer, so it left no tape. It takes `tracer`, `policy` and `parent`, and the slices make one run.
- **GR-F04.** The Whitted tracer logged counts and not the image it was building. It logs the `image` tensor, as the path tracer does.

All three renderers also say why they ended (samples taken, columns cast, no ray left).

## 4. Behaviour changes

- Images, columns and records are unchanged (compared case by case before and after).
- A render that is not finite ends `diverged` where it said `converged`.
- A recorded Whitted run is larger by one image per observed step, when the policy records state tensors.

## 5. Open, for the owner

- **GR-D1.** The path tracer and the ray caster end `converged` after a fixed count of samples or columns. Under the rule of question 11 in [decisions.md](decisions.md) they would end `completed`. Not applied.
- **GR-D2.** The ray caster logs `-1` as the distance of a column that hit nothing. Dropping the placeholder changes a declared channel (the same question as 23). Not applied.

## 6. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/graphics/observables.test.ts --maxWorkers=1
```
