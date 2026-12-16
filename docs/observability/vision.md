# Observability audit: vision

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/vision`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). The typed channels of the patch extractor are in [channels.md](channels.md). Gaps are `VS-F01` to `VS-F07`, open questions are `VS-D1` to `VS-D5`.
Searched first and reused: the case builders, `failureFixture`, `channels`, `withContract`, the greedy, geometry, tracking, Canny, Hough, seam and mean-shift contracts, `traceTarget`, `toleranceStop`, `divergedIfNotFinite` and `infNorm`.

## 1. Numbers

| what                 | count                                       |
| -------------------- | ------------------------------------------- |
| indexed              | 25 algorithms and 1 estimator               |
| cases                | 44: 25 algorithms and 19 one-call functions |
| indexed, not covered | 1: `patchExtractor`                         |
| exemptions left      | none                                        |

`patchExtractor` is a transform with no session of its own. It is held to its typed channels by `lib/vision/channels.test.ts`.

## 2. Judgements

- GrabCut lowers the energy of its cut: it is the objective, and the pixels that change side are the change.
- The refinement behind calibration and bundle adjustment lowers half the squared residuals: it is the objective, and the largest entry of its gradient measures stationarity.
- A window tracker raises the mass under its window: it is the objective, and the squared shift is the change.
- The active contour is moved by a semi-implicit step and its energy is not computed, so it is excused the objective rule.
- An infinite measure before the first step is not a value. Nothing is recorded for it.
- A flood fill has no failure fixture: a pixel that is not a number is a boundary of the region, which is a result.

## 3. Gaps, ranked, all fixed

- **VS-F01.** Fourteen algorithms ended `converged` or `completed` on an image or points that were not finite. They end `diverged`.
- **VS-F02.** Thirteen one-call functions and `calibrateCamera` left no tape. They take `tracer`, `policy` and `parent`.
- **VS-F03.** Fourteen algorithms logged paths that their schema did not declare.
- **VS-F04.** `-1` stood for a change, a move, an energy and an error that did not exist yet. The record is left out.
- **VS-F05.** Runs ended without saying why.
- **VS-F06.** Objective, stationarity and change had no quantity. GrabCut gained the metric `changed` and the refinement gained `gradNorm`.
- **VS-F07.** The diffusion and the inpainting had no way to end `diverged` once a pixel was not a number.

## 4. Behaviour changes

Results on finite inputs are unchanged: compared case by case before and after.
- Runs whose input or estimate is not finite end `diverged`.
- The first record of `change`, `moved`, `energy`, `error` and `alpha`, which held no value, is gone. A series starts one step later.
- `calibrationAlgorithm` and `bundleAdjustmentAlgorithm` record `gradNorm`, `grabCut` records `changed`.
- Runs gain end reasons; one that stops at a tolerance gains `stopValue` and `stopTolerance`.

## 5. Limits

- The unit tests of the source files were not run in this round, only the conformance tests of the area. The assertions on the changed metrics were read and still hold.
- Functions built on a direct solve (pose, homography, stereo matching) have no session and were not traced.
- The Levenberg-Marquardt runs inside `solvePnP` and `findHomography` are not traced.

## 6. Open, for the owner

- **VS-D1.** Should the active contour compute its energy so that it has an objective?
- **VS-D2.** `solvePnP` and `findHomography` refine by Levenberg-Marquardt. Should they take `tracer` as `calibrateCamera` now does?
- **VS-D3.** The non-finite check of an image is made once, when the algorithm is built, and reported when the run ends. Should such input be refused at construction instead, as the covariance estimators do?
- **VS-D4.** Hysteresis, seam carving and the flood fill report `converged` when their work is done. `completed` may be the truer word.
- **VS-D5.** Should `patchExtractor` get a session, so that it can be a conformance case?
