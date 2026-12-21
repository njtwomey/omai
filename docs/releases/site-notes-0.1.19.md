# Notes for the ml-concepts site: 0.1.18 and 0.1.19

What changed in omai 0.1.18 and 0.1.19 that the ml-concepts site would care about, for the main session to pass on. The
full lists are in `CHANGELOG.md`. This file does not change the ml-concepts repository.

## The image-preprocessing request (2026-12-13)

Most of the request was met in 0.1.18. The rest is new on this branch, after 0.1.19.

| Asked for                                                                                 | Where it is                                                                                                                                                                                                                                                                                                                                         |
| ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Resize kernels (nearest, linear, area, cubic, lanczos3), with antialiasing when shrinking | `image.resample(x, [h, w], { method })` in `omai-engine/signal`: `nearest`, `box`, `bilinear`, `hamming`, `bicubic`, `lanczos` (Pillow's kernels, widened when shrinking, as Pillow antialiases) and `area` (OpenCV's `INTER_AREA`); `image.resampleFilters` and `image.resampleWeights` give the kernels and the weight matrix of an axis. 0.1.18. |
| Gaussian antialiasing                                                                     | `image.resize` (scikit-image's `resize`, orders 0 and 1, Gaussian smoothing before shrinking). Older than 0.1.18.                                                                                                                                                                                                                                   |
| `centerCrop`                                                                              | `cropToShape(x, [h, w], { centering, fill })` in `omai-engine/vision` (torchvision's `center_crop`, padding when the picture is smaller). 0.1.18.                                                                                                                                                                                                   |
| `letterbox` returning the image, scale and offset                                         | `letterbox(x, [h, w], { method, fill, centering })` returns `{ image, matrix, content }`: the 3 by 3 matrix carries the scale and the offset, `content` is where the picture lies. `coverCrop` is Pillow's `ImageOps.fit`. `withImageShape` does it over a dataset and moves its boxes and masks. 0.1.18.                                           |
| `resizeShorterSide`                                                                       | `resizeShorterSide(x, side, { method, maxSize })` (torchvision's `Resize` with one number and its `max_size`). New on this branch.                                                                                                                                                                                                                  |
| `tileGrid` with overlap, `edge: 'pad' \| 'shift'`                                         | `cutTiles(x, { size, overlap, fill, edge })` returns the tiles, their corners and the size; `edge: 'shift'` (the default) moves the last tile back to the edge, `edge: 'pad'` keeps the stride and pads. `cutTiles` is from 0.1.18; `edge` is new on this branch.                                                                                   |
| The coverage count per pixel                                                              | `tileCoverage(cut)`. New on this branch.                                                                                                                                                                                                                                                                                                            |
| `stitchTiles`                                                                             | `stitchTiles(tiles, offsets, size, { blend })` with a `linear`, `hann` or `mean` window (`tileWindow`), and `stitchAlgorithm`, which adds one tile per step and records each one, for a page that plays the stitching. 0.1.18.                                                                                                                      |
| `zonePlate`                                                                               | `zonePlate` in `omai-engine/datasets`, a generator (`generate(zonePlate, { knobs: { size } })`) of the test picture that shows aliasing, with its local frequency as truth. 0.1.18.                                                                                                                                                                 |

## 0.1.18

- Maths in labels. `$…$` in chart labels expands the shared TeX macros (`\xvec`, `\reals`, `\expect`, ...) and those of
  an enclosing `MathProvider`, as `Tex` does. Before, they showed as raw TeX. `|` draws as a bar in fonts such as Geist,
  and `\abs{x}` is spaced correctly. A `Select` whose labels have Greek or capital subscripts opens the library's own
  list. The text of a `SceneView` is typeset.
- Layout. A chart no longer reserves rows for a legend that is drawn on fewer rows.
- What a run says about itself. A run that meets a number that is not finite ends `diverged` (or `failed`), where it
  used to end `completed` or `converged`, and the end says why. Pages that show a run's status or reason may show new
  words. Placeholder first values are no longer recorded, so some series start one step later.
- Observables are opt-in. Estimators are typed observable estimators, and a fit with nothing switched on logs none of
  their channels. A page that read a path from the tape of a plain fit now asks for it with `withObservables` or `logs`.
  A query can report what lies behind an answer (`query/...` channels), which pages can show beside a prediction.
- Names that moved (breaking imports and options):
  - `maxIter` is `maxIterations` everywhere.
  - Trained networks are in `omai-engine/networks`.
  - The trainer base is in `omai-engine/nn` and the agent base is in `omai-engine/agents`.
  - Anomaly detectors answer `anomalyScores` (it was `scoreSamples`).
  - Logging callbacks write `gradNorm/` and `paramNorm/`.
  - A value has one name on the tape, its contract path.
- A `timing` channel, given a clock, times every step of a fit or query.
- Compiled gradients (`compile` on NUTS and HMC, off by default): 2 to 12 times faster NUTS runs on the benchmark models,
  with the same draws.

## 0.1.19

- Composites keep their members' observables. Cross-validation, the searches, pipelines, ensembles, calibration and
  conformal prediction pass on `withObservables`. `fit(i)` and `series(path)` give a fold's run or one padded tensor
  over the folds, so a page can play cross-validation fold by fold. `validateOnHeldOut` lets a trainer watch each fold's
  held-out rows.
- A typed probe table. `estimator.probes` lists the probes beside the channels, with typed arguments and ranges. A page
  can build its controls from it.
- `predict` returns a `Tensor`, and `score` is on every classifier and regressor.
- A run that stalls ends `completed` with the reason `stalled`, where it ended `converged` or `stopped`.
- Fixed: sequential NPE keeps its spread at small budgets, and `crossValidate` names its channel after the scorer.
- The omai site has a Guide, examples by domain with live controls, and the gallery as a render reference. These are
  places to link to or copy patterns from.
