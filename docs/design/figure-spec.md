# The figure spec, the clock and the link store (render stage P)

The prototype of the render programme (`docs/code-review/render-programme-2026-12.md`, stage P): R1 (a figure spec of
render's own, with backends), R2 (one clock), R5 (one link store) and R7 (reference pictures), built narrow on the three
acceptance figures of the review (`docs/code-review/findings/render-2026-12.md`): 01, a loss with a band followed by a
playhead; 03, a live decision boundary over points; 07, small multiples on shared axes with one playhead. The code is
`packages/render/src/spec/` and `packages/render/src/react/spec/` (`docs/structure.md` section 6). The builders in
`charts/` and every page are unchanged.

## Status

Built in stage P: the spec for cartesian panels with line, band, point, field and rule marks and grids of them on shared
scales; the resolve step; the ECharts and scene backends; the clock with `sessionClock` and `holdStill`; headless export
to an animated SVG and a GIF; `LinkState.step` and the pointer's scale, `panelAt` and `withLinks`, `useClockPlayback`
and `SpecChart`; reference SVGs of 01, 03 and 07 from both backends (`packages/render/fixtures/spec/`); the gallery
recipe `animation/08-figure-spec`.

Built in stage 1: every cartesian mark and scale below, in both backends; colour bars, legend placement, data aspect,
a secondary y axis and text cells; `histogramMark` and `cellMark` (`spec/derived.ts`); the bridge from a chart builder's
`PlotOptions` to a one-panel spec (`spec/plot.ts`: `plotSpec`, `plotChart`, `axisScale`); twenty builders of `charts/`
drawing through the spec (below); reference SVGs of one figure per mark family from both backends (`family-*.svg`); the
recipe `charts/17-figure-spec-marks`. Not built in stage 1: brush and zoom on the store, scenes as panels, fork,
export of a page, tooltip content per mark (all built in stage 2, below).

Built in stage 2: one clock for every player and export, scenes under the spec, one link store, the stage-1 leftovers
that the spec can now say, and the references of a played, a composed and a synchronised figure (section "Stage 2").

Built in stage 3: the generic figure panel of session layouts and the frozen record kinds, the tape panels as figure
clocks, every panel exported headless, the colour mode fixed when a figure is built, a live colour-bar range selection,
and the stage-2 leftovers (section "Stage 3").

Built in stage 4: dark by default with the light palette at 3:1, every session panel in the headless page, the
matrix-marks and strip views on the spec, the views' scale helpers and point outlines in the base, reference SVGs of the
mark families in dark mode and of the views that moved, and one test that renders every gallery recipe headless
(section "Stage 4").

## The spec

A `FigureSpec` is plain data: the `Figure` (size, padding, mode, font size), a title, a grid (`rows`, `cols`, gaps),
named scales, panels, cells of text, a legend (shown or not, and where) and what the live backend answers (tooltip,
zoom). A panel has a place on the grid (row, column, spans), a title, the names of its x, y and secondary y scales
(default `x`, `y` and `y2`), a data aspect and a list of marks. A mark is one layer with its encodings:

| mark        | encodings                                                                                                             |
| ----------- | --------------------------------------------------------------------------------------------------------------------- |
| `line`      | x (numbers or category names), y, width, dash, steps, markers                                                         |
| `area`      | x, y, a base, a stack, its edge line, steps                                                                           |
| `band`      | x, lower, upper                                                                                                       |
| `points`    | x, y; classes (categorical colour), values (sequential or diverging colour), sizes (size scale), shapes (shape scale) |
| `bars`      | positions (a band or a number scale), values, a base, a stack, horizontal, value labels, error bars                   |
| `rect`      | x0, x1, y0, y1, values, a gap, labels written in contrasting ink                                                      |
| `errorbars` | positions, lower, upper, horizontal, caps                                                                             |
| `text`      | x, y, strings, anchor, baseline, offset in pixels                                                                     |
| `field`     | a grid of values on a colour scale, or class probabilities with their boundaries                                      |
| `contours`  | a grid of values, levels (a count or values), coloured on a scale or fixed                                            |
| `vectors`   | x, y, u, v, arrow scale and head                                                                                      |
| `rule`      | a line at an x or a y across the panel                                                                                |
| `span`      | an x range, a y range or both, filled across the panel                                                                |

`histogramMark` (bins from the engine's `stats.histogram`) and `cellMark` (a matrix as labelled cells on two band scales)
make rectangle marks. A mark may carry a `key` (its legend entry and colour), a fixed colour, and `secondary` (the
right-hand axis).

Scales: `linear`, `log`, `time` (calendar ticks from seconds to years) and `band` (categories at 0, 1, 2, ...) place
marks; `categorical`, `sequential` and `diverging` (symmetric about its centre) colour them; `size` (by area) and `shape`
mark points. Every position scale takes a label, a direction, grid lines, a tick format (number, percent, power or a
function) and ticks (a step, given values, a rotation).

Boundaries: values that are not finite break lines, areas and bands and drop points, bars, cells and text; an empty mark
draws nothing and leaves the domain to the others; a log scale fits and draws the positive values only; every mark is
clipped to its panel (text and error-bar caps whose anchor is outside are left out).

```ts
import { figure } from 'omai-render/figure'
import { bandMark, figureSpec, lineMark, ruleMark, specToChartSvg } from 'omai-render/spec'

const spec = figureSpec({
  figure: figure({ width: 640, aspect: 1.6 }),
  scales: { x: { kind: 'linear', label: 'step' }, y: { kind: 'linear', label: 'loss', zero: true } },
  panels: [
    {
      id: 'loss',
      marks: [
        bandMark({ x: steps, lower, upper, key: 'mean loss ± 1 sd' }),
        lineMark({ x: steps, y: mean, key: 'mean loss ± 1 sd' }),
        ruleMark({ x: t, dash: 'solid', colour: 'fg' }),
      ],
    },
  ],
})
const svg = specToChartSvg(spec)
```

Scales belong to the figure, not to a panel: panels that name one scale share it (one domain, one set of ticks, inner
labels hidden), which is how 07's six panels line up. The figure owns colour (R4): one categorical cycle across the
whole figure, categorical scales first, the same key the same colour everywhere and one legend entry for it (a band and
a line under one key show as a line). The legend is the figure's: above the panels (default), right of them, below them,
or inside a panel's corner. A sequential or diverging scale has one colour bar: beside its panel, or right of the grid
when several panels use it.

## The resolve step and the backend boundary

`resolveFigure(spec)` does everything that is not drawing and is the same for every backend: colours, scale domains
(`scaleDomains`), ticks, panel rectangles, colour bars, painted fields and the legend. Its output (`ResolvedFigure`)
has every number a backend needs, in pixels or in data units. Two backends draw it:
- `specToECharts` builds an ECharts option from the existing layer builders (`lines`, `band`, `points`,
  `imageSeries`, `referenceLines`) through `panelParts`, with each grid pinned to its resolved rectangle
  (`outerBoundsMode: 'none'`) and the ticks given as values (`customValues`), so ECharts draws exactly the resolved
  figure. It is the backend for live pages (tooltips, hover, zoom).
- `specToScene` draws it as an engine `Scene` (clipped paths, circles, an image, text), for `sceneToSvg` and the
  rasteriser: the backend for headless export and for pictures in tests.

The two agree on layout to a pixel: the same rectangles, ticks and labels, the same colours. What differs is a few pixels
of text placement (ECharts pads titles by 5 px and places the x axis name 5 px lower).

Rules made while resolving, which fix three defects of the review:
- Domains: the union of what the marks reach; padded by 4% unless a tight mark (a field) covers every other mark, so a
  field with points on it has no ring of padding (D9); rules do not count (D10); a log scale takes the positive values.
- Ticks are multiples of the step ECharts would choose for the panel's length (`charts/_ticks.ts`, shared with
  `cartesian`), computed at the shortest panel on a shared scale.
- Colours come from one cycle across the figure, so a page's colours no longer depend on the order of layers (D5).

## The clock

```ts
interface FigureClock {
  readonly start: number
  end(): number
  at(t: number): FigureSpec
  open?(): boolean
  advance?(steps?: number): void
}
```

"The figure at step t" is `at(t)`, a pure function of the run and t: calling it twice gives the same spec, and the spec
at t does not depend on how far a live run has gone since (`clock.test.ts`). Every way of showing a run goes through it:
- `sessionClock(session, build)` reads an engine session: `build` gets the step, the run's tape and `state()` (the
  session's `stateAt`). `end` is the session's step, `open` says whether it can go on, `advance` runs it on.
- `holdStill(clock)` fixes every fitted scale to its domain over the whole run (`scaleDomains` over the specs of
  every step, joined before padding), so axes and colour bars do not move while the run plays.
- A player: `useClockPlayback(link, clock)` gives `Player` a controller whose frame is the store's step; scrub, seek
  and step all write that step, and play ticks it from the animation frames, advancing a live clock at its end.
- A headless export: `clockAnimatedSvg(clock, steps)` and `clockGif(clock, steps)` walk the clock through the scene
  backend, without a browser or a DOM.

## The link store

`LinkStore` (`figure/linking.ts`) already shared hover, selection, brush and zoom. It gains `step`, the playhead of
every figure on the store, and the name of the scale the pointer's x is on. `SpecChart` draws a clock at the store's
step, writes the pointer there as data (`panelAt` inverts the resolved projection, so no ECharts converter is asked),
marks it on every panel of every figure on the same scale (`withLinks`) and seeks on click. Any number of figures and
one `Player` on one store play, scrub and hover together (the gallery recipe).

## What the prototype showed

Costs per frame in Node (Apple silicon, niced; `proto/p1-acceptance.mts` in the stage's scratchpad):

| Figure | Resolve | ECharts option | ECharts SVG (SSR) | Scene SVG | SVG size (ECharts / scene) |
| ------ | ------- | -------------- | ----------------- | --------- | -------------------------- |
| 01     | 1.5 ms  | 1.4 ms         | 34 ms             | 2.3 ms    | 12 KB / 13 KB              |
| 03     | 15 ms   | 0.6 ms         | 30 ms             | 14 ms     | 43 KB / 30 KB              |
| 07     | 0.4 ms  | 0.4 ms         | 12 ms             | 1.2 ms    | 22 KB / 22 KB              |
- Building a spec costs nothing (0.1 to 0.4 ms). The field of 03 is most of its cost (painting a 200 pixel image); the
  resolve step caches painted fields by mark, so redrawing 03 for a hover costs 0.3 ms, and a new step about 16 ms.
- ECharts' server-side rendering costs 10 to 30 times the scene backend: export should go through the scene.
- Animation of 01, 34 frames: animated SVG in 17 ms (447 KB, with text); GIF in 0.9 s (300 KB). Animation of 03, 31
  frames: GIF in 5.6 s (180 ms a frame, 0.9 MB). The engine rasteriser's bilinear image sampling took 675 ms a frame;
  frames are now sampled nearest (fields are painted finer than the frame and the frame is supersampled).
- Every output is deterministic: the same spec gives the same SVG, byte for byte, from both backends.

What was awkward:
- ECharts 6 moves a grid inwards to fit its labels (`outerBoundsMode`, on by default): the existing charts' plotting
  areas sit about 5 px from where `cartesian` placed them. Pinning the grid makes the spec's rectangles exact; the old
  builders keep the shift.
- ECharts' ticks had to be reproduced (its nice step) and passed back as values for both backends to agree.
- ECharts' legend icons stretch to the item box: a line's icon is a path with empty corner sub-paths, and a points
  icon needs no border, or it shows as a dot.
- The GIF has no text: the engine rasteriser leaves text out. The animated SVG has it. WebM needs WebCodecs, so it is
  made only in a browser.
- `holdStill` first joined padded domains, so a step with one point (a domain of zero width, widened to ±1) widened the
  whole run; domains are now joined before padding (`scaleDomains` over several specs).
- Marks hold plain number arrays (`toFlat` of the tensors): a spec of 03 at one step is about 30 KB of numbers. Fine
  for these sizes; a run of thousands of steps would want marks that point into the tape instead of copying.

## Stage 1: what moved onto the spec

The chart builders keep their inputs and return an ECharts option, now made by `plotChart` (or a figure spec of their
own) so the figure owns their colour, padding and legend: `lineChart`, `scatterChart`, `barChart`, `paretoChart`,
`waterfallChart`, `densityChart`, `rocChart`, `precisionRecallChart`, `prGainChart`, `calibrationChart`,
`learningCurveChart`, `residualChart`, `metricBarChart`, `confusionMatrixChart`, `correlationChart`, `historyChart`,
`importanceChart`, `sliceChart`, `contourChart` and `intermediateChart`.
- The ECharts backend draws curves, bands and rules with series of its own and imports from `charts/` only the axes
  (`plot.ts`), symbols and the image series of `matrices.ts`. So a builder in a file the spec does not import can draw
  through the spec without an import cycle; `confusionMatrixChart` and `correlationChart` moved out of `matrices.ts`
  (to `evaluation.ts` and `multivariate.ts`) for that reason. Their public path (`omai-render/charts`) is unchanged.
- Options the spec does not express yet keep the layer path: tick label fonts and skipped category labels, bar label
  size and colour offsets, point markers of their own (`plane`, `pin`, `path://`), turned markers, label fonts and
  labels on bubbles (`charts/_spec.ts`: `plainPlot`).
- Not moved: `intervalChart` (its tooltip writes the interval; the spec has no tooltip content yet), `heatmapChart`
  (selection dimming and smoothing modes), the candlestick and the non-cartesian charts.
- The old builders' grids are pinned (`outerBoundsMode: 'none'`): an overlay placed from the named rectangle and the
  drawn grid agree.
- Cost: resolving a family figure takes 0.3 to 5 ms (painting a field is the 5), the ECharts option 0.1 to 1.5 ms,
  ECharts' server-side SVG 3 to 35 ms and the scene's SVG 0.3 to 3.4 ms.

## Stage 2: one clock, scenes under the spec, one link store

**The figure at step t.** `FigureClock<F>` (`spec/clock.ts`) is the one definition, for any kind of figure (a spec, a
scene, an ECharts option, a frame of a timeline). The six definitions the review found now sit on it:

| Before                                                           | Now                                                                                                                                                                                                        |
| ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ViewFrames` (`views/_view.ts`) read by `FramesPlayer`           | `viewClock(frames)`; `FramesPlayer` plays it with `useClockPlayback`, on a shared store when given `link`                                                                                                  |
| `Timeline` frames (`animation/`)                                 | `timelineClock` and `timelineSceneClock` (one steady layout)                                                                                                                                               |
| `usePlayback(count)`                                             | `useClockPlayback` over `framesClock(count)` on a store of its own                                                                                                                                         |
| `useTimelinePlayback`                                            | `useClockPlayback` over `timelineClock`                                                                                                                                                                    |
| `useLiveRun`'s ring of states                                    | `LiveRun.clock` (`start` moves as the ring drops states; `open` and `advance`)                                                                                                                             |
| `useSession` + `StepCursor`, and the page export reading the DOM | the cursor reads and writes a `LinkStore` (`useStepLink`); `SessionExport` takes a `page` clock and records it headless with `pageClock` and `clockFrames` (the DOM path stays for layout panels until R3) |

`useClockPlayback` is the one controller: `usePlayback` and `useTimelinePlayback` are clocks under it. Seek is a
write of `LinkState.step`; `sessionClock(s).fork(t, { seed, config, edit })` forks through the session API and gives
a clock starting at `t`. A live clock (`open`) advances only forward: past frames do not change (tested on two runs
in `clock.test.ts`). `clockOfClocks` puts several clocks (different methods, different lengths) on one step axis;
`spanRates` maps a short run onto a long one so they end together, and while any clock is live the outer end is the
least reach of the live ones.

**Export.** `clockFrames` and `clockGif` draw through the scene backend and the rasteriser, headless, with text as
stroke glyphs (`animation/strokes.ts`, digits from the engine's `digitPenPaths`). `pageClock` lays figures out as a
page with a title and a caption. Cost in Node: a 640 by 400 frame about 37 ms, an 860 by 480 frame about 32 ms, a GIF
of 11 frames 315 ms (about 29 ms a frame, 112 KB). WebM needs WebCodecs and so stays browser-only
(`animation/video.ts`).

**Scenes under the spec.** `FigureSpec.scenes` holds scene cells (`SceneCellSpec`: a `Scene`, a title, `fit`)
laid out on the grid with the panels; the scene backend draws them as a scaled group, the ECharts backend as an image of
`sceneToSvg`. A chart and a diagram so compose in one figure and play on one clock (acceptance figures 04 and 06).

**One link store.** `LinkState` gains `zoomScale` and the brush's scale names. `spec/links.ts`: `linkHit` (the datum
or scene node under a pixel by id), `tooltipAt` (a row per mark there, with a mark's own `tooltip` text per datum),
`highlightScene`, `linkHandlers` (hover, select, seek, brush by drag, zoom by wheel, reset by double click) and
`withLinks` (the state drawn back on a spec). `SpecChart` uses them with a tooltip of its own (ECharts' is off);
`Chart` (`bindLink`: item hover by data id or name, `datazoom`, `brushEnd`; it highlights the store's hover and
follows its zoom) and `SceneView` (hover and click by node id, highlight of the hovered and selected) write the same
store. `react/linked.test.tsx` hovers a chart, reaches a scene and comes back.

**Stage 1 leftovers.** Scales take tick fonts (`size`, `family` in the live backend, `weight`) and `every` (one
category label in so many, or `auto`); `axisScale` maps ECharts' `interval` and fonts onto them, so no axis option
sends a builder back to the layer path. `intervalChart` draws through the spec. `barChart`'s `labelSize` and
`colourOffset` are spec options. Field marks paint the smoothing modes (`smooth`, `levels`) and dim the values
outside `selected`; `heatmapChart` keeps the layer path because its colour bar takes a live range selection.

**Left for stage 3.** Point markers of their own (`plane`, `path://`), turned markers and labels on bubbles; a live
colour-bar selection on the spec (then `heatmapChart` moves); `cellText` hover cells; the DOM fallback of the page
export for layout panels (R3); removing the layer branches that `plainPlot` no longer reaches.

## Stage 3: the session panels, the colour mode and the leftovers

**One generic panel (R3).** A layout's `figure` panel (`{ kind: 'figure', name, args?, hold?, seek? }`) draws a figure
the page registers by name in `figures`: a builder from what the viewed step shows (the step, the run so far, the
state at the step, probes, the page's figure and mode, the panel's arguments) to a figure spec or a scene, or a
`FigureClock` of its own. `panelFigureClock` (`react/session/figures.ts`) makes the builder a clock over the session;
`PlayedFigure` (`SessionFigurePanel.tsx`) plays it on the page's step and link store through `SpecChart`, so it
seeks, links and exports with the page. The record kinds are frozen: `FROZEN_PANEL_KINDS` (rows, field, strip, table,
images, graph, points, scene, zoom, landscape, stability, equation, audio, transcript, samples) keep working and take no
new options or siblings; `GenericPanel` is the rest. A new picture is a figure panel.

**The tape panels onto the generic panel.** The panels that are only a chart of channels now build a figure spec at
step t (`react/session/channels.ts`) and play it as a clock in `PlayedFigure`:

| Panel                           | Before (layer path)                                    | After (spec clock)                                                    |
| ------------------------------- | ------------------------------------------------------ | --------------------------------------------------------------------- |
| `curves` (overlay, comparison)  | ECharts lines, a step marker layer                     | the same lines and legend; truth and events keyed rules in the legend |
| `curves` with `runs` (a family) | faint runs, the mean in bold                           | the same                                                              |
| `curves` with intervals         | an interval strip on y from -1                         | the same bars and colours; y from 0                                   |
| `sweep`                         | trials, the viewed one an `emptyCircle`                | the same, the viewed one a hollow spec marker                         |
| `series`                        | one line per element                                   | the same                                                              |
| `trajectory`                    | paths, heads, an ellipse, the surface as a ramp at 0.6 | the same paths; the surface as muted contour lines                    |
| `tensor` (no labels or marks)   | an ECharts heatmap of cells                            | labelled cells (values written up to 36), a viridis bar               |

The marked tensor (row and column labels, marks) keeps `matrixMarksView`; `probe` and `projection` draw records
through their views. Two backend fixes came with it: keyed rules reach the ECharts legend, and cells on a one-category
band axis no longer collapse.

**Every panel exports headless.** `layoutParts(layout, ctx, t)` (`react/session/stills.ts`) draws each panel of a
layout at a step from the session alone: figure panels from their clocks, the tape panels from `channels.ts`, the rows
and field panels from pure builders split out of their components (`rows.ts`, `field.ts`), record panels from their
still views (`stillOf`), multiples per facet cell; `partsPage` sets the parts in a grid under their titles and
`pageSvg` frames it. `SessionExport` draws stills and recordings from it: the DOM capture and the recorder that moved
the cursor are gone (`root` is accepted and unused). Not exported yet: the `tape` debug view and `inner` sessions.

**The colour mode is fixed when a figure is built (R6).** Builders note the mode an option was built in
(`theme/_built.ts`, on a symbol key, kept by a spread copy and ignored by ECharts and JSON); `chartToSvg` draws it in
that mode, so an export never puts a light chart under the dark theme, and draws a hand-written option in the site's
dark theme unless asked for light, with an optional background. Headless clock frames of scenes default to dark.
Building defaults stayed light in this stage; stage 4 made dark the default. Contrast against the background: text at least 4.5:1 in both
modes (muted 4.74 light, 7.85 dark); grid and axis lines are faint by design (1.3 to 1.9); the Tableau palette reaches
3:1 for every colour in dark, but in light tab1, tab6, tab8 and tab9 fall to 2.0 to 2.7.

**A live colour-bar selection.** `LinkState.colourRange` (a colour scale and a range of its values): `withLinks` sets
it as the `selected` of every field on that scale (kept per field and range, so a hover repaints nothing), the
resolved bar carries it (`ResolvedColourBar.selected`, `barSelection`) and both backends veil the bar outside the
range with a handle at each end. `linkHandlers` selects by a drag along a bar and clears by a click on it
(`colourRange`, default on), so `SpecChart` has it with no option. `heatmapSpec` (`charts/heatmap.ts`) builds a
heatmap as a spec and `heatmapChart` draws it through the ECharts backend; the layer `heatmap` keeps its visual-map
selection for the views that compose it.

**The stage-2 leftovers.** Point marks take markers of their own (`symbol`, an SVG path, drawn as polygons by the scene
backend, `spec/_symbol.ts`), turned markers (`rotate`, clockwise, one or per point), `hollow` markers and labels beside
each marker clear of its size (`labels`, `label`); `scatterChart` keeps the layer path only for `image://` symbols.
`cellText` becomes transparent rectangles with their own tooltip text (an ECharts formatter, a scene `<title>`).
`plainPlot` and its fourteen unreachable layer branches are gone (no reference to it remains). A field of cells now
reaches half a cell past its end nodes, as its image is painted.

**References.** `panel-figure-t{1,4,8}.scene.svg` (a builder over a session at three steps), `page-dark.svg` (a page
exported headless, dark) and `heatmap-selected-{light,dark}.{echarts,scene}.svg` (`react/session/references.test.ts`,
`spec/references.test.ts`). Gallery: `charts/18-point-markers`, `interaction/08-colour-bar-selection`,
`panels/12-figure-panel`.

## Stage 4: the leftovers, the views onto the base, and the references widened

**Dark by default.** `defaultMode` (`theme/tokens.ts`) is `'dark'`, as the site is: every builder, view, export and
token reader that takes an optional mode falls back to it (`'light'` on request). The categorical palette follows the
mode (`categoricalPalette(mode)`, `categoricalColour(i, mode)`): in light, tab1, tab6, tab8 and tab9 are darkened to
reach 3:1 against white (`#e7730d` 3.06, `#d570b6` 3.08, `#97981b` 3.08, `#14a2b1` 3.07), mixed toward black so the
hue stays; the least distance between two colours under any colour-blind simulation is unchanged (4.85), tritanopia's
falls from 15.2 to 10.0. The dark palette is Tableau's own. Turning the default exposed one bug: a scene cell inside a
figure resolved its tokens in the final SVG's mode; `specToScene` now resolves them in the figure's own.

**The headless page has every panel.** The `tape` panel exports as what it holds (`tapeParts`: a curve part per group
of metric names, `metricGroups`, the return per episode, each tensor as cells or its norm, the last frame, the latest
message of each kind, each projection), and `inner` sessions export at the outer step (or their own) through
`SessionExport`'s `inner` prop. omai-meta's example runner loads `omai-render/react`, so its examples are checked.

**The views onto the base.** The labelled matrix with marks and the token strip are figure specs (`matrixMarksSpec`,
`stripSpec`, with `matrixMarkLines`, the marks as line marks on the cells' edges); the views keep their names and draw
the spec through `specToECharts`, and the marked tensor panel of a session plays on the clock like the unmarked one
(`tensorSpec` takes the marks probed at the step). The private helpers of `views/_view.ts` that copied base logic
now use it: `spanOf` is `extentOf` with a fallback, `limitsOf` is `logRange`'s decades, `wantsLog` and
`nearestIndex` live in `figure/limits.ts`, and `outlined`, which restyled built ECharts series by field name, is the
`outline` option of `points` (a colour and width on every marker). Removed with nothing left reaching them:
`cellShapes`, `CellShape`, `matrixMarkLayers`, `outlined`, a private copy of `nearestIndex`, and the last unused
imports of the matrices builder (`tsc --noUnusedLocals --noUnusedParameters` finds no dead code in render).

**Base fixes on the way.** The ECharts backend draws a line off a category's centre on a band axis in pixels (a line
series snapped it to the centre); resolve keeps an explicit `every: 1` so every category label shows; a line on a log
scale skips the points the scale cannot show and joins their neighbours (a NaN still breaks it); `subplots` keeps room
for a secondary axis, as `cartesian` does (a right-hand axis in the last column was drawn off the figure); the resolve
step moves a panel right when the names of its band y axis are wider than the padding (the forest plot's names were cut
at the edge); `attributionImageView` no longer counts its colour bar's room twice (its map was drawn at half size).

**References (R7 widened).** Every mark family in dark mode (`family-*-dark.scene.svg`), the two views that moved by
both backends in dark mode (`fixtures/views/{matrix-marks,strip}.{echarts,scene}.svg`, `views/references.test.ts`),
and one test that renders every gallery recipe headless and fails on an exception (`apps/site/src/gallery/
render.test.tsx`, about 25 seconds on one worker).

**Left as they are.** The attribution views (waterfall, beeswarm, force: SHAP drawings in pixels, needing arrows and
off-centre points in the ECharts backend), the raw series of `boards`, `examples`, `images`, `rules` and
`modalities`, the frames model beside the clock (`ViewFrames`, read through `viewClock`), the stable layouts over
steps (`structure-steps`, `diagrams`), the viewport maths of `zoom.ts`, the tables drawn as scenes, and the
model-specific views the review lists (`steps`, `margins`, `stages`, `trees`, `agents`, `epicycles`,
`model-run` and their players). Each would be a short composition once the base has the marks named above.

## Changes to the plan the prototype suggests

- Do stage 2's headless export through the scene backend, not ECharts' SSR: it is 10 to 30 times faster and already
  matches the ECharts picture. ECharts stays the live backend.
- Move the scene backend's part of stage 3 forward: it exists now for cartesian panels, and the references need it.
- R5's store worked with `step` and the pointer's scale added; brush and zoom on spec figures, and scenes on the
  store, belong to stage 2 as planned.
- Pin the grids of the old builders (`outerBoundsMode: 'none'`) in stage 1, so overlays and the spec agree.
