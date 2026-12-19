# The figure spec, the clock and the link store (render stage P)

The prototype of the render programme (`docs/code-review/render-programme-2026-12.md`, stage P): R1 (a figure spec of
render's own, with backends), R2 (one clock), R5 (one link store) and R7 (reference pictures), built narrow on the three
acceptance figures of the review (`docs/code-review/findings/render-2026-12.md`): 01, a loss with a band followed by a
playhead; 03, a live decision boundary over points; 07, small multiples on shared axes with one playhead. The code is
`packages/render/src/spec/` and `packages/render/src/react/spec/` (`docs/structure.md` section 6). The builders in
`charts/` and every page are unchanged.

## Status

Built: the spec for cartesian panels with line, band, point, field and rule marks and grids of them on shared scales; the
resolve step; the ECharts and scene backends; the clock with `sessionClock` and `holdStill`; headless export to an
animated SVG and a GIF; `LinkState.step` and the pointer's scale, `panelAt` and `withLinks`, `useClockPlayback` and
`SpecChart`; reference SVGs of 01, 03 and 07 from both backends (`packages/render/fixtures/spec/`); the gallery recipe
`animation/08-figure-spec`. Not built: brush and zoom on the store, scenes as panels, fork, export of a page.

## The spec

A `FigureSpec` is plain data: the `Figure` (size, padding, mode, font size), a title, a grid (`rows`, `cols`, gaps),
named scales, panels and a legend switch. A panel has a place on the grid (row, column, spans), a title, the names of its x
and y scales (default `x` and `y`) and a list of marks. A mark is one layer with its encodings: `line` (x, y, width,
dash), `band` (x, lower, upper), `points` (x, y, and classes on a categorical scale), `field` (a grid of values on a
sequential scale, or class probabilities with their boundaries) and `rule` (a line at an x or a y across the panel). A
mark may carry a `key` (its legend entry and colour) or a fixed colour.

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
a line under one key show as a line). The legend is the figure's, above the panels.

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

## What stage 1 widens

- The marks of the cartesian charts: areas and steps, bars and histograms, error bars, text and annotations, heatmaps
  of categories, contours and vector fields, then the distributions and evaluation charts; per-mark tooltips.
- Scales: time, categorical positions (bars), symmetric log, reversed; colour scales that diverge; size and shape
  scales for points.
- Guides: colour bars at the figure level (one bar for panels that share a colour scale), legend placement (right,
  bottom, inside), axis options (no ticks, formats, label rotation), data aspect (`equal`) from `aspect.ts`.
- Layout: spans, marginal panels, text and TeX cells (`grid.ts` has them); panels of different scales in one row.
- The builders in `charts/` move onto the spec one by one, each keeping its output (its tests are the check), with
  colour, padding and legend leaving the layers (R4).
- Text in rasterised frames: the stroke glyphs of `omai-engine/datasets` (`stroke-glyphs.ts`) could draw labels as
  paths, so GIFs of the scene backend carry their axes.

## Changes to the plan the prototype suggests

- Do stage 2's headless export through the scene backend, not ECharts' SSR: it is 10 to 30 times faster and already
  matches the ECharts picture. ECharts stays the live backend.
- Move the scene backend's part of stage 3 forward: it exists now for cartesian panels, and the references need it.
- R5's store worked with `step` and the pointer's scale added; brush and zoom on spec figures, and scenes on the
  store, belong to stage 2 as planned.
- Pin the grids of the old builders (`outerBoundsMode: 'none'`) in stage 1, so overlays and the spec agree.
