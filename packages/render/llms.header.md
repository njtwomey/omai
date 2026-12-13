# omai-render

> Figures for omai: ECharts option builders, a figure model, graph layouts, diagrams of structures, views of
> omai-engine exposition records, SVG, PNG, GIF and WebM export, and React bindings including the session layer (the
> hook, the player, the panels). This index lists the main things in `src`: chart builders, views
> of records, layouts, export and the React components and hooks. It is not every export. The source is the reference.

The data comes from omai-engine (a traced run, an exposition record, a structure, a live session): see the
`llms.txt` of omai-engine (`packages/engine/llms.txt` in the repository, `node_modules/omai-engine/llms.txt` once
installed).

## What to use to show something

| To show                              | Use                                                                                                   |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| Why a fitted model does what it does | its `exposition` records: `stillOf(record)` (`omai-render/views`), `ExpositionView` (React)           |
| How a run got there, step by step    | a `session`: `metricChart(session.run(), names)` (`omai-render/trace`), `SessionPlayer` (React)       |
| Numbers of your own                  | the builders in `omai-render/charts` (`cartesian`, `lines`, `points`, `heatmap`, `matrix`, `density`) |
| A function or its geometry           | `fn`, `parametric`, `implicit`, `tangentLine`, `riemann`, `taylor` (`omai-render/charts`)             |
| A network, graph or tree             | `omai-render/structures` with a layout from `omai-render/layout`                                      |
| An equation with live values         | `tex` and `live` (`omai-render/maths`)                                                                |
| A file for slides or a document      | `chartToSvg`, `sceneToSvg` (`omai-render/svg`), `encodeGif` (`omai-render/animation`)                 |

A headless program from data to SVG is in the `llms.txt` of omai-engine, under "Showing how something works".

## How to use this index

Go from the domain list below to the domain's page, then to the file, then follow its imports. A small domain's page
has every entry. A large one's (such as `react`) is a contents page: the names by folder and file, with a link to a page
per folder (`index/<domain>/`) that has the entries. Each entry is one line: kind, name,
what it is, `path:line` (relative to the package root) and the import path. Entries are not complete and carry no
signatures: open the source for those. The kinds are the engine's (`function`, `structure`, `table`, ...); a React
component or hook is a `function` whose description says so. `index/index.json` has every entry for tools. The domains
below are the folders of `src`.

## Conventions you need

- Headless and React. Everything outside `src/react` is headless: it takes plain data and returns data (an
  `EChartsOption`, a `Scene`, an SVG string, bytes) and runs in Node. React lives only in `omai-render/react`, which
  has `react` and `react-dom` as peer dependencies (version 19); install them yourself. Rasterising SVG (`svgToPng`,
  `svgToPixels`) needs a browser canvas, and `encodeWebm` the browser's video encoder (`canEncodeVideo`).
- Import from an entry point, not a file: `import { figure } from 'omai-render/figure'`, `import { Chart } from
  'omai-render/react'`. Every folder under `src` is an import path (`omai-render/<domain>`); `omai-render` itself
  re-exports the headless domains. Inside the library, relative imports carry the `.ts` extension. In the repository, resolving
  packages to TypeScript source needs the `source` condition and a TypeScript loader (`tsx --conditions=source`; Node's own
  type stripping does not take all of the source).
- A figure is a model plus a builder. `figure({ medium, width, aspect })` (`omai-render/figure`) gives the size,
  padding and type of a figure per medium (`page`, `blog`, `slide`, `thumbnail`); `gridSpec`, `withMarginals` and `bento`
  lay out panels; limit policies fix axes for figures that change as controls move. The builders in `omai-render/charts`
  (line, bar, histogram, heatmap, fields, ...) return an `EChartsOption` or layers that combine on shared axes. Graph
  layouts (`omai-render/layout`) return positions only; `omai-render/structures` draws an engine `Structure` as a scene.
- Export. `chartToSvg(option, { width, height })` and `sceneToSvg(scene)` give SVG text (`omai-render/svg`);
  `composeSvg(width, height, parts)` puts charts and labels into one document; `encodePng(pixels)` gives PNG bytes
  from RGBA pixels and `svgToPng(svg, width, height)` a PNG data URL (browser only); `animatedSvg(timeline)` gives a
  self-playing SVG, and `timelineFrames(timeline)` gives pixel frames for `encodeGif(frames)` and `encodeWebm(frames)`
  (`omai-render/animation`). In the browser, `FigureFrame` offers a menu of exports on a figure (png and svg by
  default; gif and webm for a figure with a `playback`; `mp4` and `json` only through your own `onExport` handler).
- From a trace to a figure. A traced engine `Run` goes to `omai-render/trace` (`metricChart(run, ['loss'])`, tensor
  trajectories, episode returns, optimisation paths). A result with `exposition` records goes to `omai-render/views`:
  `viewFor(kind)` is the registry of standard views, `stillOf(record)` gives the chart option or scene that explains a
  record, and the views of one record kind also give player frames. Records come from `omai-engine/exposition`.
- The session layer (React). `useSession(method, options, deps)` and `useSessions` (variants of one method in step) run
  an engine `Method` live under a producer and give a `LiveSession`; `Player` and `SessionPlayer` are the playback
  controls over it; `SessionPanels` draws a layout of panels over the tape, with `RowsPanel` and the record panels
  (`StripPanel`, `TablePanel`, `ImagesPanel`, ...) beside it; `ExpositionView` picks the standard view of any record. `omai-render/producer` is the headless side: main-thread and Web Worker producers, the
  method registry (`methodRegistry`) and the tape as a file (`tapeOf`, `parseTape`, `replaySessions`); the React hook
  `useTape(file, registry)` replays one.
- Start policies (React). `start` on `useSession`'s hook options (and `useSessions`, `useLiveRun` and `SessionPlayer`)
  says when a session computes and where its cursor starts. One line each, with when to use it:
  - `start: 'play'` (live, the default): nothing is computed until play, then the run is computed ahead of the cursor.
    Use it when exploring, or when the run may be long or endless.
  - `start: 'first'` (primed): the whole run is computed in the background (in slices of each animation frame, or in
    a worker) and the cursor is parked at step 0, paused, until play. Use it for slides and demos where the animation
    should be ready the moment you press play.
  - `start: 'end'` (eager): the whole run is computed in the background and the cursor jumps to its end when it is done.
    Use it for a short run where you want the finished result at once. An engine `mode: 'eager'` in the options means
    `'end'` unless `start` is given.

  The handle shows how far a session is: `live.status` is `'preparing'` (the tape is incomplete, nothing plays),
  `'ready'` (the whole tape exists, nothing plays) or `'running'` (playing; a play pressed before the tape is ready
  plays at the head, as live does), `live.progress` runs from 0 to 1 over the options' `steps`, and the hook option
  `onReady` is called once the whole tape exists. A host can start the player with `live.play()` and stop it with
  `live.pause()`. `live.dispose()` stops the producer, terminates a worker and drops the tape (unmounting does this
  by itself). `useLiveRun(algorithm, { maxSteps, start: 'first', history })` is the same for an algorithm; its
  `history` is a ring buffer of that many states (stepping back stops at `oldest`), and it returns `phase` (the
  status) and `progress`.
- Slides and hidden pages (React). Four things on the handle serve a host that shows and hides sessions:
  - `active` (hook option of `useSession`, `useSessions`, `useLiveRun` and `usePlayback`, default true): while false
    nothing computes (no priming, the producer stopped, a worker paused, the player's clock off) and the tape and the
    state are kept; it carries on when true again (a `usePlayback` that was playing is still `playing`, its clock off,
    and plays on from the same frame unless the caller paused it meanwhile). So a slide that should stay paused when it is shown again must pause explicitly (`pause()` before it is hidden, or on return): `active` keeps a playing run playing, it does not pause it. `live.halt()` and `live.pause()` are the
    imperative forms; `dispose()` throws the tape away, and is safe to call from a frame that was already queued.
  - `live.disposed` is true after `dispose()` until `compute`, `play`, `advance` or `apply` uses the session again. The
    `status` then reads `'preparing'` (a session at step 0), which is not a restart; check `disposed` to tell them apart.
  - `live.madeWith` is `{ config, seed }` of the run on the tape (`live.session.config` and `.seed`). A change of the
    options is applied after 250 ms, or held until play, so until then the options are newer than the run: draw what the
    run was made with from `madeWith`. `useLiveRun` has the same, `run.madeWith`: `{ algorithm, config, seed, maxSteps,
    capacity }` of its run (it remakes at once, there is no pause). Neither holds what is computed from the data (the
    true function, the dataset): take your own snapshot where the run is replaced (in the producer, or in a ref).
  - The controller is the one source of truth. `pause()`, `seek(n)`, `step()` and `reset()` of `usePlayback`,
    `useLiveRun` and the `SessionPlayer` win over a clock tick that was queued before them, so `pause(); seek(0)` leaves
    the player paused at step 0 whatever frame callback comes next; a tick reads the latest position and the playing
    flag, not what the last render saw, and a controller kept from an earlier render acts on the latest state.
    `live.playingNow()` is the same for a host's own callback.
  - `live.progress` is the step reached over the options' `steps` while the run goes on, and exactly 1 once it has
    ended, whatever its length (a run that converges after 8 of 1000 steps jumps to 1 on its last step).
- Pacing live playback (React). A live session (the `'play'` start policy) computes only as far ahead of the cursor as the
  page will use while it plays: half a second of playback at the player's `fps` (at least 8 steps), then it rests, and goes
  on when the cursor has used half of that. The frames go to drawing the animation and not to a buffer nobody is watching
  (on the main thread a producer took about 12 ms of every frame, however far ahead it was). `lookahead` in the hook options
  sets the steps (a number) or turns pacing off (`false`, the earlier behaviour); a worker has its own `lookahead` in
  `workerProducer`. The player tells the producer the cursor and the rate through `live.follow(step, fps)`; a host that
  drives its own clock calls it too. Primed (`'first'`) and eager (`'end'`) sessions compute the whole run whatever this says,
  at a smaller share of the frame while they play. `SessionPlayer` plays a live run with a preroll: after Play (and whenever
  it catches up with the head) the clock waits for a quarter of a second of steps, or at most 250 ms and one step, so a
  method slower than the rate plays in even bursts; the statistics line shows "buffering" and the steps ahead. A single step
  dearer than a frame still blocks the main thread; only a worker helps there.
- Stepping a live algorithm (`useLiveRun`). `stepsPerFrame` is a number, or `'auto'`: the steps are timed as they run and as many
  are taken each frame as fit in `frameBudgetMs` (default 8, at most `maxStepsPerFrame`, default 16), so a cheap algorithm
  plays fast and a dear one does not stall the page. After a slow frame the clock owes frames and runs their steps at once;
  `catchUpMs` (default 40) bounds the time one tick spends computing them, and past it the rest of the debt is dropped (the
  animation runs a little slow instead of freezing for half a second). A step dearer than a frame still blocks the main
  thread; only a worker (`useSession` with `workerProducer`) helps. `useLiveRun` is not paced like `useSession`: it
  computes in the frame that draws the steps, there is no buffer ahead of the cursor.
- Player and panel settings (React). `SessionPlayer` takes `fps` (the rate; with `onFpsChange` the host owns it),
  `eagerToggle={false}` (hide the Eager button) and `statistics={false}` (hide the line of event counts and slice
  time). Its starting rate and mode come from the session preferences: a `SessionPreferencesProvider` with `defaults`
  (`{ mode, hold, fps }`) and `storage` (`false` for none, or a `Storage` of the host's; the browser's `localStorage`
  under the key `omai-session-preferences` by default) gives a subtree its own, read by `useSessionPreferences` and
  changed by `useSetSessionPreferences`. The size of every panel (width, height, type size, padding) is the figure of a
  `PanelFigureProvider figure={figure({ width: 640, height: 400, fontSize: 14 })}` above them, or the `figure` prop of
  `SessionPanels`; the default is 440 by 320. The expand and export buttons of every panel's frame go with
  `chrome={false}` on the same provider (`PanelFigureProvider chrome={false}`), on `SessionPanels`, `TapeView` and
  `TapeChannels`, or on one panel component (`StripPanel`, `FieldPanel`, `ZoomPanel`, ...); `FigureChromeProvider` sets
  it for any frames below it, and a frame's own `chrome` prop wins.
- States that an algorithm changes in place (React and engine). What a view draws at a step comes from what was
  recorded at that step (`observe`, or `ctx.log` and `ctx.emit` at emit time), or from `session.stateAt(t)`, which is
  exact through checkpoints; `session.state` is the live object. An algorithm that mutates its state in place gives
  an optional `snapshot(state)`, and `useLiveRun` keeps each frame of its history through it, so every frame shows its
  own step. States need not be immutable.
- Fluid figures and a page without a kit (React). `ResponsiveChart` measures its container and calls `build(fig)` for that width
  (`narrowAspect` under `narrowBelow`, `square` for equal units, `overlay` for draggable handles with `{ projection, size }`);
  a layer built with no `mode` takes the mode of the chart that draws it; `chartProjection` needs no ECharts call for a chart
  with numeric grid and axis limits, so dragging logs no warnings (`useChartProjection` gives a new projection after a redraw that moved the box,
  so overlays follow a resized chart). `points` takes `symbol: 'plane'` (a table of `SYMBOLS`), `symbolRotate` and `labelOffset`; `heatmap` takes
  `cellText` for per-cell hover text; `image` takes `Pixels`. `useParams(initial)` holds a figure's own knobs. `useJob({ stages,
  inputs, active })` is the recipe for a heavy one-shot with a progress bar and no autostart (the stage is readable while it runs;
  a generator stage yields a fraction; a single blocking stage is a `workerStage` (`omai-render/producer`, with `serveStage` in the worker), which
  is terminated when the job is replaced). `FigureFrame` has `purpose`, `controls`,
  `readouts` and `caption` slots, a permalink on its title, and `Readouts` and `Controls`; `size` and `width` on `NumberField`,
  `Toggle`, `Select` and `Choice`.
- A deck in one React tree (React). `ActiveProvider active` gates every session hook and player below it (an explicit `active`
  wins); `ThemeProvider mode tokens cssVariables` nests, pins a slide's theme and names the host's CSS variables;
  `--omai-control-scale` (or `ControlScaleProvider`) scales controls and players with their popups, and `Player` and `SessionPlayer`
  take `size`. For export, every live figure root has `data-omai-state` (`preparing`, `idle` when nothing is computing, `ready`, `failed`), `live.settled` is a
  promise of `{ ok }` per run, and `waitForSettled(root)` waits for all figures under a root.
- Controls and interaction (React). Form controls, controls generated from a `Space` and a dataset picker are in
  `react/controls` (`ControlPanel columns` drops columns on a narrow screen); draggable points (`place` puts the one point where the reader
  clicks), brushes and hover overlays are in `react/interaction` (an `InteractionOverlay` passes pointer events to every tool's `Backdrop`, so a
  `Probe` and `DraggablePoints` stack); `Chart`, `SceneView`,
  `StructureView` and `FigureGrid` are the base components in `react`.
- Look and feel: `omai-render/theme` has the light and dark tokens, palettes and number formatting; `omai-render/maths`
  typesets TeX through KaTeX.

## Where to look

1. This index: find the domain, then the entry.
2. The file at `path:line`: its opening paragraph says what it is; each export has TSDoc with an `@example`.
3. Its imports, for the pieces it composes. A domain folder's `index.ts` opens with a summary of the folder.
