# Render programme, December 2026

Adopted by the owner on 2026-12-19 after the render review ([findings/render-2026-12.md](findings/render-2026-12.md)): all seven
decisions as recommended. The render base is the general foundation for everything later; playability (a run played over time:
playhead, scrub, seek, fork, live, many figures in step), composability, alignment, synchronisation and boundaries come first.
The auto-graph from observables is out of scope.

## Decisions adopted

| #   | Decision                                                                                                                                 |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| R1  | A render figure spec of its own, with ECharts and scene backends, built in steps: the cartesian panel and headless chart animation first |
| R2  | One clock: one "figure at step t" contract for every player and export; page export moves onto it                                        |
| R3  | Session panels: the model-specific kinds frozen; one generic figure panel                                                                |
| R4  | The figure owns colour, padding and legend, not each layer (colours on some pages change)                                                |
| R5  | One link store for hover, brush, zoom and the playhead, used by charts and scenes alike                                                  |
| R6  | Exports: the colour mode fixed when the figure is built; exports can take the site's dark theme                                          |
| R7  | Picture tests: a small set of reference SVGs                                                                                             |

## Stages

| Stage | What                                                                                                                                                                                                                                  | State                                                                                                   |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| P     | Prototype (narrow): the figure spec for one cartesian panel with layers, the ECharts backend, R2's clock, a headless animation of a run from it, R7's first reference SVGs; proves the design on the acceptance figures 01, 03 and 07 | merged 2026-12-19 04:01 UTC; design note docs/design/figure-spec.md                                     |
| 1     | R1 across the cartesian charts, R4 with it                                                                                                                                                                                            | merged 2026-12-19 04:59 UTC: 20 builders on the spec                                                    |
| 2     | R2 and R5 across players, panels, scenes and export                                                                                                                                                                                   | merged 2026-12-19 05:52 UTC: one clock, one link store, scenes in figures, headless export              |
| 3     | R3, then R6; the scene backend under the figure spec                                                                                                                                                                                  | merged 2026-12-19 07:16 UTC: generic figure panel, 15 kinds frozen, colour modes, headless panel export |
| 4     | R7 widened; the views moved onto composition where cheap                                                                                                                                                                              | running                                                                                                 |

Each stage: one agent in its own worktree, local tests, checks by the main session, merged into local main; nothing pushed.

## Changes the prototype suggested (adopted 2026-12-19)

- Stage 1 also pins the old builders' grids (ECharts 6 `outerBoundsMode` moves them about 5 px), so overlays and the spec agree.
- Stage 2's headless export goes through the scene backend (10 to 30 times faster than ECharts' server rendering, same picture).
- The scene-backend part of stage 3 comes forward: it exists for cartesian panels already.
- Raster frames (GIF) draw text with the engine's stroke glyphs (`datasets/stroke-glyphs.ts`).
