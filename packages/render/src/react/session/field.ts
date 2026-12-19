/**
 * The field panel's chart as a pure function: a vector field probed at a step (arrows or streamlines, nullclines,
 * classified fixed points) with the tape's trajectory over it. The panel and the headless page export both draw it.
 */

import type { EChartsOption } from 'echarts'
import type { VectorField } from 'omai-engine/exposition'
import type { Run } from 'omai-engine/trace'
import { cartesian, type Layer } from '../../charts/plot.ts'
import type { Figure } from '../../figure/index.ts'
import type { ColourMode } from '../../theme/tokens.ts'
import { vectorFieldLayers } from '../../views/fields.ts'
import type { Panel } from './layout.ts'
import { trajectoryLayers } from './trajectory.ts'

/**
 * The field panel's chart at a step: the probed vector field (arrows or streamlines, nullclines, fixed points), receding
 * under the tape's trajectory when the panel draws one.
 *
 * @param record - The vector field probed at the step.
 * @param panel - The field panel.
 * @param run - The tape.
 * @param t - The step.
 * @param options - The colour mode and the figure.
 * @returns The chart option.
 */
export function fieldOption(
  record: VectorField,
  panel: Extract<Panel, { kind: 'field' }>,
  run: Run,
  t: number,
  options: { readonly mode: ColourMode; readonly figure: Figure },
): EChartsOption {
  const { mode } = options
  const base = options.figure

  const over = panel.trajectory
  const layers: Layer[] = [
    ...vectorFieldLayers(record, {
      mode,
      style: panel.style ?? 'arrows',
      // Under a trajectory the field recedes.
      ...(over === undefined ? {} : { colour: 'muted' }),
    }),
    ...(over === undefined
      ? []
      : trajectoryLayers(run, t, {
          paths: over.paths,
          mode,
          ...(over.dims === undefined ? {} : { dims: over.dims }),
          ...(over.trail === undefined ? {} : { trail: over.trail }),
          ...(over.points === undefined ? {} : { points: over.points }),
        })),
  ]
  const names = record.features ?? ['x', 'y']
  const x0 = record.x[0] ?? 0
  const y0 = record.y[0] ?? 0
  return {
    ...cartesian(layers, {
      mode,
      figure: base,
      x: { label: names[0], limits: [x0, record.x[record.x.length - 1] ?? x0 + 1] },
      y: { label: names[1], limits: [y0, record.y[record.y.length - 1] ?? y0 + 1] },
      legend: (record.nullclines?.length ?? 0) + (record.fixedPoints?.length ?? 0) > 0,
    }),
    animation: false,
  }
}
