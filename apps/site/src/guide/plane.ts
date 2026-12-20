/**
 * Drawing helpers for the Guide pages whose figure is a plane: a grid of query points over the rows of a dataset, and a
 * field computed on that grid drawn as a figure. They reuse the field maps of the examples (`examples/_shared/maps.ts`),
 * so a page and an example draw a decision map or a density the same way.
 */
import { asTensor, type TensorLike, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import type { Layer } from 'omai-render/charts'
import { type Figure, figure } from 'omai-render/figure'
import type { Chart } from 'omai-render/react'
import type { ColourMode } from 'omai-render/theme'
import type { ComponentProps } from 'react'
import {
  axesOf,
  classMap,
  densityMap,
  fieldLayers,
  gridOfValues,
  gridRows,
  type Window,
  windowOf,
} from '../../../../examples/_shared/maps.ts'

type ChartOption = ComponentProps<typeof Chart>['option']

/** A grid over the rows of a dataset: the window it covers, its size and the grid points as rows. */
export interface Plane {
  readonly window: Window
  readonly n: number
  /** The grid points, one per row: n * n rows of two columns. */
  readonly grid: Value
  /** The dataset's rows as plain pairs. */
  readonly rows: readonly (readonly number[])[]
}

/**
 * A grid of n by n points over the extent of two-column rows, with a small margin.
 *
 * @param x - The rows.
 * @param n - Points along each side (default 60).
 * @returns The plane.
 */
export function planeOver(x: TensorLike, n = 60): Plane {
  const rows = toArray(asTensor(x)) as number[][]
  const window = windowOf(rows)
  return { window, n, grid: tensor(gridRows(axesOf(window, n))), rows }
}

const field = (plane: Plane, values: TensorLike): number[][] => gridOfValues(toFlat(asTensor(values)), plane.n)

/**
 * A two-class field (a probability or a score) on a plane, with the rows over it in their class colours.
 *
 * @param o - The plane, the field's values at its grid points, the rows' classes, the colour mode, and what the field
 *   is: its label, the value that is the boundary (default 0.5) and the ends of its colour ramp (default 0 and 1).
 * @returns The chart option.
 */
export function classField(o: {
  readonly plane: Plane
  readonly values: TensorLike
  readonly labels: TensorLike
  readonly mode: ColourMode
  readonly label?: string
  readonly boundary?: number
  readonly range?: readonly [number, number]
  readonly ringed?: readonly number[]
  readonly ringName?: string
}): ChartOption {
  const boundary = o.boundary ?? 0.5
  return classMap({
    window: o.plane.window,
    field: field(o.plane, o.values),
    centre: boundary,
    range: o.range ?? [0, 1],
    label: o.label ?? 'P(class 1)',
    boundary,
    rows: o.plane.rows,
    labels: toFlat(asTensor(o.labels)),
    classNames: ['class 0', 'class 1'],
    ...(o.ringed === undefined ? {} : { ringed: o.ringed, ringName: o.ringName ?? 'ringed' }),
    width: 540,
    height: 420,
    xLabel: 'x₁',
    yLabel: 'x₂',
    mode: o.mode,
  }) as ChartOption
}

/**
 * A density (or any non-negative field) on a plane, with the rows over it coloured by group.
 *
 * @param o - The plane, the field's values, the colour mode, its label, and the rows' groups with their names.
 * @returns The chart option.
 */
export function densityField(o: {
  readonly plane: Plane
  readonly values: TensorLike
  readonly mode: ColourMode
  readonly label: string
  readonly groups?: TensorLike
  readonly names?: readonly string[]
}): ChartOption {
  return densityMap({
    window: o.plane.window,
    field: field(o.plane, o.values),
    label: o.label,
    rows: o.plane.rows,
    ...(o.groups === undefined ? {} : { groups: toFlat(asTensor(o.groups)) }),
    ...(o.names === undefined ? {} : { names: o.names }),
    width: 540,
    height: 420,
    xLabel: 'x₁',
    yLabel: 'x₂',
    mode: o.mode,
  }) as ChartOption
}

/**
 * The layers of a field on a plane (heat map and contours), to draw other layers over.
 *
 * @param plane - The plane.
 * @param values - The field's values at the grid points.
 * @param label - What the field is.
 * @param mode - The colour mode.
 * @returns The layers.
 */
export function fieldOn(plane: Plane, values: TensorLike, label: string, mode: ColourMode): Layer[] {
  return fieldLayers({ window: plane.window, field: field(plane, values), label, mode })
}

/**
 * The figure a plane is drawn in: about as tall as it is wide once the colour bar is beside it, so a field's square
 * grid fills the plot.
 *
 * @param mode - The colour mode.
 * @returns The figure.
 */
export function planeFigure(mode: ColourMode): Figure {
  return figure({ width: 540, height: 420, mode })
}
