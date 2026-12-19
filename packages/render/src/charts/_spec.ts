/**
 * The chart builders' inputs as figure-spec marks (internal): a curve as a line or an area, so a builder that draws
 * through the spec keeps the input types it has always taken.
 */

import { areaMark, lineMark, type Mark } from '../spec/spec.ts'
import type { Curve } from './lines.ts'
import type { AxisSpec, PlotOptions } from './plot.ts'

// A dash pattern the spec names: the builders' explicit patterns read as dashed.
function dashOf(dash: Curve['dash']): 'solid' | 'dashed' | 'dotted' | undefined {
  return dash === undefined || typeof dash === 'string' ? dash : 'dashed'
}

/**
 * A curve as a mark: a line, or an area down to zero (`area›, with its line on top) when asked. Its name is its key,
 * so curves of one name share a colour and a legend entry.
 *
 * @param c - The curve.
 * @returns The mark.
 */
export function curveMark(c: Curve): Mark {
  const style = {
    ...(c.x === undefined ? {} : { x: c.x }),
    y: c.y,
    ...(c.name === undefined ? {} : { key: c.name }),
    ...(c.colour === undefined ? {} : { colour: c.colour }),
    ...(c.step === undefined ? {} : { step: c.step }),
  }
  if (c.area !== undefined && c.area !== false)
    return areaMark({ ...style, opacity: c.area === true ? 0.2 : c.area, line: true })
  const dash = dashOf(c.dash)
  return lineMark({
    ...style,
    ...(c.width === undefined ? {} : { width: c.width }),
    ...(dash === undefined ? {} : { dash }),
    ...(c.opacity === undefined ? {} : { opacity: c.opacity }),
    ...(c.markers === undefined ? {} : { markers: c.markers }),
  })
}

// Whether an axis asks only for what a figure-spec scale says. Tick fonts and skipped category labels are scale
// options now (stage 2), so every axis spec of today is; the check stays the one place a new axis option that the
// spec cannot say yet would send a builder back to the layer path.
function plainAxis(a: AxisSpec | undefined): boolean {
  return a === undefined || typeof a === 'object'
}

/**
 * Whether a builder's plot options can be drawn through the figure spec: every axis asks only for what a spec scale
 * says (the rest keeps the layer path until the spec has it).
 *
 * @param options - The plot options.
 * @returns True when the spec draws them.
 */
export function plainPlot(options: PlotOptions): boolean {
  return plainAxis(options.x) && plainAxis(options.y) && plainAxis(options.y2)
}
