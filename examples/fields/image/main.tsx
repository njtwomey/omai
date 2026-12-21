/**
 * Example "A picture stored in a network": a neural field (a small network from a coordinate to a colour) fitted to a
 * 24 by 24 procedural picture by `fitFieldMethod`, the library's field fit as a session. The coordinate encoding and the
 * learning rate are the method's own options. Left, the picture; middle, the field decoded on the same grid (the
 * session's `field/render` probe) at the step shown; right, the peak signal-to-noise ratio over the steps.
 */
import { generate } from 'omai-engine/data'
import { fieldImage } from 'omai-engine/datasets'
import { type FieldGrid, fitFieldMethod } from 'omai-engine/fields'
import { key } from 'omai-engine/random'
import type { SpaceValue } from 'omai-engine/space'
import { asTensor, clip, reshape, toArray } from 'omai-engine/tensor'
import { Log, metricSeries, session } from 'omai-engine/trace'
import { cartesian, image, lines } from 'omai-render/charts'
import { figure } from 'omai-render/figure'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Live, Outcome, Values } from '../../_shared/contract.ts'
import { Figure, Panel, panelFigure } from '../../_shared/figure.tsx'
import { optionsOf, valuesOf } from '../../_shared/options.ts'

export const meta: ExampleModule['meta'] = {
  title: 'A picture stored in a network',
  summary:
    'A neural field fitted to a small picture: the picture, the field decoded at each stage of the fit, and its PSNR.',
  readme: false,
  task: 'regression',
  alt: 'A 24 by 24 picture, the neural field fitted to it decoded on the same grid, and the peak signal-to-noise ratio rising over the steps',
}

/** The picture's side, the steps of the fit and how often a picture of the field is kept. */
const SIDE = 24
const STEPS = 400
const EVERY = 20

interface Result {
  /** The picture, as `[side, side, 3]` colours in [0, 1]. */
  readonly target: number[][][]
  /** The field decoded on the picture's grid every `EVERY` steps (the first before any step). */
  readonly renders: readonly number[][][][]
  readonly steps: number[]
  readonly psnr: number[]
}

/** The encoding of the coordinates and the learning rate, from the method's own option table. */
export const options: ExampleModule['options'] = optionsOf(fitFieldMethod.config, ['encoding', 'learningRate'], {
  encoding: 'frequency',
  learningRate: 0.01,
})

/** The session of the fit, recording the PSNR at every step. */
function open(values: Values) {
  const chosen = valuesOf(options as NonNullable<typeof options>, values)
  return session(fitFieldMethod, {
    config: {
      signal: 'image',
      resolution: SIDE,
      width: 32,
      depth: 2,
      encoding: chosen['encoding'] as SpaceValue,
      learningRate: chosen['learningRate'] as number,
      probeResolution: SIDE,
    },
    logs: { 'field/psnr': Log() },
    key: key(0),
  })
}

/** A decoded field as rows of colours, clipped to [0, 1]. */
function picture(grid: FieldGrid): number[][][] {
  return toArray(clip(reshape(grid.values, [grid.resolution, grid.resolution, grid.channels]), 0, 1)) as number[][][]
}

/** The picture the field is fitted to. */
function target(): number[][][] {
  const { data } = generate(fieldImage, { knobs: { side: SIDE }, key: key(0) })
  return toArray(clip(reshape(asTensor(data.y), [SIDE, SIDE, 3]), 0, 1)) as number[][][]
}

export function run(values: Values = {}): Outcome<Result> {
  const fit = open(values)
  const renders = [picture(fit.probe(0, 'field/render') as unknown as FieldGrid)]
  while (fit.t < STEPS) {
    fit.advance({ steps: EVERY })
    renders.push(picture(fit.probe(fit.t, 'field/render') as unknown as FieldGrid))
  }
  const psnr = metricSeries(fit.run(), 'field/psnr')
  const notes = [
    `PSNR ${psnr.values[0]?.toFixed(1)} dB at the first step, ${psnr.values.at(-1)?.toFixed(1)} dB after ${fit.t}`,
  ]
  return { result: { target: target(), renders, steps: psnr.steps, psnr: psnr.values }, tapes: { session: fit }, notes }
}

/** Fitted live, as it is watched: each step is `EVERY` steps of the same session, then the field decoded again. */
export function live(values: Values = {}): Live<Result> {
  const fit = open(values)
  const renders = [picture(fit.probe(0, 'field/render') as unknown as FieldGrid)]
  const result = (): Result => {
    const psnr = metricSeries(fit.run(), 'field/psnr')
    return { target: target(), renders, steps: psnr.steps, psnr: psnr.values }
  }
  return {
    step: () => {
      fit.advance({ steps: EVERY })
      renders.push(picture(fit.probe(fit.t, 'field/render') as unknown as FieldGrid))
      return fit.t < STEPS
    },
    result,
  }
}

/** Played in the browser: one frame per kept picture of the field. */
export const frames = (result: Result): number => result.renders.length - 1

export function View({ result, at, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const last = result.renders.length - 1
  const i = at === undefined ? last : Math.min(at, last)
  const step = i * EVERY
  const square = panelFigure(300, 300, mode)
  const plain = { mode, figure: square, x: { show: false }, y: { show: false }, aspect: 'equal' as const }
  const shown = result.steps.map((s, j) => [s, result.psnr[j] ?? Number.NaN] as const).filter(([s]) => s <= step)
  const curve = cartesian(
    [lines([{ x: shown.map((p) => p[0]), y: shown.map((p) => p[1]), name: 'PSNR', width: 2 }], { mode })],
    {
      mode,
      figure: figure({ width: 360, height: 300, mode }),
      x: { label: 'step', limits: [0, STEPS] },
      y: { label: 'PSNR (dB)' },
      legend: false,
    },
  )
  return (
    <Figure width={980} height={330} title={meta.alt} mode={mode}>
      <Panel x={0} width={300} height={300} title="the picture" still={cartesian([image(result.target)], plain)} />
      <Panel
        x={310}
        width={300}
        height={300}
        title={`the field after ${step} steps`}
        still={cartesian([image(result.renders[i] ?? result.target)], plain)}
      />
      <Panel x={620} width={360} height={300} title="how close it is" still={curve} />
    </Figure>
  )
}
