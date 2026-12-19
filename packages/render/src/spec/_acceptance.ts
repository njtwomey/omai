/**
 * The three acceptance figures of the render review rebuilt on the figure spec, from toy runs (internal: the reference
 * pictures of `references.test.ts` and the prototype's probes read them). 01: a loss curve with a band over five seeds
 * following a playhead; 03: a decision boundary over points as a session of logistic regression steps; 07: small
 * multiples of six runs on shared axes with one playhead. Each is a `FigureClock` over its run, held still.
 */

import { key, normal } from 'omai-engine/random'
import { dict, real } from 'omai-engine/space'
import {
  add,
  arange,
  clip,
  concat,
  exp,
  full,
  linspace,
  log,
  matmul,
  mean,
  meshgrid,
  mul,
  reshape,
  sigmoid,
  sin,
  sliceAxis,
  stack,
  std,
  sub,
  type Tensor,
  tensor,
  toFlat,
  transpose,
} from 'omai-engine/tensor'
import { defineMethod, Log, metricSeries, scalar, session, stateFromJson, stateToJson } from 'omai-engine/trace'
import { figure, squarePlot } from '../figure/figure.ts'
import { type FigureClock, figureClock, holdStill, seriesUpTo, sessionClock } from './clock.ts'
import { bandMark, fieldMark, figureSpec, lineMark, pointMark, ruleMark } from './spec.ts'

interface Walk {
  readonly k: number
  readonly w: number
}

// A noisy gradient descent on w^2 / 2: the loss falls and its seeds spread.
const descent = defineMethod<Walk, { rate: number }>({
  name: 'descent',
  config: dict({ rate: real(0.001, 1, { default: 0.05 }) }) as never,
  make: (c) => ({
    name: 'descent',
    config: c,
    init: () => ({ k: 0, w: 3 }),
    step: (s, ctx) => {
      const z = toFlat(normal(ctx.key, [1]))[0] ?? 0
      const w = s.w - c.rate * (s.w + 0.8 * z)
      ctx.log('loss', 0.5 * w * w)
      return { k: s.k + 1, w }
    },
    done: (s) => (s.k >= 100 ? 'completed' : undefined),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as Walk,
  }),
  contract: { loss: scalar({ description: 'loss' }) },
  defaults: { loss: Log() },
})

/**
 * Figure 01: the mean loss of five seeds with a band of one standard deviation, drawn up to step t, with a playhead
 * across the whole plot; the axes hold the whole run.
 *
 * @returns The clock.
 */
export function lossClock(): FigureClock {
  const runs = [0, 1, 2, 3, 4].map((seed) =>
    metricSeries(session(descent, { seed, mode: 'eager', steps: 100 }).run(), 'loss'),
  )
  const steps = runs[0]?.steps ?? []
  const values = stack(runs.map((r) => tensor([...r.values])))
  const m = toFlat(mean(values, 0))
  const sd = toFlat(std(values, 0))
  const lower = toFlat(sub(tensor(m), tensor(sd)))
  const upper = toFlat(add(tensor(m), tensor(sd)))
  const fig = figure({ width: 640, aspect: 1.6 })
  const clock = figureClock(steps[steps.length - 1] ?? 0, (t) => {
    const cut = seriesUpTo({ steps, values: m }, t).steps.length
    const x = steps.slice(0, cut)
    return figureSpec({
      figure: fig,
      title: `loss at step ${t}`,
      scales: { x: { kind: 'linear', label: 'step' }, y: { kind: 'linear', label: 'loss', zero: true } },
      panels: [
        {
          id: 'loss',
          marks: [
            bandMark({ x, lower: lower.slice(0, cut), upper: upper.slice(0, cut), key: 'mean loss ± 1 sd' }),
            lineMark({ x, y: m.slice(0, cut), key: 'mean loss ± 1 sd' }),
            ruleMark({ x: t, colour: 'fg', dash: 'solid' }),
          ],
        },
      ],
    })
  })
  return holdStill(clock)
}

interface Logistic {
  readonly k: number
  readonly w: readonly number[]
}

/** The points of figure 03: two Gaussian clouds of 40, and their classes. */
function clouds(): { readonly x: Tensor; readonly y: Tensor } {
  const n = 40
  const z = normal(key(7), [2 * n, 2]) as Tensor
  const shift = concat([full([n, 2], -1), full([n, 2], 1)], 0)
  const x = add(mul(z, tensor([1, 0.8])), mul(shift, tensor([1.2, -0.6]))) as Tensor
  return { x, y: concat([full([n], 0), full([n], 1)], 0) as Tensor }
}

/**
 * Figure 03: a classifier's decision regions and boundary over the points, as a session of logistic regression takes
 * gradient steps; the field covers the plot, so the axes are the field's, unpadded.
 *
 * @returns The clock, over the session's 60 steps.
 */
export function decisionClock(): FigureClock {
  const data = clouds()
  const design = concat([data.x, full([80, 1], 1)], 1) as Tensor
  const logistic = defineMethod<Logistic, { rate: number }>({
    name: 'logistic',
    config: dict({ rate: real(0.001, 5, { default: 0.5 }) }) as never,
    make: (c) => ({
      name: 'logistic',
      config: c,
      init: () => ({ k: 0, w: [0, 0, -2] }),
      step: (s, ctx) => {
        const p = sigmoid(matmul(design, tensor([...s.w])))
        const g = toFlat(mean(mul(transpose(design), sub(p, data.y)), 1))
        const q = clip(p, 1e-12, 1 - 1e-12)
        const likelihood = add(mul(data.y, log(q)), mul(sub(1, data.y), log(sub(1, q))))
        ctx.log('loss', -(toFlat(mean(likelihood))[0] ?? 0))
        return { k: s.k + 1, w: s.w.map((v, j) => v - c.rate * (g[j] ?? 0)) }
      },
      done: (s) => (s.k >= 60 ? 'completed' : undefined),
      serialise: (s) => stateToJson(s),
      deserialise: (j) => stateFromJson(j) as Logistic,
    }),
    contract: { loss: scalar({ description: 'loss' }) },
    defaults: { loss: Log() },
  })
  const s = session(logistic, { seed: 0, mode: 'eager', steps: 60 })
  const axis = linspace(-4, 4, 40)
  const [gx, gy] = meshgrid([axis, axis]) as [Tensor, Tensor]
  const grid = concat([reshape(gx, [-1, 1]), reshape(gy, [-1, 1]), full([1600, 1], 1)], 1) as Tensor
  const xs = toFlat(sliceAxis(data.x, 1, 0, 1))
  const ys = toFlat(sliceAxis(data.x, 1, 1, 2))
  const classes = toFlat(data.y)
  const fig = squarePlot(figure({ width: 480 }))
  const clock = sessionClock(s, (v) => {
    const p1 = reshape(sigmoid(matmul(grid, tensor([...v.state().w]))), [40, 40]) as Tensor
    return figureSpec({
      figure: fig,
      title: `step ${v.t}`,
      scales: { colour: { kind: 'categorical', domain: [0, 1], names: { 0: 'class 0', 1: 'class 1' } } },
      panels: [
        {
          id: 'boundary',
          marks: [
            fieldMark({ x: [-4, 4], y: [-4, 4], classes: [sub(1, p1) as Tensor, p1] }),
            pointMark({ x: xs, y: ys, classes }),
          ],
        },
      ],
    })
  })
  return holdStill(clock, [0, 60])
}

/**
 * Figure 07: six runs as small multiples on one shared pair of scales (the inner tick labels hidden), each drawn up to
 * step t with the same playhead in every panel.
 *
 * @returns The clock, over 100 steps.
 */
export function multiplesClock(): FigureClock {
  const steps = arange(100)
  const curves = [0, 1, 2, 3, 4, 5].map((k) =>
    toFlat(add(exp(mul(steps, -1 / (10 + 8 * k))), mul(sin(add(steps, k)), 0.02))),
  )
  const x = toFlat(steps)
  const fig = figure({ width: 860, height: 480 })
  const clock = figureClock(99, (t) =>
    figureSpec({
      figure: fig,
      legend: false,
      scales: { x: { kind: 'linear', label: 'step' } },
      panels: curves.map((y, k) => ({
        id: `run${k}`,
        row: Math.floor(k / 3),
        col: k % 3,
        title: `lr ${(0.1 * (k + 1)).toFixed(1)}`,
        marks: [lineMark({ x: x.slice(0, t + 1), y: y.slice(0, t + 1), key: `run ${k}` }), ruleMark({ x: t })],
      })),
    }),
  )
  return holdStill(clock)
}
