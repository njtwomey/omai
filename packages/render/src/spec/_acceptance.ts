/**
 * The three acceptance figures of the render review rebuilt on the figure spec, from toy runs (internal: the reference
 * pictures of `references.test.ts` and the prototype's probes read them). 01: a loss curve with a band over five seeds
 * following a playhead; 03: a decision boundary over points as a session of logistic regression steps; 07: small
 * multiples of six runs on shared axes with one playhead. Each is a `FigureClock` over its run, held still. Stage 2
 * adds 04: a tree growing one node per step beside a chart of its size (a chart and a scene in one figure); 06: a
 * gridworld episode played back beside its return; 08: a synchronised pair, two figures drawn from one link state.
 */

import { key, normal } from 'omai-engine/random'
import { type Scene, type SceneNode, structure } from 'omai-engine/scene'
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
import { fromAscii } from 'omai-engine/worlds'
import { figure, squarePlot } from '../figure/figure.ts'
import type { LinkState } from '../figure/linking.ts'
import { worldView } from '../gym/worlds.ts'
import { diagram } from '../structures/diagram.ts'
import { type FigureClock, figureClock, holdStill, seriesUpTo, sessionClock } from './clock.ts'
import { withLinks } from './links.ts'
import { bandMark, type FigureSpec, fieldMark, figureSpec, lineMark, pointMark, ruleMark } from './spec.ts'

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
  const fig = figure({ width: 640, aspect: 1.6, mode: 'light' })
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
  const fig = squarePlot(figure({ width: 480, mode: 'light' }))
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
  const fig = figure({ width: 860, height: 480, mode: 'light' })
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

// The nodes of a scene kept by id (a node without an id stays; groups keep what they hold).
function keepNodes(nodes: readonly SceneNode[], keep: (id: string) => boolean): SceneNode[] {
  return nodes.flatMap((n): SceneNode[] => {
    if (n.id !== undefined && !keep(n.id)) return []
    return n.kind === 'group' ? [{ ...n, children: keepNodes(n.children, keep) }] : [n]
  })
}

/**
 * 04: a binary tree growing one node per step (node `k` joins at step `k`), drawn once in full so the layout never
 * moves, with the nodes not yet grown left out; beside it a chart of the tree's size with the playhead.
 *
 * @returns The clock, steps 0 to 14.
 */
export function treeClock(): FigureClock {
  const n = 15
  const ids = toFlat(arange(n)).map((k) => `n${k}`)
  const s = structure(
    'tree',
    ids.map((id, k) => ({ id, label: String(k), role: 'block' })),
    ids.slice(1).map((id, k) => ({ from: `n${Math.floor(k / 2)}`, to: id })),
  )
  const full = diagram(s, { layout: 'tree' })
  const grown = (t: number): Scene => ({
    ...full,
    children: keepNodes(full.children, (id) =>
      id.startsWith('edge:') ? Number(id.slice(5)) < t : !id.startsWith('n') || Number(id.slice(1)) <= t,
    ),
  })
  const steps = toFlat(arange(n))
  return figureClock(n - 1, (t) =>
    figureSpec({
      figure: figure({ width: 760, height: 340, mode: 'light' }),
      title: `A tree growing, step ${t}`,
      scales: {
        step: { kind: 'linear', domain: [0, n - 1], label: 'step' },
        y: { kind: 'linear', domain: [0, n], label: 'nodes' },
      },
      panels: [
        {
          id: 'size',
          x: 'step',
          title: 'Nodes',
          marks: [
            lineMark({ x: steps.slice(0, t + 1), y: steps.slice(0, t + 1).map((k) => k + 1), markers: true }),
            ruleMark({ x: t, dash: 'dashed', colour: 'muted' }),
          ],
        },
      ],
      scenes: [{ id: 'tree', col: 1, scene: grown(t), title: 'Tree' }],
    }),
  )
}

/**
 * 06: a gridworld episode played back: the agent's walk to the goal drawn on the world step by step, beside the return
 * so far (minus one a step, ten at the goal).
 *
 * @returns The clock, one step per move.
 */
export function gridClock(): FigureClock {
  const w = fromAscii(['S..#.', '.#...', '...#.', '#...G'])
  const path = [0, 1, 2, 7, 8, 9, 14, 19]
  const reward = path.map((_, k): number => (k === 0 ? 0 : k === path.length - 1 ? 10 : -1))
  const returns = reward.map((_, k) => reward.slice(0, k + 1).reduce((a, b) => a + b, 0))
  return figureClock(path.length - 1, (t) =>
    figureSpec({
      figure: figure({ width: 760, height: 320, mode: 'light' }),
      title: `A gridworld episode, step ${t}`,
      scales: {
        step: { kind: 'linear', domain: [0, path.length - 1], label: 'step' },
        y: { kind: 'linear', domain: [-8, 4], label: 'return' },
      },
      panels: [
        {
          id: 'return',
          x: 'step',
          title: 'Return',
          marks: [
            lineMark({ x: toFlat(arange(t + 1)), y: returns.slice(0, t + 1), markers: true }),
            ruleMark({ x: t, dash: 'dashed', colour: 'muted' }),
          ],
        },
      ],
      scenes: [
        {
          id: 'world',
          col: 1,
          title: 'World',
          scene: worldView(w, { agent: path[t] ?? 0, path: path.slice(0, t + 1) }),
        },
      ],
    }),
  )
}

/**
 * 08: a synchronised pair: a loss curve and a scatter of accuracy against step, two figures on one `step` scale, both
 * drawn from one link state, so the pointer, the hovered step and the brush show in each.
 *
 * @param state - The shared link state.
 * @returns The two specs, left and right.
 */
export function pairSpecs(state: LinkState): readonly [FigureSpec, FigureSpec] {
  const steps = toFlat(arange(30))
  const ids = steps.map((s) => s)
  const loss = steps.map((s) => Math.exp(-s / 8) + 0.05 * Math.sin(s))
  const accuracy = steps.map((s) => 1 - 0.5 * Math.exp(-s / 6) - 0.03 * Math.cos(1.7 * s))
  const one = (title: string, y: readonly number[], label: string, points: boolean): FigureSpec =>
    figureSpec({
      figure: figure({ width: 380, height: 260, mode: 'light' }),
      title,
      scales: { step: { kind: 'linear', domain: [0, 29], label: 'step' }, y: { kind: 'linear', label } },
      panels: [
        {
          id: 'p',
          x: 'step',
          marks: [points ? pointMark({ x: steps, y, ids, size: 6 }) : lineMark({ x: steps, y, ids, markers: false })],
        },
      ],
    })
  return [
    withLinks(one('Loss', loss, 'loss', false), state),
    withLinks(one('Accuracy', accuracy, 'accuracy', true), state),
  ]
}
