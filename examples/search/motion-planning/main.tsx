/**
 * Example "RRT* shortens its path as samples arrive": rapidly exploring random trees on a map with
 * one gap in a wall, where the shortest path is known from the geometry.
 *
 * The map is `motionMaps.gap()`: a wall across the middle with a gap of 12 units, the start on the
 * left and the goal on the right. The shortest path for a point robot goes straight to the near
 * corner of the gap, along its edge and straight to the goal, and its length is computed from those
 * four points. RRT stops when its tree first reaches the goal; RRT* goes on drawing samples, gives
 * each new node its best parent and rewires the nodes near it, so its path shortens towards the
 * optimum. Both are run as algorithms with a recorder, one sample a step; the tape gives the best
 * path length at every step (from the step the goal is reached) and the rewiring messages. Theta*
 * on a lattice of the same map (any-angle search) and A* on the same lattice are the references
 * from the grid planners.
 */
import { key } from 'omai-engine/random'
import type { Scene } from 'omai-engine/scene'
import {
  aStarSearch,
  motionGrid,
  motionMaps,
  motionScene,
  routeLength,
  rrtAlgorithm,
  rrtStarAlgorithm,
  thetaStarSearch,
} from 'omai-engine/search'
import { messages, policies, recorder, runAlgorithm } from 'omai-engine/trace'
import { cartesian, lines, points } from 'omai-render/charts'
import { figure } from 'omai-render/figure'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Outcome } from '../../_shared/contract.ts'
import { Figure, Panel } from '../../_shared/figure.tsx'

export const meta: ExampleModule['meta'] = {
  title: 'RRT* shortens its path as samples arrive',
  summary: 'RRT and RRT* on a wall with a gap: the tree, the best path length by sample, and the known optimum.',
  readme: false,
  alt: 'The tree RRT* grew on a map with a wall and a gap, with its path; the length of the best path by sample for three runs of RRT* and for RRT, against the shortest path; and the nodes rewired by sample',
}

const SAMPLES = 2000
const SEEDS = [0, 1, 2]

interface Result {
  readonly scene: Scene
  /** The best path length by step, one curve per RRT* run. */
  readonly costs: readonly { readonly steps: number[]; readonly values: number[] }[]
  /** Where RRT stopped: its step and path length, one per run. */
  readonly rrt: readonly { readonly step: number; readonly cost: number }[]
  /** The nodes rewired so far, by step, for the first run. */
  readonly rewired: { readonly steps: number[]; readonly values: number[] }
  readonly optimum: number
  readonly theta: number
  readonly grid: number
}

export function run(): Outcome<Result> {
  const map = motionMaps.gap()
  // the shortest path: to the near corner of the gap, along its edge, and on to the goal
  const optimum = routeLength([map.start, [47, 70], [53, 70], map.goal])
  const lattice = motionGrid(map, { spacing: 2 })
  const theta = thetaStarSearch(lattice).cost
  const grid = aStarSearch(lattice).cost

  // the tape keeps two kinds of message: a path found or shortened, and the nodes rewired
  const policy = { ...policies.minimal, metrics: false, messages: ['solution', 'rewire'] }
  const runs = SEEDS.map((seed) => {
    const tape = recorder()
    runAlgorithm(rrtStarAlgorithm(map, { maxSamples: SAMPLES }), {
      maxSteps: SAMPLES + 1,
      key: key(seed),
      tracer: tape,
      policy,
    })
    return tape.run()
  })
  // the best path length by step, from the messages of each path found, held to the last step
  const costs = runs.map((r) => {
    const found = messages(r, 'solution')
    const values = found.map((m) => (m.payload as { cost: number }).cost)
    return { steps: [...found.map((m) => m.step), SAMPLES], values: [...values, values.at(-1) ?? Number.NaN] }
  })
  // the first run again, kept whole: its final tree and path are drawn
  const first = runAlgorithm(rrtStarAlgorithm(map, { maxSamples: SAMPLES }), { maxSteps: SAMPLES + 1, key: key(0) })
  const rrt = SEEDS.map((seed) => {
    const plain = runAlgorithm(rrtAlgorithm(map, { maxSamples: SAMPLES }), { maxSteps: SAMPLES + 1, key: key(seed) })
    return { step: plain.steps, cost: plain.state.cost, status: plain.status }
  })
  // the rewirings of the first run, read off the tape, counted up by step
  const tape = runs[0]
  if (tape === undefined) throw new Error('motion-planning: no run')
  const rewirings = messages(tape, 'rewire')
  let total = 0
  const rewired = {
    steps: rewirings.map((m) => m.step),
    values: rewirings.map((m) => {
      total += ((m.payload as { nodes?: unknown[] }).nodes ?? []).length
      return total
    }),
  }
  const fmt = (v: number): string => v.toFixed(2)
  const finals = costs.map((c) => fmt(c.values.at(-1) ?? Number.NaN))
  const notes = [
    `shortest path ${fmt(optimum)}; Theta* on a lattice of spacing 2 ${fmt(theta)}, A* on it ${fmt(grid)}`,
    `RRT stopped at the goal after ${rrt.map((r) => r.step).join(', ')} samples (${rrt[0]?.status}), ` +
      `paths ${rrt.map((r) => fmt(r.cost)).join(', ')}`,
    `RRT* first reached the goal at steps ${costs.map((c) => c.steps[0]).join(', ')}; ` +
      `after ${SAMPLES} samples (${first.status}) its paths are ${finals.join(', ')}, ` +
      `at most ${fmt(Math.max(...costs.map((c) => (c.values.at(-1) ?? 0) / optimum - 1)) * 100)}% above the optimum`,
    `first run: ${first.state.tree.points.length} nodes, ${first.state.collisions} samples refused, ` +
      `${total} rewirings`,
  ]
  const scene = motionScene(map, { tree: first.state.tree, path: first.state.path }, { scale: 3.4, title: 'RRT* tree' })
  return {
    result: { scene, costs, rrt: rrt.map(({ step, cost }) => ({ step, cost })), rewired, optimum, theta, grid },
    tapes: { rrtStar: tape },
    notes,
  }
}

/** A panel's figure, 340 high, with room on the left for the tick labels. */
function frame(width: number, mode: Mode) {
  return figure({ width, height: 340, mode, padding: { top: 30, right: 14, bottom: 46, left: 56 } })
}

export function View({ result, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const level = (y: number, name: string, colour: string, dash: 'dashed' | 'dotted') => ({
    x: [0, SAMPLES],
    y: [y, y],
    name,
    colour,
    dash,
  })
  const runs = result.costs.map((c, i) => ({ x: c.steps, y: c.values, name: `RRT* seed ${i}`, width: 2 }))
  const tops = [...result.rrt.map((r) => r.cost), ...result.costs.map((c) => c.values[0] ?? 0)]
  const cost = cartesian(
    [
      lines(
        [...runs, level(result.optimum, 'shortest', 'fg', 'dashed'), level(result.theta, 'Theta*', 'muted', 'dotted')],
        { mode },
      ),
      points([{ x: result.rrt.map((r) => r.step), y: result.rrt.map((r) => r.cost), name: 'RRT stops', size: 9 }], {
        mode,
      }),
    ],
    {
      mode,
      figure: frame(380, mode),
      x: { label: 'samples drawn' },
      y: { label: 'length of the best path', limits: [85, Math.ceil(Math.max(...tops) / 5) * 5 + 5] },
      legend: true,
    },
  )
  const rewired = cartesian(
    [lines([{ x: result.rewired.steps, y: result.rewired.values, name: 'rewired', width: 2 }], { mode })],
    {
      mode,
      figure: frame(300, mode),
      x: { label: 'samples drawn', limits: [0, SAMPLES] },
      y: { label: 'nodes rewired so far' },
      legend: false,
    },
  )
  return (
    <Figure width={1040} height={370} title={meta.alt} mode={mode}>
      <Panel x={0} width={360} height={340} title="RRT* after 2000 samples (seed 0)" still={result.scene} />
      <Panel x={360} width={380} height={340} title="the best path, by sample" still={cost} />
      <Panel x={740} width={300} height={340} title="rewiring, by sample (seed 0)" still={rewired} />
    </Figure>
  )
}
