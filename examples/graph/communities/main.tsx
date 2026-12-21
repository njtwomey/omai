/**
 * Example "Communities spreading through a graph": asynchronous label propagation (`labelPropagationAlgorithm`) on a
 * stochastic block model with planted communities. Every node starts with a label of its own; each step sweeps the
 * nodes in a random order and gives each the label most common among its neighbours, until a sweep changes nothing.
 * Left, the graph (laid out by force) coloured by the labels at the step shown; right, how well the labels match the
 * planted communities (adjusted Rand index) and the share of nodes that changed label in each sweep. The controls are the
 * sweeps allowed, from the algorithm's option space (`labelPropagationKnobs`; its other option, weighted votes, does
 * nothing on this unweighted graph), and, since label propagation has no other parameter, how much likelier edges are
 * inside a community than across, from the block model's knobs.
 */
import { generate } from 'omai-engine/data'
import { contextualSbm } from 'omai-engine/datasets'
import { graph, labelPropagationAlgorithm, labelPropagationKnobs } from 'omai-engine/graph'
import { adjustedRandScore } from 'omai-engine/metrics'
import { key } from 'omai-engine/random'
import { dict } from 'omai-engine/space'
import { toArray, toFlat } from 'omai-engine/tensor'
import { iterate, policies, recorder, runAlgorithm } from 'omai-engine/trace'
import { cartesian, lines, points, segments } from 'omai-render/charts'
import { forceLayout } from 'omai-render/layout'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Live, Outcome, Values } from '../../_shared/contract.ts'
import { Figure, Panel, panelFigure } from '../../_shared/figure.tsx'
import { optionsOf, valuesOf } from '../../_shared/options.ts'

export const meta: ExampleModule['meta'] = {
  title: 'Communities spreading through a graph',
  summary: 'Label propagation on a planted block model: the labels spreading sweep by sweep, and how well they match.',
  readme: false,
  task: 'clustering',
  alt: 'A graph of planted communities coloured by the labels label propagation gives it, and the adjusted Rand index against the planted communities rising over the sweeps',
}

/** The nodes, communities and average degree of the graph, and the most communities drawn in colour (the rest grey). */
const NODES = 150
const BLOCKS = 3
const DEGREE = 10
const COLOURED = 8

interface Sweep {
  /** The community of each node, numbered by size (0 the largest). */
  readonly community: number[]
  readonly found: number
  readonly ari: number
  /** The share of nodes that changed label in the sweep. */
  readonly changed: number
}

interface Result {
  readonly position: (readonly [number, number])[]
  readonly edges: (readonly [number, number])[]
  readonly sweeps: readonly Sweep[]
}

/** The sweeps allowed, from the algorithm's option space, and the strength of the signal, from the block model's. */
export const options: ExampleModule['options'] = optionsOf(
  dict({ ...labelPropagationKnobs.spaces, ...contextualSbm.knobs.spaces }),
  ['maxIterations', 'lambda'],
  { maxIterations: 50, lambda: 8 },
)

/** The graph, its layout and the algorithm on it. */
function problem(values: Values) {
  const chosen = valuesOf(options as NonNullable<typeof options>, values)
  const knobs = {
    nodes: NODES,
    blocks: BLOCKS,
    lambda: chosen['lambda'] as number,
    degree: DEGREE,
    features: 0,
  }
  const { data } = generate(contextualSbm, { knobs, key: key(5) })
  const record = data.graphs[0]
  if (record === undefined) throw new Error('communities: the block model gave no graph')
  const edges = toArray(record.edges) as [number, number][]
  const planted = record.nodeLabels === undefined ? [] : Array.from(toFlat(record.nodeLabels))
  const g = graph(edges, { nodes: NODES })
  // A force-directed layout of the same graph, for drawing.
  const ids = planted.map((_, i) => String(i))
  const layout = forceLayout(
    {
      nodes: ids.map((id) => ({ id, width: 6, height: 6 })),
      edges: edges.map(([a, b]) => ({ from: String(a), to: String(b) })),
    },
    { seed: 1, length: 30 },
  )
  const position = ids.map((id) => [layout.nodes[id]?.x ?? 0, -(layout.nodes[id]?.y ?? 0)] as const)
  /** The labels of a state as communities numbered by size, how many, and the match with the planted ones. */
  const read = (labels: Int32Array, changed: number): Sweep => {
    const sizes = new Map<number, number>()
    for (const l of labels) sizes.set(l, (sizes.get(l) ?? 0) + 1)
    const bySize = [...sizes.entries()].sort((a, b) => b[1] - a[1]).map(([l]) => l)
    const community = Array.from(labels, (l) => bySize.indexOf(l))
    const ari = adjustedRandScore(planted, Array.from(labels)).estimate.value
    return { community, found: sizes.size, ari, changed: changed / NODES }
  }
  return { position, edges, algorithm: labelPropagationAlgorithm(g), sweeps: chosen['maxIterations'] as number, read }
}

export function run(values: Values = {}): Outcome<Result> {
  const { position, edges, algorithm, sweeps: most, read } = problem(values)
  const sweeps = Array.from(iterate(algorithm, { seed: 0, maxSteps: most }), ({ state }) =>
    read(state.labels, state.changed),
  )
  const tape = recorder()
  runAlgorithm(algorithm, { seed: 0, maxSteps: most, tracer: tape, policy: policies.teaching })
  const last = sweeps.at(-1)
  const notes = [`${sweeps.length - 1} sweeps; ${last?.found} communities, adjusted Rand index ${last?.ari.toFixed(3)}`]
  return { result: { position, edges, sweeps }, tapes: { run: tape.run() }, notes }
}

/** Run live, as it is watched: each step is one sweep of the same algorithm. */
export function live(values: Values = {}): Live<Result> {
  const { position, edges, algorithm, sweeps: most, read } = problem(values)
  const states = iterate(algorithm, { seed: 0, maxSteps: most })
  const sweeps: Sweep[] = []
  const step = (): boolean => {
    const next = states.next()
    if (next.done === true) return false
    sweeps.push(read(next.value.state.labels, next.value.state.changed))
    return next.value.status === undefined
  }
  step() // every node on its own, so there is always something to draw
  return { step, result: () => ({ position, edges, sweeps }) }
}

/** Played in the browser: one frame per sweep. */
export const frames = (result: Result): number => result.sweeps.length - 1

export function View({ result, at, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const last = result.sweeps.length - 1
  const i = at === undefined ? last : Math.min(at, last)
  const now = result.sweeps[i]
  if (now === undefined) throw new Error('communities: no sweep to draw')
  const where = (v: number) => result.position[v] ?? ([0, 0] as const)
  const links = segments(
    result.edges.map(([a, b]) => ({ from: where(a), to: where(b) })),
    { mode, name: 'edge', colour: 'grid', width: 0.6 },
  )
  // The largest communities in colour, the rest grey.
  const groups = now.community.map((c) => (c < COLOURED ? `community ${c + 1}` : 'smaller'))
  const nodes = points([{ x: result.position.map((p) => [p[0], p[1]]), groups, size: 6 }], { mode })
  const picture = cartesian([links, nodes], {
    mode,
    figure: panelFigure(480, 400, mode),
    x: { show: false, splitLine: false },
    y: { show: false, splitLine: false },
    aspect: 'equal',
    legend: false,
  })
  const shown = result.sweeps.slice(0, i + 1)
  const steps = shown.map((_, j) => j)
  const curve = cartesian(
    [
      lines(
        [
          { x: steps, y: shown.map((s) => s.ari), name: 'adjusted Rand index', width: 2, markers: true },
          { x: steps, y: shown.map((s) => s.changed), name: 'nodes that changed', width: 2, markers: true },
        ],
        { mode },
      ),
    ],
    {
      mode,
      figure: panelFigure(480, 400, mode),
      x: { label: 'sweep', limits: [0, Math.max(1, last)] },
      y: { label: 'share', limits: [0, 1] },
    },
  )
  return (
    <Figure width={980} height={430} title={meta.alt} mode={mode}>
      <Panel x={0} width={480} height={400} title={`sweep ${i}: ${now.found} communities`} still={picture} />
      <Panel x={500} width={480} height={400} title="against the planted communities" still={curve} />
    </Figure>
  )
}
