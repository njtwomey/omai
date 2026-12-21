/**
 * Example "Weighing samples against the evidence": likelihood weighting (`likelihoodWeightingAlgorithm`) in a textbook
 * Bayesian network, one sample a step. The last variable of the network is observed in its last state; each sample
 * draws the others forward from their parents and is weighted by the probability of the evidence given its parents.
 * Left, the network with the observed variable marked; middle, the probability of each other variable's last state
 * given the evidence, exact (variable elimination) and estimated from the samples drawn so far; right, the largest error
 * of the estimates and the effective sample size as samples arrive. The network is chosen from the library's table of
 * textbook networks.
 */
import { bayesNetSamples } from 'omai-engine/datasets'
import {
  factorValues,
  likelihoodWeightingAlgorithm,
  textbookNetworks,
  toStructure,
  variableElimination,
} from 'omai-engine/pgm'
import { exp, item, max, sub, sum, toFlat } from 'omai-engine/tensor'
import { iterate, policies, recorder, runAlgorithm } from 'omai-engine/trace'
import { barChart, cartesian, lines } from 'omai-render/charts'
import { diagram } from 'omai-render/structures'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Live, Outcome, Values } from '../../_shared/contract.ts'
import { Figure, Panel, panelFigure } from '../../_shared/figure.tsx'
import { optionsOf, valuesOf } from '../../_shared/options.ts'

export const meta: ExampleModule['meta'] = {
  title: 'Weighing samples against the evidence',
  summary:
    'Likelihood weighting in a textbook Bayesian network: the estimates closing in on the exact posterior as samples arrive.',
  readme: false,
  task: 'inference',
  alt: 'A Bayesian network with one variable observed, the posterior of the others exact and estimated by likelihood weighting, and the largest error falling as samples arrive',
}

/** The samples drawn, and how often the estimates are read. */
const SAMPLES = 2000
const EVERY = 50

interface Reading {
  readonly samples: number
  readonly estimate: number[]
  /** The effective sample size as a share of the samples. */
  readonly effective: number
}

interface Result {
  readonly network: string
  /** The variables queried, the observed one and its state. */
  readonly query: string[]
  readonly observed: string
  readonly state: string
  /** P(each queried variable is in its last state | evidence), exact. */
  readonly exact: number[]
  readonly readings: readonly Reading[]
}

/** The network, from the library's table of textbook networks (the choice the dataset of their samples offers). */
export const options: ExampleModule['options'] = optionsOf(bayesNetSamples.knobs, ['network'], { network: 'sprinkler' })

/** The network, the evidence, the exact posterior and the sampler. */
function problem(values: Values) {
  const chosen = valuesOf(options as NonNullable<typeof options>, values)
  const network = chosen['network'] as string
  const bn = textbookNetworks.make({ kind: network })
  // The last variable (a leaf: the nodes are in topological order) is observed in its last state.
  const leaf = bn.nodes.at(-1)
  if (leaf === undefined) throw new Error('likelihood weighting: an empty network')
  const state = leaf.states.at(-1) ?? ''
  const evidence = { [leaf.name]: state }
  const others = bn.nodes.slice(0, -1)
  const query = others.map((n) => n.name)
  const exact = others.map((n) => factorValues(variableElimination(bn, [n.name], { evidence }).posterior).at(-1) ?? 0)
  /** The weighted share of samples in each queried variable's last state, and the effective sample size. */
  const read = (s: { samples: readonly Record<string, number>[]; logWeights: readonly number[] }): Reading => {
    const top = item(max(s.logWeights))
    const w = toFlat(exp(sub(s.logWeights, top)))
    const total = item(sum(w))
    const estimate = others.map((n) => {
      const last = n.states.length - 1
      return w.reduce((a, wi, i) => a + (s.samples[i]?.[n.name] === last ? wi : 0), 0) / total
    })
    const squares = w.reduce((a, wi) => a + wi * wi, 0)
    return { samples: s.samples.length, estimate, effective: (total * total) / squares / s.samples.length }
  }
  const fixed = { network, query, observed: leaf.name, state, exact }
  return { bn, fixed, read, algorithm: likelihoodWeightingAlgorithm(bn, SAMPLES, evidence) }
}

export function run(values: Values = {}): Outcome<Result> {
  const { fixed, read, algorithm } = problem(values)
  // Each state is read as it is yielded: the sampler adds to its lists in place.
  const readings = Array.from(iterate(algorithm, { seed: 0, maxSteps: SAMPLES }), ({ t, state, status }) =>
    status !== undefined || (t > 0 && t % EVERY === 0) ? read(state as never) : undefined,
  ).filter((r): r is Reading => r !== undefined)
  const tape = recorder()
  runAlgorithm(algorithm, { seed: 0, maxSteps: SAMPLES, tracer: tape, policy: policies.teaching })
  const last = readings.at(-1)
  const worst = Math.max(...(last?.estimate.map((e, i) => Math.abs(e - (fixed.exact[i] ?? 0))) ?? []))
  const notes = [
    `${fixed.network}, ${fixed.observed} = ${fixed.state}: largest error ${worst.toFixed(4)} after ${last?.samples} samples, effective sample size ${((last?.effective ?? 0) * 100).toFixed(1)}%`,
  ]
  return { result: { ...fixed, readings }, tapes: { run: tape.run() }, notes }
}

/** Drawn live, as it is watched: each step is `EVERY` more samples of the same sampler. */
export function live(values: Values = {}): Live<Result> {
  const { fixed, read, algorithm } = problem(values)
  const states = iterate(algorithm, { seed: 0, maxSteps: SAMPLES })
  const readings: Reading[] = []
  return {
    step: () => {
      for (;;) {
        const next = states.next()
        if (next.done === true) return false
        const { t, state, status } = next.value
        if (status !== undefined || (t > 0 && t % EVERY === 0)) {
          readings.push(read(state as never))
          return status === undefined
        }
      }
    },
    result: () => ({ ...fixed, readings }),
  }
}

/** Played in the browser: one frame per `EVERY` samples. */
export const frames = (result: Result): number => result.readings.length - 1

export function View({ result, at, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const last = result.readings.length - 1
  const i = at === undefined ? last : Math.min(at, last)
  const now = result.readings[i]
  const bn = textbookNetworks.make({ kind: result.network })
  const shown = result.readings.slice(0, i + 1)
  const errors = shown.map((r) => Math.max(...r.estimate.map((e, j) => Math.abs(e - (result.exact[j] ?? 0)))))
  const bars = barChart(
    result.query,
    [
      { name: 'exact', values: result.exact },
      { name: `from ${now?.samples ?? 0} samples`, values: now?.estimate ?? result.exact.map(() => 0) },
    ],
    {
      mode,
      figure: panelFigure(360, 330, mode),
      y: { label: `P(last state | ${result.observed} = ${result.state})`, limits: [0, 1] },
    },
  )
  const curve = cartesian(
    [
      lines(
        [
          { x: shown.map((r) => r.samples), y: errors, name: 'largest error', width: 2 },
          { x: shown.map((r) => r.samples), y: shown.map((r) => r.effective), name: 'effective share', width: 2 },
        ],
        { mode },
      ),
    ],
    {
      mode,
      figure: panelFigure(330, 330, mode),
      x: { label: 'samples', limits: [0, SAMPLES] },
      y: { label: 'error, share', limits: [0, 1] },
    },
  )
  const graph = diagram(toStructure(bn, [result.observed]), { layout: 'layered' })
  return (
    <Figure width={980} height={360} title={meta.alt} mode={mode}>
      <Panel x={0} width={260} height={330} title={`the ${result.network} network`} still={graph} />
      <Panel x={270} width={360} height={330} title="the posterior" still={bars} />
      <Panel x={650} width={330} height={330} title="as samples arrive" still={curve} />
    </Figure>
  )
}
