/**
 * Example "Approving fairly, step by step": the exponentiated-gradient reduction (Agarwal et al. 2018; fairlearn's
 * `ExponentiatedGradient`) turns a decision tree into a randomised classifier that approves the two groups of a credit
 * dataset at nearly the same rate (demographic parity). Each step is one round of the game between the learner, which
 * fits a tree to reweighted rows, and the auditor, which raises the price of the gap between the groups. Left, the share
 * approved in each group by the unconstrained tree and by the mixture at the step shown; right, the mixture's error and
 * its largest gap over the rounds. The reduction's own options (`exponentiatedGradientKnobs`: the constraint and the
 * violation it allows) are the controls.
 */
import { generate } from 'omai-engine/data'
import { biasedCredit } from 'omai-engine/datasets'
import {
  type ExponentiatedGradientState,
  exponentiatedGradientAlgorithm,
  exponentiatedGradientKnobs,
  reductionConstraints,
} from 'omai-engine/fairness'
import { key } from 'omai-engine/random'
import { arange, matmul, take, tensor, toFlat } from 'omai-engine/tensor'
import { iterate, policies, recorder, runAlgorithm } from 'omai-engine/trace'
import { decisionTreeClassifier } from 'omai-engine/trees'
import { barChart, cartesian, lines } from 'omai-render/charts'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Live, Outcome, Values } from '../../_shared/contract.ts'
import { Figure, Panel, panelFigure } from '../../_shared/figure.tsx'
import { optionsOf, valuesOf } from '../../_shared/options.ts'

export const meta: ExampleModule['meta'] = {
  title: 'Approving fairly, step by step',
  summary:
    'Exponentiated gradient makes a tree approve two groups at nearly the same rate: the rates, the error and the gap.',
  readme: false,
  task: 'fairness',
  alt: 'The share of each group approved by an unconstrained tree and by the fair mixture, and the mixture’s error and largest gap between the groups over the rounds of the reduction',
}

/** The applicants, the bias in their recorded labels, the gap in qualification, and the rounds allowed. */
const APPLICANTS = 1000
const LABEL_BIAS = 0.25
const BASE_RATE_GAP = 0.4
const ROUNDS = 50

interface Round {
  /** The share approved in each group (majority, minority) by the mixture after this round. */
  readonly approved: readonly [number, number]
  readonly error: number
  readonly gap: number
}

interface Result {
  /** The share of recorded good outcomes and the unconstrained tree's share approved, in each group. */
  readonly recorded: readonly [number, number]
  readonly unconstrained: readonly [number, number]
  readonly rounds: readonly Round[]
  /** The violation the constraint allows. */
  readonly bound: number
}

/** The constraint and the violation it allows, from the reduction's option space. */
export const options: ExampleModule['options'] = optionsOf(
  exponentiatedGradientKnobs,
  ['constraint', 'differenceBound'],
  {
    differenceBound: 0.01,
  },
)

/** The applicants, the reduction over a depth-four tree, and how to read its state. */
function problem(values: Values) {
  const chosen = valuesOf(options as NonNullable<typeof options>, values)
  const knobs = {
    n: APPLICANTS,
    labelBias: LABEL_BIAS,
    baseRateGap: BASE_RATE_GAP,
  }
  const { data } = generate(biasedCredit, { knobs, key: key(2) })
  // Fit on income, repayment and postcode; the group is the last column.
  const x = take(data.x, arange(3), 1)
  const groups = Array.from(toFlat(take(data.x, [3], 1)))
  const labels = Array.from(toFlat(data.y))
  const tree = decisionTreeClassifier({ maxDepth: 4 })
  const constraint = reductionConstraints.make(chosen['constraint'])
  const bound = chosen['differenceBound'] as number
  const algorithm = exponentiatedGradientAlgorithm(
    tree,
    { x, labels, groups },
    { iterations: ROUNDS, constraint, differenceBound: bound },
  )
  /** The mean of a 0/1 (or probability) value over each group's rows. */
  const byGroup = (v: readonly number[]): [number, number] => {
    const share = (g: number) => {
      const rows = v.filter((_, i) => groups[i] === g)
      return rows.reduce((a, b) => a + b, 0) / rows.length
    }
    return [share(0), share(1)]
  }
  /** The mixture of a state: each best response weighted by its probability, then the rates per group. */
  const read = (s: ExponentiatedGradientState): Round => {
    const q = s.qs.at(-1) ?? []
    const decisions = toFlat(matmul(tensor([...q]), tensor(s.hs.slice(0, q.length).map((h) => [...h.decisions]))))
    const step = s.steps.at(-1)
    return {
      approved: byGroup(Array.from(decisions)),
      error: step?.averageError ?? Number.NaN,
      gap: step?.averageViolation ?? Number.NaN,
    }
  }
  const recorded = byGroup(labels)
  return { algorithm, read, recorded, byGroup, bound }
}

export function run(values: Values = {}): Outcome<Result> {
  const { algorithm, read, recorded, byGroup, bound } = problem(values)
  // Each state is read as it is yielded, so a state changed in place by the next step is never read late.
  let first: readonly number[] = []
  const rounds = Array.from(iterate(algorithm, { seed: 0, maxSteps: ROUNDS }), ({ t, state }) => {
    if (t === 1) first = state.hs[0]?.decisions ?? []
    return t > 0 ? read(state) : undefined
  }).filter((r): r is Round => r !== undefined)
  const tape = recorder()
  runAlgorithm(algorithm, { seed: 0, maxSteps: ROUNDS, tracer: tape, policy: policies.teaching })
  const unconstrained = byGroup(first)
  const last = rounds.at(-1)
  const notes = [
    `${rounds.length} rounds; approved: unconstrained ${unconstrained.map((v) => v.toFixed(3)).join(' / ')}, fair ${last?.approved.map((v) => v.toFixed(3)).join(' / ')} (majority / minority); error ${last?.error.toFixed(3)}, gap ${last?.gap.toFixed(3)}`,
  ]
  return { result: { recorded, unconstrained, rounds, bound }, tapes: { run: tape.run() }, notes }
}

/** Played live, as it is watched: each step is one round of the same game, and the mixture is read after it. */
export function live(values: Values = {}): Live<Result> {
  const { algorithm, read, recorded, byGroup, bound } = problem(values)
  const states = iterate(algorithm, { seed: 0, maxSteps: ROUNDS })
  states.next() // the state before the first round
  const rounds: Round[] = []
  let unconstrained: readonly [number, number] = [Number.NaN, Number.NaN]
  return {
    step: () => {
      const next = states.next()
      if (next.done === true) return false
      const { state, status } = next.value
      if (rounds.length === 0) unconstrained = byGroup(state.hs[0]?.decisions ?? [])
      rounds.push(read(state))
      return status === undefined
    },
    result: () => ({ recorded, unconstrained, rounds, bound }),
  }
}

/** Played in the browser: one frame per round. */
export const frames = (result: Result): number => result.rounds.length - 1

export function View({ result, at, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const last = result.rounds.length - 1
  const i = at === undefined ? last : Math.min(at, last)
  const now = result.rounds[i]
  const shown = result.rounds.slice(0, i + 1)
  const steps = shown.map((_, j) => j + 1)
  const rates = barChart(
    ['majority', 'minority'],
    [
      { name: 'good outcome recorded', values: [...result.recorded] },
      { name: 'unconstrained tree', values: [...result.unconstrained] },
      { name: `fair mixture, round ${i + 1}`, values: [...(now?.approved ?? [0, 0])] },
    ],
    { mode, figure: panelFigure(490, 330, mode), y: { label: 'share of the group', limits: [0, 1] } },
  )
  const game = cartesian(
    [
      lines(
        [
          { x: steps, y: shown.map((r) => r.error), name: 'error', width: 2, markers: true },
          { x: steps, y: shown.map((r) => r.gap), name: 'largest gap', width: 2, markers: true },
          { x: [1, Math.max(2, last + 1)], y: [result.bound, result.bound], name: 'gap allowed', dash: 'dashed' },
        ],
        { mode },
      ),
    ],
    {
      mode,
      figure: panelFigure(490, 330, mode),
      x: { label: 'round', limits: [1, Math.max(2, last + 1)] },
      y: { label: 'the mixture', limits: [0, 0.4] },
    },
  )
  return (
    <Figure width={1000} height={360} title={meta.alt} mode={mode}>
      <Panel x={0} width={490} height={330} title="who is approved" still={rates} />
      <Panel x={510} width={490} height={330} title="the rounds of the game" still={game} />
    </Figure>
  )
}
