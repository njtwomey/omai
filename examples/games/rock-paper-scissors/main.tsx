/**
 * Example "Rock, paper, scissors, two ways": the same game played by a population and by two learners. The population
 * follows the replicator dynamics (`replicatorDynamicsAlgorithm`): each strategy grows in proportion to how much better
 * than average it does. The learners play fictitious play (`fictitiousPlayAlgorithm`): each round, each plays the best
 * reply to the other's past play. Both start at 60% rock, 30% paper and 10% scissors. Left, the two paths on the simplex
 * of mixed strategies, up to the step shown; right, how far each is from the equilibrium (NashConv: what a player could
 * gain by deviating). The control is the integrator of the replicator equation, from the library's table: with steps of
 * 0.1, Euler's steps spiral out, where the exact dynamics cycle.
 */
import { simplexRecord } from 'omai-engine/exposition'
import {
  fictitiousPlayAlgorithm,
  nashConv,
  replicatorDynamicsAlgorithm,
  replicatorIntegrators,
  rockPaperScissors,
} from 'omai-engine/games'
import { dict } from 'omai-engine/space'
import { linspace, reshape, toFlat } from 'omai-engine/tensor'
import { iterate, policies, recorder, runAlgorithm } from 'omai-engine/trace'
import { cartesian, lines } from 'omai-render/charts'
import { stillOf } from 'omai-render/views'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Live, Outcome, Values } from '../../_shared/contract.ts'
import { Figure, Panel, panelFigure } from '../../_shared/figure.tsx'
import { optionsOf, valuesOf } from '../../_shared/options.ts'

export const meta: ExampleModule['meta'] = {
  title: 'Rock, paper, scissors, two ways',
  summary: 'Replicator dynamics and fictitious play from the same start: their paths on the simplex, and NashConv.',
  readme: false,
  task: 'games',
  alt: 'The paths of the replicator dynamics and of fictitious play on the simplex of rock, paper and scissors, and their distance from the equilibrium over the steps',
}

/** The steps of both runs (time points of the population, rounds of the learners), and how often they are drawn. */
const STEPS = 300
const EVERY = 10
const START = [0.6, 0.3, 0.1]

interface Result {
  readonly labels: string[]
  /** The population's state and the learners' empirical strategy (the first player's) after each step. */
  readonly population: number[][]
  readonly learners: number[][]
  readonly populationGap: number[]
  readonly learnersGap: number[]
}

/** The integrator of the replicator equation, from the library's table of them. */
export const options: ExampleModule['options'] = optionsOf(
  dict({ integrator: replicatorIntegrators.space }),
  ['integrator'],
  { integrator: 'rk4' },
)

/** The game and the two algorithms. */
function problem(values: Values) {
  const chosen = valuesOf(options as NonNullable<typeof options>, values)
  const integrator = (chosen['integrator'] as { kind: 'rk4' | 'midpoint' | 'euler' }).kind
  const game = rockPaperScissors()
  // The first player's payoffs as a 3 by 3 matrix: the population plays the game against itself.
  const payoff = reshape(game.payoffs[0] ?? [], [3, 3])
  const timepoints = Array.from(toFlat(linspace(0, STEPS / 10, STEPS + 1)))
  const population = replicatorDynamicsAlgorithm(payoff, { x0: START, timepoints, maxStep: 0.1, integrator })
  // The learners start from play counts in the same proportions.
  const counts = START.map((p) => p * 10)
  const learners = fictitiousPlayAlgorithm(game, { initialCounts: [counts, counts] })
  return { game, population, learners }
}

/** The first player's empirical strategy from the play counts. */
function strategy(counts: readonly (readonly number[])[]): number[] {
  const own = counts[0] ?? []
  const total = own.reduce((a, b) => a + b, 0)
  return own.map((c) => c / total)
}

export function run(values: Values = {}): Outcome<Result> {
  const { game, population, learners } = problem(values)
  const shares = Array.from(iterate(population, { seed: 0, maxSteps: STEPS }), ({ state }) => [...state.x])
  const played = Array.from(iterate(learners, { seed: 0, maxSteps: STEPS }), ({ state }) => strategy(state.counts))
  const tapes = { population: recorder(), learners: recorder() }
  runAlgorithm(population, { seed: 0, maxSteps: STEPS, tracer: tapes.population, policy: policies.teaching })
  runAlgorithm(learners, { seed: 0, maxSteps: STEPS, tracer: tapes.learners, policy: policies.teaching })
  const result = {
    labels: [...(game.actionNames[0] ?? [])],
    population: shares,
    learners: played,
    populationGap: shares.map((x) => nashConv(game, [x, x])),
    learnersGap: played.map((x) => nashConv(game, [x, x])),
  }
  const notes = [
    `after ${STEPS} steps: NashConv ${result.populationGap.at(-1)?.toFixed(3)} for the population, ${result.learnersGap.at(-1)?.toFixed(3)} for the learners`,
  ]
  return { result, tapes: { population: tapes.population.run(), learners: tapes.learners.run() }, notes }
}

/** Run live, as it is watched: each step is `EVERY` more steps of both runs. */
export function live(values: Values = {}): Live<Result> {
  const { game, population, learners } = problem(values)
  const a = iterate(population, { seed: 0, maxSteps: STEPS })
  const b = iterate(learners, { seed: 0, maxSteps: STEPS })
  const result = {
    labels: [...(game.actionNames[0] ?? [])],
    population: [] as number[][],
    learners: [] as number[][],
    populationGap: [] as number[],
    learnersGap: [] as number[],
  }
  const one = (): boolean => {
    const x = a.next()
    const y = b.next()
    if (x.done === true || y.done === true) return false
    const s = [...x.value.state.x]
    const p = strategy(y.value.state.counts)
    result.population.push(s)
    result.learners.push(p)
    result.populationGap.push(nashConv(game, [s, s]))
    result.learnersGap.push(nashConv(game, [p, p]))
    return x.value.status === undefined && y.value.status === undefined
  }
  one()
  return {
    step: () => {
      for (let i = 0; i < EVERY; i++) if (!one()) return false
      return true
    },
    result: () => result,
  }
}

/** Played in the browser: one frame per `EVERY` steps. */
export const frames = (result: Result): number => Math.floor((result.population.length - 1) / EVERY)

export function View({ result, at, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const last = result.population.length - 1
  const upto = at === undefined ? last : Math.min(at * EVERY, last)
  const simplex = simplexRecord({
    shape: 'triangle',
    labels: result.labels,
    paths: [
      { name: 'population (replicator)', points: result.population.slice(0, upto + 1) },
      { name: 'learners (fictitious play)', points: result.learners.slice(0, upto + 1) },
    ],
    // The equilibrium is named in the panel's title: a label beside it would sit on the paths that spiral round it.
    fixedPoints: [{ at: [1 / 3, 1 / 3, 1 / 3], stability: 'centre' }],
  })
  const steps = result.populationGap.slice(0, upto + 1).map((_, t) => t)
  const gaps = cartesian(
    [
      lines(
        [
          { x: steps, y: result.populationGap.slice(0, upto + 1), name: 'population', width: 2 },
          { x: steps, y: result.learnersGap.slice(0, upto + 1), name: 'learners', width: 2 },
        ],
        { mode },
      ),
    ],
    {
      mode,
      figure: panelFigure(480, 400, mode),
      x: { label: 'step', limits: [0, last] },
      y: { label: 'NashConv', limits: [0, 1.5] },
    },
  )
  return (
    <Figure width={980} height={430} title={meta.alt} mode={mode}>
      <Panel
        x={0}
        width={480}
        height={400}
        title={`the simplex at step ${upto}; ▲ is the equilibrium`}
        still={stillOf(simplex, { mode, figure: panelFigure(480, 400, mode) })}
      />
      <Panel x={500} width={480} height={400} title="distance from the equilibrium" still={gaps} />
    </Figure>
  )
}
