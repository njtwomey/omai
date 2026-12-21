/**
 * Example "Effects that differ from unit to unit": a causal forest (`causalForestAlgorithm`) grown one tree per step on
 * units whose treatment was not assigned at random and whose effect rises with the first covariate. Left, the effect the
 * forest estimates along that covariate (the other covariates at zero) against the true effect, and each unit's
 * out-of-bag estimate; right, the doubly robust average effect from the forest as the trees arrive, with its interval,
 * against the naive difference of means and the truth. The forest's own options (`causalForestKnobs`: the fewest units in
 * a leaf, and whether the trees are honest) are the controls.
 */
import { causalForestAlgorithm, causalForestKnobs, causalForestOf, splitTreatment } from 'omai-engine/causal'
import { generate } from 'omai-engine/data'
import { treatmentEffects } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { asTensor, concat, item, linspace, mean, reshape, take, toFlat, zeros } from 'omai-engine/tensor'
import { iterate, policies, recorder, runAlgorithm } from 'omai-engine/trace'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Live, Outcome, Values } from '../../_shared/contract.ts'
import { Figure, Panel, panelFigure } from '../../_shared/figure.tsx'
import { optionsOf, valuesOf } from '../../_shared/options.ts'

export const meta: ExampleModule['meta'] = {
  title: 'Effects that differ from unit to unit',
  summary:
    'A causal forest grown tree by tree on confounded data: the effect along a covariate, and the average effect it gives.',
  readme: false,
  task: 'causal',
  alt: 'The treatment effect a causal forest estimates along the first covariate against the true effect, and its average effect as the trees arrive against the naive difference and the truth',
}

/** The units, the trees of the forest and how often the forest is read. */
const UNITS = 600
const TREES = 100
const EVERY = 5
const SIDE = 2.5

interface Snapshot {
  readonly trees: number
  /** The estimated effect on the grid of the first covariate. */
  readonly curve: number[]
  /** The out-of-bag estimate of each unit. */
  readonly outOfBag: number[]
  /** The doubly robust average effect and its interval. */
  readonly average: number
  readonly interval: readonly [number, number]
}

interface Result {
  readonly grid: number[]
  /** The true effect on the grid. */
  readonly truth: number[]
  readonly ate: number
  readonly naive: number
  /** Each unit's first covariate. */
  readonly x0: number[]
  readonly snapshots: readonly Snapshot[]
}

/** The fewest units in a leaf and whether the trees are honest, from the forest's option space. */
export const options: ExampleModule['options'] = optionsOf(causalForestKnobs, ['minLeaf', 'honest'], {
  minLeaf: 5,
  honest: true,
})

/** The units, the forest's algorithm and what is fixed about the picture. */
function problem(values: Values) {
  const chosen = valuesOf(options as NonNullable<typeof options>, values)
  const { data, truth } = generate(treatmentEffects, {
    knobs: {
      n: UNITS,
      heterogeneity: 1,
      confounding: 1,
    },
    key: key(1),
  })
  const study = splitTreatment(data)
  const treatment = toFlat(asTensor(study.treatment))
  // The naive estimate: the difference of the two groups' mean outcomes.
  const treated = treatment.flatMap((t, i) => (t === 1 ? [i] : []))
  const control = treatment.flatMap((t, i) => (t === 1 ? [] : [i]))
  const naive = item(mean(take(study.outcome, treated))) - item(mean(take(study.outcome, control)))
  // The grid along the first covariate, the other four at zero.
  const along = linspace(-SIDE, SIDE, 41)
  const grid = concat([reshape(along, [41, 1]), zeros([41, 4])], 1)
  const effect = truth.effects?.cate
  const fixed = {
    grid: Array.from(toFlat(along)),
    truth: effect === undefined ? [] : Array.from(toFlat(effect(grid))),
    ate: truth.effects?.ate ?? Number.NaN,
    naive,
    x0: Array.from(toFlat(take(study.x, [0], 1))),
  }
  const minLeaf = chosen['minLeaf'] as number
  const honest = chosen['honest'] as boolean
  const algorithm = causalForestAlgorithm(study, { trees: TREES, minLeaf, honest })
  /** The forest after a state of the run, read. */
  const read = (state: Parameters<typeof causalForestOf>[0]): Snapshot => {
    const forest = causalForestOf(state, study)
    const average = forest.averageEffect().estimate
    return {
      trees: state.grown,
      curve: Array.from(forest.predict(grid)),
      outOfBag: Array.from(forest.predictOutOfBag()),
      average: average.value,
      interval: average.interval ?? [average.value, average.value],
    }
  }
  return { fixed, algorithm, read }
}

export function run(values: Values = {}): Outcome<Result> {
  const { fixed, algorithm, read } = problem(values)
  // Each state is read as it is yielded, so a state changed in place by the next step is never read late.
  const snapshots = Array.from(iterate(algorithm, { seed: 0, maxSteps: TREES }), ({ t, state, status }) =>
    status !== undefined || (t > 0 && t % EVERY === 0) ? read(state) : undefined,
  ).filter((s): s is Snapshot => s !== undefined)
  const tape = recorder()
  runAlgorithm(algorithm, { seed: 0, maxSteps: TREES, tracer: tape, policy: policies.teaching })
  const last = snapshots.at(-1)
  const notes = [
    `${last?.trees} trees; average effect ${last?.average.toFixed(3)} [${last?.interval.map((v) => v.toFixed(3)).join(', ')}], truth ${fixed.ate.toFixed(3)}, naive difference ${fixed.naive.toFixed(3)}`,
  ]
  return { result: { ...fixed, snapshots }, tapes: { run: tape.run() }, notes }
}

/** Grown live, as it is watched: each step is `EVERY` more trees of the same run, and the forest is read after them. */
export function live(values: Values = {}): Live<Result> {
  const { fixed, algorithm, read } = problem(values)
  const states = iterate(algorithm, { seed: 0, maxSteps: TREES })
  const snapshots: Snapshot[] = []
  return {
    step: () => {
      for (;;) {
        const next = states.next()
        if (next.done === true) return false
        const { t, state, status } = next.value
        if (status !== undefined || (t > 0 && t % EVERY === 0)) {
          snapshots.push(read(state))
          return status === undefined
        }
      }
    },
    result: () => ({ ...fixed, snapshots }),
  }
}

/** Played in the browser: one frame per `EVERY` trees. */
export const frames = (result: Result): number => result.snapshots.length - 1

export function View({ result, at, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const last = result.snapshots.length - 1
  const i = at === undefined ? last : Math.min(at, last)
  const now = result.snapshots[i]
  if (now === undefined)
    return (
      <Figure width={1000} height={360} title={meta.alt} mode={mode}>
        {null}
      </Figure>
    )
  const shown = result.snapshots.slice(0, i + 1)
  const trees = shown.map((s) => s.trees)
  const effect = cartesian(
    [
      points([{ x: result.x0, y: now.outOfBag, name: 'a unit (out of bag)', size: 3, opacity: 0.35 }], { mode }),
      lines(
        [
          { x: result.grid, y: result.truth, name: 'true effect', dash: 'dashed', width: 2 },
          { x: result.grid, y: now.curve, name: 'the forest', width: 2 },
        ],
        { mode, colourOffset: 1 },
      ),
    ],
    {
      mode,
      figure: panelFigure(490, 330, mode),
      x: { label: 'first covariate', limits: [-SIDE, SIDE] },
      y: { label: 'treatment effect' },
    },
  )
  const average = cartesian(
    [
      band([{ x: trees, lower: shown.map((s) => s.interval[0]), upper: shown.map((s) => s.interval[1]) }], { mode }),
      lines(
        [
          { x: trees, y: shown.map((s) => s.average), name: 'the forest (AIPW)', width: 2 },
          { x: [0, TREES], y: [result.ate, result.ate], name: 'truth', dash: 'dashed' },
          { x: [0, TREES], y: [result.naive, result.naive], name: 'naive difference', dash: 'dotted' },
        ],
        { mode },
      ),
    ],
    {
      mode,
      figure: panelFigure(490, 330, mode),
      x: { label: 'trees', limits: [0, TREES] },
      y: { label: 'average effect' },
    },
  )
  return (
    <Figure width={1000} height={360} title={meta.alt} mode={mode}>
      <Panel x={0} width={490} height={330} title={`the effect along x0, ${now.trees} trees`} still={effect} />
      <Panel x={510} width={490} height={330} title="the average effect" still={average} />
    </Figure>
  )
}
