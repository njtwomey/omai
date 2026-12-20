/**
 * Example "Recommending from what people used": implicit-feedback alternating least squares (`implicitAlsRecommender`)
 * on consumption counts drawn from a planted low-rank model. One item of each user is held out at random, the rest are
 * fitted, and after each half-sweep (users, then items) the model recommends ten items to every user; recall at ten is the
 * share of users whose held-out item is among them. Left, what forty users used; middle, the scores the model gives
 * them at the step shown; right, recall at ten over the steps, against recommending the most popular items.
 */
import { generate, take } from 'omai-engine/data'
import { implicitFeedback } from 'omai-engine/datasets'
import { key, permutation } from 'omai-engine/random'
import {
  evaluateRecommenders,
  implicitAlsRecommender,
  interactionRows,
  leaveLastOut,
  popularityRecommender,
} from 'omai-engine/recommenders'
import { stack, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, heatmapChart, lines } from 'omai-render/charts'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Live, Outcome, Values } from '../../_shared/contract.ts'
import { Figure, Panel, panelFigure } from '../../_shared/figure.tsx'
import { optionsOf, valuesOf } from '../../_shared/options.ts'

export const meta: ExampleModule['meta'] = {
  title: 'Recommending from what people used',
  summary: 'Implicit ALS on consumption counts: the scores it learns, and how often a held-out item is in its top ten.',
  readme: false,
  task: 'recommendation',
  alt: 'What forty users used, the scores implicit ALS gives them, and recall at ten on held-out items rising over the sweeps above recommending the most popular items',
}

/** The list length, the sweeps of the fit and the users drawn in the two matrices. */
const K = 10
const SWEEPS = 8
const SHOWN = 40

interface Result {
  /** What the first `SHOWN` users used in the fit (1) or not (0), `[users, items]`. */
  readonly used: number[][]
  /** The model's scores for the same users after each step (the first before any). */
  readonly scores: readonly number[][][]
  /** Recall at ten on the held-out items after each step. */
  readonly recall: number[]
  /** Recall at ten of recommending the most popular items. */
  readonly popular: number
}

/** The rank of the factors, the penalty and the confidence weight, from the recommender's option table. */
export const options: ExampleModule['options'] = optionsOf(
  implicitAlsRecommender().hyperSpace,
  ['rank', 'lambda', 'alpha'],
  {
    rank: 8,
    lambda: 10,
    alpha: 1,
  },
)

/** The counts, shuffled so that the item held out of each user is one at random, and split. */
function dataset() {
  const { data } = generate(implicitFeedback, { knobs: { users: 200, items: 60, rank: 3, activity: 0.3 }, key: key(3) })
  const shuffled = take(data, permutation(key(4), toFlat(data.users).length))
  return { shuffled, ...leaveLastOut(shuffled) }
}

/** The session of the fit on the training rows, and how to read a step of it. */
function open(values: Values) {
  const { shuffled, train, test } = dataset()
  const chosen = valuesOf(options as NonNullable<typeof options>, values)
  const recommender = implicitAlsRecommender({
    rank: chosen['rank'] as number,
    lambda: chosen['lambda'] as number,
    alpha: chosen['alpha'] as number,
    sweeps: SWEEPS,
  })
  const fit = recommender.session(interactionRows(train), { key: key(0) })
  const users = Array.from(toFlat(test.users))
  const held = Array.from(toFlat(test.items))
  const rows = toArray(interactionRows(train).x) as number[][]
  const used = toArray(stack(Array.from({ length: SHOWN }, (_, u) => fit.fittedAt(0).scoresFor(u)))) as number[][]
  const pairs = new Set(rows.map(([u, i]) => `${u} ${i}`))
  const taken = used.map((row, u) => row.map((_, i) => (pairs.has(`${u} ${i}`) ? 1 : 0)))
  /** The scores of the shown users and recall at ten, as the session had them after step `t`. */
  const at = (t: number) => {
    const fitted = fit.fittedAt(t)
    const hits = users.filter((u, j) => fitted.recommend(u, K).items.includes(held[j] ?? -1)).length
    const scores = toArray(stack(Array.from({ length: SHOWN }, (_, u) => fitted.scoresFor(u)))) as number[][]
    return { scores, recall: hits / users.length }
  }
  const popular =
    evaluateRecommenders({ popular: popularityRecommender() }, shuffled, { k: K }).scores[0]?.recall ?? Number.NaN
  return { fit, taken, at, popular, users: users.length }
}

export function run(values: Values = {}): Outcome<Result> {
  const { fit, taken, at, popular, users } = open(values)
  fit.advance()
  const steps = Array.from({ length: fit.t + 1 }, (_, t) => at(t))
  const recall = steps.map((s) => s.recall)
  const notes = [
    `${fit.t} half-sweeps, ${fit.status}; recall at ${K} on ${users} held-out items ${recall.at(-1)?.toFixed(3)} (the most popular items: ${popular.toFixed(3)})`,
  ]
  return {
    result: { used: taken, scores: steps.map((s) => s.scores), recall, popular },
    tapes: { session: fit },
    notes,
  }
}

/** Fitted live, as it is watched: each step is one half-sweep of the same session, and the model is read after it. */
export function live(values: Values = {}): Live<Result> {
  const { fit, taken, at, popular } = open(values)
  const first = at(0)
  const scores = [first.scores]
  const recall = [first.recall]
  return {
    step: () => {
      fit.advance({ steps: 1 })
      const now = at(fit.t)
      scores.push(now.scores)
      recall.push(now.recall)
      return fit.status === undefined
    },
    result: () => ({ used: taken, scores, recall, popular }),
  }
}

/** Played in the browser: one frame per half-sweep. */
export const frames = (result: Result): number => result.scores.length - 1

export function View({ result, at, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const last = result.scores.length - 1
  const i = at === undefined ? last : Math.min(at, last)
  const plain = (z: number[][], label: string) =>
    heatmapChart(
      z,
      { smooth: 'cells', label },
      { mode, figure: panelFigure(330, 300, mode), x: { label: 'item' }, y: { label: 'user' } },
    )
  const steps = result.recall.map((_, t) => t)
  const curve = cartesian(
    [
      lines(
        [
          { x: steps.slice(0, i + 1), y: result.recall.slice(0, i + 1), name: 'implicit ALS', width: 2 },
          { x: [0, last], y: [result.popular, result.popular], name: 'most popular', dash: 'dashed' },
        ],
        { mode },
      ),
    ],
    {
      mode,
      figure: panelFigure(330, 300, mode),
      x: { label: 'half-sweep', limits: [0, last] },
      y: { label: `recall at ${K}`, limits: [0, 1] },
    },
  )
  return (
    <Figure width={1010} height={330} title={meta.alt} mode={mode}>
      <Panel x={0} width={330} height={300} title="what forty users used" still={plain(result.used, 'used')} />
      <Panel
        x={340}
        width={330}
        height={300}
        title={`the model's scores after ${i} half-sweeps`}
        still={plain(result.scores[i] ?? result.used, 'score')}
      />
      <Panel x={680} width={330} height={300} title="held-out items in the top ten" still={curve} />
    </Figure>
  )
}
