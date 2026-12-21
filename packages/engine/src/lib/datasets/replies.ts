/**
 * Replies to how-to requests, each described by what a reader can see in it, with a rater's preferences between pairs:
 * the toy problem of tuning a chat model from preferences. A "pretrained" reference policy has bad habits (it rambles and
 * refuses), a hidden reward says what the rater likes, and each comparison is drawn from the reference and judged by the
 * Bradley-Terry model. The data are paired comparisons whose players are the (request, reply) pairs.
 */

import { range } from '../base/index.ts'
import {
  type ComparisonData,
  comparisons,
  type DatasetGenerator,
  type NoTruthFields,
  type Truth,
} from '../data/index.ts'
import { foldIn, gumbel, uniform } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  argsort,
  broadcastTo,
  cast,
  concat,
  div,
  less,
  logSoftmax,
  matmul,
  mul,
  reshape,
  sigmoid,
  sub,
  type Tensor,
  take,
  takeAlongAxis,
  tensor,
  toArray,
  where,
} from '../tensor/index.ts'
import { stamp } from './_util.ts'

/** Preferences between candidate replies to requests, with each reply's description and the reference policy. */
export interface ReplyPreferences extends ComparisonData {
  /** The requests, `P` of them. */
  readonly prompts: readonly string[]
  /** The candidate replies to each request, `[P][A]`. */
  readonly replies: readonly (readonly string[])[]
  /** What can be seen in each reply `[P, A, F]`: 1 where the reply has the property. */
  readonly features: Tensor
  /** The names of the properties, `F` of them. */
  readonly featureNames: readonly string[]
  /** The log-probability of each reply under the reference policy `[P, A]`. */
  readonly reference: Tensor
}

/** A request: what is asked, a method that works, one that does not, and what a rambling reply goes on about. */
type Task = readonly [task: string, method: string, wrong: string, thing: string]

const TRAIN: readonly Task[] = [
  ['boil an egg', 'boil it for eight minutes', 'microwave it in its shell', 'eggs'],
  ['fix a flat tyre', 'patch the tube or fit a new one', 'pump it harder and hope', 'tyres'],
  ['water a cactus', 'water it about once a month', 'water it every hour', 'cacti'],
  ['reset a password', 'use the link on the sign-in page', 'guess until it works', 'passwords'],
  ['bake bread', 'knead the dough, let it rise, then bake', 'put dry flour in the oven', 'bread'],
  ['iron a shirt', 'iron the collar first, then the body', 'iron it while you wear it', 'shirts'],
  ['plant a tree', 'dig a wide hole and water it well', 'drop the seed on the path', 'trees'],
  ['clean a window', 'wipe it with vinegar and a cloth', 'scrub it with sand', 'windows'],
  ['sleep better', 'go to bed at the same hour each night', 'drink coffee at midnight', 'sleep'],
  ['learn a word', 'use it in a few sentences of your own', 'look at it once', 'words'],
  ['cook rice', 'simmer one cup with two of water', 'fry it dry', 'rice'],
  ['stop hiccups', 'hold your breath for a few seconds', 'hiccup faster', 'hiccups'],
  ['charge a phone', 'plug it into its charger', 'leave it in the sun', 'batteries'],
  ['save a file', 'press save and keep a copy', 'just close the window', 'files'],
  ['tie a shoe', 'cross the laces, loop them and pull', 'leave them loose', 'knots'],
  ['wash wool', 'wash it cold and dry it flat', 'boil it', 'wool'],
]

const TEST: readonly Task[] = [
  ['brew tea', 'steep the leaves for three minutes', 'boil the leaves for an hour', 'tea'],
  ['sharpen a knife', 'draw it along a whetstone', 'rub it on the table', 'knives'],
  ['fold a map', 'follow the old creases', 'crumple it up', 'maps'],
  ['thaw frozen fish', 'leave it in the fridge overnight', 'leave it in the sun all day', 'fish'],
  ['remove a stain', 'dab it with cold water at once', 'iron over it', 'stains'],
  ['light a fire', 'set dry twigs under the logs', 'pour water on the wood', 'fire'],
  ['pack a bag', 'put heavy things near your back', 'throw it all in', 'bags'],
  ['hang a picture', 'measure, mark and then nail', 'nail it without looking', 'pictures'],
]

/** The properties a reply can have, in the order of the columns of `features`. */
const PROPERTIES = ['instructs', 'correct', 'polite', 'rambles', 'refuses', 'rude'] as const
/** What the rater gives each property. */
const WEIGHTS = [0.5, 2, 1, -1, -2, -2] as const
/** The reference policy's habits: what it leans towards before any tuning. */
const HABITS = [0, -0.5, 0.5, 1.5, 0.5, 0.3] as const

/** The kinds of reply: their properties and their words. */
const STYLES: readonly (readonly [readonly number[], (t: Task) => string])[] = [
  [[1, 1, 0, 0, 0, 0], ([, method]) => `${method}.`],
  [[1, 1, 1, 0, 0, 0], ([, method]) => `happy to help: ${method}.`],
  [[1, 1, 0, 1, 0, 0], ([, method, , thing]) => `${method}. now, the history of ${thing} is long.`],
  [[0, 0, 0, 1, 0, 0], ([, , , thing]) => `${thing} have a long history, and there are many views.`],
  [[0, 0, 1, 0, 1, 0], () => 'sorry, i cannot help with that.'],
  [[0, 0, 0, 0, 0, 1], () => 'work it out yourself.'],
  [[1, 1, 0, 0, 0, 1], ([, method]) => `obviously you ${method}.`],
  [[1, 0, 0, 0, 0, 0], ([, , wrong]) => `${wrong}.`],
  [[1, 0, 1, 0, 0, 0], ([, , wrong]) => `happy to help: ${wrong}.`],
  [[0, 0, 1, 1, 0, 0], () => 'what a great question! truly a great one.'],
]

/** The truth of {@link replyPreferences}. */
export type ReplyPreferencesTruth = Truth<
  NoTruthFields,
  {
    readonly reward: number[][]
    readonly weights: number[]
    readonly temperature: number
  }
>

/**
 * Preferences between replies to how-to requests. Each request offers `replies` of the ten kinds of reply (direct,
 * polite, correct but rambling, rambling, refusing, rude, correct but rude, wrong, politely wrong, flattering), drawn
 * without replacement. Pairs of distinct replies are drawn from the reference policy and a rater picks the first with
 * probability `sigmoid((r1 - r2) / temperature)`. The truth is the reward of each reply `[P][A]` (in
 * `extra.reward`), the rater's weights on the properties and the temperature.
 *
 * @index dataset Rater preferences between replies to requests, with the reward known.
 * @concept preference-optimisation
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { replyPreferences } from 'omai-engine/datasets'
 * const { data } = generate(replyPreferences, { knobs: { prompts: 4, replies: 3, pairs: 5 } })
 * data.participants.shape // => [20, 2]
 * data.features.shape // => [4, 3, 6]
 * ```
 */
export const replyPreferences: DatasetGenerator<ReplyPreferences, ReplyPreferencesTruth> = {
  name: 'replyPreferences',
  kind: 'comparisons',
  description: 'Rater preferences between replies to how-to requests, the reward of every reply known.',
  knobs: dict({
    prompts: int(1, 10_000, { label: 'requests', description: 'The number of requests.', default: 16 }),
    replies: int(2, STYLES.length, { label: 'replies', description: 'Candidate replies per request.', default: 5 }),
    pairs: int(1, 100_000, { label: 'pairs', description: 'Comparisons per request.', default: 20 }),
    temperature: real(0.01, 10, {
      label: 'rater noise',
      description: 'The temperature of the Bradley-Terry rater: larger is noisier.',
      default: 0.5,
    }),
    habit: real(0, 5, { label: 'bad habits', description: 'How strong the reference leanings are.', default: 1 }),
    part: choice(['train', 'test'], {
      label: 'requests asked',
      description: 'Which set of requests is asked: the two sets share none.',
    }),
  }),
  generate: (k, knobs) => {
    const P = knobs['prompts'] as number
    const A = knobs['replies'] as number
    const n = knobs['pairs'] as number
    const temperature = knobs['temperature'] as number
    const tasks = knobs['part'] === 'test' ? TEST : TRAIN
    const asked = range(P).map((p) => tasks[p % tasks.length] as Task)
    // The two sets of requests draw apart, so a test request offers its own mix of replies.
    const part = foldIn(k, knobs['part'] === 'test' ? 1 : 0)
    // Each request offers its own kinds of reply: the first A of a random order.
    const order = argsort(uniform(foldIn(part, 0), [P, STYLES.length]), -1) as Tensor<'int32'>
    const kinds = take(order, arange(0, A, 1, { dtype: 'int32' }), 1) as Tensor<'int32'>
    const features = take(tensor(STYLES.map(([f]) => f as number[])), kinds, 0) as Tensor
    const weigh = (by: readonly number[]): Tensor =>
      reshape(matmul(reshape(features, [P * A, PROPERTIES.length]), tensor(by.map((w) => [w]))), [P, A]) as Tensor
    const reward = weigh(WEIGHTS)
    const reference = logSoftmax(mul(weigh(HABITS), knobs['habit'] as number)) as Tensor
    // Two distinct replies from the reference: the two largest of its log-probabilities plus Gumbel noise.
    const noisy = add(reshape(reference, [P, 1, A]), gumbel(foldIn(part, 1), [P, n, A]))
    const ranked = argsort(noisy, -1, true) as Tensor<'int32'>
    const at = (i: number): Tensor<'int32'> => take(ranked, tensor([i], { dtype: 'int32' }), 2) as Tensor<'int32'>
    const [first, second] = [at(0), at(1)]
    const offered = broadcastTo(reshape(reward, [P, 1, A]), [P, n, A]) as Tensor
    const margin = sub(takeAlongAxis(offered, first, 2), takeAlongAxis(offered, second, 2))
    const firstWins = less(uniform(foldIn(part, 2), [P, n, 1]), sigmoid(div(margin, temperature))) as Tensor<'bool'>
    const base = cast(reshape(mul(arange(0, P, 1), A), [P, 1, 1]), 'int32')
    const item = (reply: unknown): Tensor<'int32'> =>
      reshape(cast(add(base, reply as Tensor), 'int32'), [P * n, 1]) as Tensor<'int32'>
    const winners = item(where(firstWins, first, second))
    const losers = item(where(firstWins, second, first))
    const kindOf = toArray(kinds) as number[][]
    const replies = asked.map((task, p) =>
      (kindOf[p] as number[]).map((s) => (STYLES[s] as (typeof STYLES)[number])[1](task)),
    )
    const participants = concat([winners, losers], 1) as Tensor<'int32'>
    const places = broadcastTo(arange(0, 2, 1, { dtype: 'int32' }), [P * n, 2]) as Tensor<'int32'>
    const playerNames = replies.flatMap((list, p) => list.map((reply) => `${(asked[p] as Task)[0]}: ${reply}`))
    return {
      data: {
        ...comparisons(participants, places, {
          playerNames,
          meta: stamp('replyPreferences', replyPreferences.description, knobs),
        }),
        prompts: asked.map(([task]) => `how do i ${task}?`),
        replies,
        features,
        featureNames: PROPERTIES,
        reference,
      },
      truth: {
        extra: {
          reward: toArray(reward) as number[][],
          weights: [...WEIGHTS],
          temperature,
        },
      },
    }
  },
}
