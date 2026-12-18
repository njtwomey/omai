// Fixtures of the recommender tests: a block-structured log with a known missing item, and implicit feedback from the
// generator with its rows shuffled, so that the held-out item of a user is a random one and not their highest. Node only;
// not published.
import { generate, type InteractionData, take } from '../lib/data/index.ts'
import { implicitFeedback } from '../lib/datasets/index.ts'
import { evaluateRecommenders, type Recommender } from '../lib/learn/recommender.ts'
import { key, permutation } from '../lib/random/index.ts'
import { toFlat } from '../lib/tensor/index.ts'

/** Two groups of six users and six items: a user takes their own group's items but one, the one with their number. */
export const blocks: { readonly x: number[][] } = {
  x: Array.from({ length: 12 }, (_, user) => {
    const group = user < 6 ? 0 : 6
    return Array.from({ length: 6 }, (_, item) => item)
      .filter((item) => item !== user % 6)
      .map((item) => [user, group + item])
  }).flat(),
}

/** The item each user of {@link blocks} is missing. */
export const missing = (user: number): number => (user < 6 ? user : 6 + (user % 6))

const cache = new Map<string, InteractionData>()

/**
 * Implicit feedback from Poisson factorisation with the rows in random order (the generator sorts them by item, and
 * `leaveLastOut` holds out the last row of each user).
 *
 * @param seed - The key of the dataset and of the shuffle.
 * @param users - The number of users.
 * @param items - The number of items.
 * @returns The interactions.
 */
export function shuffledFeedback(seed: number, users: number, items: number): InteractionData {
  const id = `${seed}/${users}/${items}`
  const known = cache.get(id)
  if (known !== undefined) return known
  const { data } = generate(implicitFeedback, { knobs: { users, items, rank: 3, activity: 0.5 }, key: key(seed) })
  const order = Array.from(toFlat(permutation(key(100 + seed), data.users.shape[0] ?? 0)))
  const shuffled = take(data, order)
  cache.set(id, shuffled)
  return shuffled
}

/**
 * The mean recall at 10 of an estimator over shuffled datasets, held out by `leaveLastOut`.
 *
 * @param make - The estimator to evaluate.
 * @param seeds - The datasets.
 * @param users - The number of users.
 * @param items - The number of items.
 * @returns The mean over the datasets.
 */
export function meanRecall(make: Recommender, seeds: readonly number[], users: number, items: number): number {
  const total = seeds.reduce(
    (sum, seed) =>
      sum + (evaluateRecommenders({ m: make }, shuffledFeedback(seed, users, items)).scores[0]?.recall ?? 0),
    0,
  )
  return total / seeds.length
}
