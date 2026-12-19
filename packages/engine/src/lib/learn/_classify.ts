// What the classifiers and regressors written on the iterative base share (not exported from the domain): the algorithm
// that absorbs the training rows one per step, which closed-form and memory-based learners use to give a session a
// meaning (the model on the first t rows). The verbs read from class scores and the default scores are in
// `estimator/scored.ts`.
import type { LearnData } from '../estimator/estimator.ts'
import { rowsOf, takeData } from '../estimator/validation.ts'
import { type Algorithm, channelSchema } from '../trace/index.ts'
import { type RowsCounterChannels, rowsCounterChannels } from './channels.ts'

/** The state of the algorithm that absorbs rows one per step. */
export type RowsState = { readonly n: number }

/**
 * An algorithm that reveals the training rows one per step, in order, the first already at step 0 (a model needs a row): a learner whose model is a function of the rows
 * it has seen (nearest neighbours, a closed-form fit) takes `params(state)` as that function of the first `n` rows, so
 * a session shows the model growing with the data and `fittedAt(t)` is the model on the first `t` rows.
 *
 * @param name - The algorithm's name.
 * @param total - The number of rows.
 * @param config - Its configuration, for the run header.
 * @returns The algorithm; it logs the metric `rows`.
 */
export function rowsAlgorithm(
  name: string,
  total: number,
  config: { readonly [key: string]: number | string } = {},
): Algorithm<RowsState, keyof RowsCounterChannels> {
  return {
    name,
    config: { rows: total, ...config },
    schema: channelSchema(rowsCounterChannels),
    init: () => ({ n: Math.min(1, total) }),
    step: (s) => ({ n: s.n + 1 }),
    // Reading every row is a count, not a stop test: the run ends completed and says so.
    done: (s) => (s.n >= total ? 'completed' : undefined),
    reason: () => `every row is read (${total})`,
    observe: (s) => ({ metrics: { rows: s.n } }),
  }
}

/** The first `n` rows of a dataset (all of them once `n` reaches the end). */
export function prefixOf(data: LearnData, n: number): LearnData {
  const total = rowsOf(data.x)
  if (n >= total) return data
  return takeData(
    data,
    Array.from({ length: n }, (_, i) => i),
  )
}
