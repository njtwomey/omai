// The observability cases of `data-check`: a check of classes with a test split, and one of numbers.

import { xy } from '../lib/data/index.ts'
import { dataCheckAlgorithm, dataCheckMethod } from '../lib/data-check/index.ts'
import { gaussianClasses } from '../lib/datasets/index.ts'
import { kNeighboursRegressor } from '../lib/learn/index.ts'
import { key } from '../lib/random/index.ts'
import { toFlat } from '../lib/tensor/index.ts'
import { failureFixture, methodCase, type ObservableCase } from '../lib/trace/index.ts'

const classes = (seed: number) =>
  gaussianClasses(key(seed), {
    means: [
      [2, 0],
      [-2, 0],
    ],
    n: 60,
  }).data

/** One column of the classes predicted from the other. */
const numbers = () => {
  const x = toFlat(classes(3).x)
  return xy(
    x.filter((_, i) => i % 2 === 0).map((v) => [v]),
    x.filter((_, i) => i % 2 === 1),
  )
}

export const cases: readonly ObservableCase[] = [
  methodCase('simulation', 'dataCheckMethod', () => dataCheckMethod(classes(1), { test: classes(2) }), {
    steps: 40,
    // A model for classes is asked for and one for numbers given: the label check cannot run.
    failure: failureFixture(() => dataCheckAlgorithm(classes(1), { model: kNeighboursRegressor() }), ['failed']),
  }),
  methodCase(
    'simulation',
    'dataCheckMethod:regression',
    () => dataCheckMethod(numbers(), { checks: ['labels', 'outliers'] }),
    { steps: 20 },
  ),
]

export const notCovered: Readonly<Record<string, string>> = {}
