// Small datasets for the smoke tests of the supervised methods. Node only; not published.
import type { ClassificationData, GeneratorKnobs, RegressionData } from '../lib/data/index.ts'
import { generate } from '../lib/data/index.ts'
import { datasetGenerators } from '../lib/datasets/index.ts'
import { key, uniform } from '../lib/random/index.ts'
import {
  add,
  arange,
  div,
  equal,
  greater,
  isnan,
  mod,
  mul,
  round,
  sin,
  sliceAxis,
  square,
  squeeze,
  sub,
  type Tensor,
  where,
} from '../lib/tensor/index.ts'

/** A generated classification dataset by generator name (moons, blobs, circles, xor, ...). */
export function classificationSet(name: string, knobs: GeneratorKnobs = {}, seed = 0): ClassificationData {
  const generator = datasetGenerators[name]
  if (generator === undefined) throw new Error(`no generator ${name}`)
  const { data } = generate(generator, { key: key(seed), knobs })
  if (data.kind !== 'classification') throw new Error(`${name} is not a classification generator`)
  return data
}

/** A generated regression dataset by generator name (sineCurve, friedman1, makeRegression, ...). */
export function regressionSet(name: string, knobs: GeneratorKnobs = {}, seed = 0): RegressionData {
  const generator = datasetGenerators[name]
  if (generator === undefined) throw new Error(`no generator ${name}`)
  const { data } = generate(generator, { key: key(seed), knobs })
  if (data.kind !== 'regression') throw new Error(`${name} is not a regression generator`)
  return data
}

/** A planted table for the tree and ensemble tests: features with ties and missing values, three labels, a target and weights. */
export interface PlantedTable {
  /** Features `[n, d]`: the even columns are rounded to halves (ties), a fraction `missing` of the entries are NaN. */
  readonly x: Tensor
  /** Three classes labelled 2, 5 and 9 (not 0, 1, 2), a noisy function of the first two features. */
  readonly label: Tensor
  /** Two classes 0 and 1 from the same function. */
  readonly binary: Tensor
  /** Three classes 0, 1 and 2 from the same function. */
  readonly classes: Tensor
  /** A real target: the same function plus `sin(3 x0)`. */
  readonly target: Tensor
  /** Positive sample weights in 0.5 to 1.5. */
  readonly weights: Tensor
}

/**
 * A table of `n` rows and `d` features drawn from a key, for tests of the tree and ensemble estimators: ties (every other
 * column on a grid of halves), missing values (NaN) at the rate `missing`, class labels and a target that depend on the first
 * two features, and weights.
 */
export function plantedTable(seed: number, n: number, d: number, missing = 0): PlantedTable {
  const u = sub(mul(uniform(key(seed), [n, d]), 4), 2)
  const tied = equal(mod(arange(d), 2), 0)
  const grid = where(tied, div(round(mul(u, 2)), 2), u)
  const x = where(greater(uniform(key(seed + 1), [n, d]), missing), grid, Number.NaN) as Tensor
  const e = uniform(key(seed + 2), [n])
  const column = (j: number): Tensor => squeeze(sliceAxis(x, 1, j, j + 1), 1) as Tensor
  const a = column(0)
  const b = column(1)
  const z = sub(add(sub(where(isnan(a), 0, square(a)), where(isnan(b), 0, b)), e), 0.5) as Tensor
  const label = where(greater(z, 0.5), 9, where(greater(z, -0.5), 5, 2)) as Tensor
  const classes = where(greater(z, 0.5), 2, where(greater(z, -0.5), 1, 0)) as Tensor
  const binary = where(greater(z, 0), 1, 0) as Tensor
  const target = add(z, sin(mul(where(isnan(a), 0, a), 3))) as Tensor
  return { x, label, binary, classes, target, weights: add(e, 0.5) as Tensor }
}
