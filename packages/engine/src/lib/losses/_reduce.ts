import { OmaiError, type Reduction } from '../base/index.ts'
import {
  asTensor,
  broadcastShapes,
  broadcastTo,
  div,
  mean,
  mul,
  primalOf,
  sum,
  type TensorLike,
  toFlat,
  type Value,
} from '../tensor/index.ts'

/** Options every loss accepts. */
export interface LossOptions {
  readonly reduction?: Reduction
  /** Per-element (or per-sample, broadcast) weights. A weighted mean divides by the sum of the weights. */
  readonly weight?: Value
}

const same = (a: readonly number[], b: readonly number[]): boolean =>
  a.length === b.length && a.every((size, i) => size === b[i])

const listed = (shape: readonly number[]): string => `[${shape.join(', ')}]`

/**
 * The two sides of a loss must have one shape, or one of the two be a single number. Broadcasting is refused: `[n, 1]`
 * against `[n]` would silently compare every prediction with every target.
 *
 * `names` are what the loss calls its two arguments, for the message.
 */
export function checkMatched(
  loss: string,
  first: Value,
  second: Value,
  names: readonly [string, string] = ['input', 'target'],
): void {
  const [a, b] = [first.shape, second.shape]
  if (a.length === 0 || b.length === 0 || same(a, b)) return
  throw new OmaiError('shape', `${loss}: ${names[0]} ${listed(a)} and ${names[1]} ${listed(b)} differ in shape`)
}

/**
 * Class-index targets against class scores: the target has the shape of the scores without their last (class) axis,
 * `[...]` for `[..., C]`. A target of another shape would be broadcast against the scores by the gather.
 *
 * `names` are what the loss calls its two arguments, for the message.
 */
export function checkClassTargets(
  loss: string,
  scores: Value,
  target: Value,
  names: readonly [string, string] = ['logits', 'target'],
): void {
  const want = scores.shape.slice(0, -1)
  if (scores.shape.length > 0 && same(target.shape, want)) return
  throw new OmaiError(
    'shape',
    `${loss}: ${names[1]} ${listed(target.shape)} must be class indices ${listed(want)} for ${names[0]} ${listed(scores.shape)}`,
  )
}

/**
 * One label per row: `labels` `[n]` for `rows` `[n, ...]` (embeddings and their classes).
 *
 * `names` are what the loss calls its two arguments, for the message.
 */
export function checkRowLabels(
  loss: string,
  rows: Value,
  labels: Value,
  names: readonly [string, string] = ['embeddings', 'labels'],
): void {
  if (rows.shape.length >= 2 && labels.shape.length === 1 && labels.shape[0] === rows.shape[0]) return
  throw new OmaiError(
    'shape',
    `${loss}: ${names[0]} ${listed(rows.shape)} must be [n, ...] with one of ${names[1]} ${listed(labels.shape)} per row`,
  )
}

/**
 * Two samples of the same kind of point, `[N, ...]` and `[M, ...]`: the counts may differ (each sample is reduced
 * on its own), the points may not.
 *
 * `names` are what the loss calls its two arguments, for the message.
 */
export function checkSamples(
  loss: string,
  first: Value,
  second: Value,
  names: readonly [string, string] = ['x', 'y'],
): void {
  const [a, b] = [first.shape, second.shape]
  if (a.length >= 1 && same(a.slice(1), b.slice(1)) && a.length === b.length) return
  throw new OmaiError(
    'shape',
    `${loss}: ${names[0]} ${listed(a)} and ${names[1]} ${listed(b)} are not samples of the same points`,
  )
}

/**
 * Broadcasting kept on purpose but within one rank: the two sides have the same number of axes and each axis matches
 * or has size one on one side (`[N, 1]` against `[N, K]`). A missing axis is refused, since `[n, 1]` against `[n]`
 * would compare every row with every other.
 *
 * `names` are what the loss calls its two arguments, for the message.
 */
export function checkBroadcastable(
  loss: string,
  first: Value,
  second: Value,
  names: readonly [string, string] = ['input', 'target'],
): void {
  const [a, b] = [first.shape, second.shape]
  if (a.length === 0 || b.length === 0) return
  if (a.length === b.length && a.every((size, i) => size === b[i] || size === 1 || b[i] === 1)) return
  throw new OmaiError(
    'shape',
    `${loss}: ${names[0]} ${listed(a)} and ${names[1]} ${listed(b)} do not broadcast axis by axis (one rank, sizes equal or one)`,
  )
}

/** Apply a reduction (and optional weights) to elementwise loss terms. */
export function reduce(terms: Value, options: LossOptions = {}): Value {
  const weighted = options.weight === undefined ? terms : mul(terms, options.weight)
  switch (options.reduction ?? 'mean') {
    case 'none':
      return weighted
    case 'sum':
      return sum(weighted)
    case 'mean':
      if (options.weight === undefined) return mean(weighted)
      return div(sum(weighted), sum(broadcastTo(options.weight, broadcastShapes(options.weight.shape, terms.shape))))
    default:
      throw new OmaiError('value', `unknown reduction ${String(options.reduction)}`)
  }
}

/**
 * Reject a hyperparameter outside its domain. An absent value is the default and passes; NaN and infinities are outside
 * every domain. `positive` is (0, inf), `nonNegative` [0, inf), `unit` [0, 1].
 */
export function checkScalar(
  loss: string,
  name: string,
  value: number | undefined,
  domain: 'positive' | 'nonNegative' | 'unit',
): void {
  if (value === undefined) return
  const ok =
    Number.isFinite(value) &&
    (domain === 'positive' ? value > 0 : domain === 'nonNegative' ? value >= 0 : value <= 1 && value >= 0)
  if (ok) return
  const want = { positive: 'positive', nonNegative: 'non-negative', unit: 'in [0, 1]' }[domain]
  throw new OmaiError('value', `${loss}: ${name} must be ${want}, got ${value}`)
}

/** Reject negative or non-finite entries of a weight vector (read from its primal when it is traced). */
export function checkWeights(loss: string, name: string, weights: TensorLike | undefined): void {
  if (weights === undefined) return
  if (toFlat(primalOf(asTensor(weights))).some((w) => !(w >= 0) || !Number.isFinite(w)))
    throw new OmaiError('value', `${loss}: ${name} must be non-negative and finite`)
}
