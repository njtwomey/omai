/**
 * The exact answers the tests of the discrete estimators are compared with, by full enumeration: a mixture of N rows with K
 * components of known means, weights and spread (so the only latents are the N assignments), whose joint over the K^N states is
 * a table. From it come the exact evidence, the exact posterior marginals (the rows are independent given the components), the
 * exact ELBO of a mean-field categorical guide and the exact K-sample importance-weighted bound of that guide, each a
 * differentiable function of the guide's logits (so the exact gradient is its derivative), by tensor operations over the table
 * and no sampling. Internal to the tests of `estimators` and `guides`.
 */

import { categorical, normal, oneHotCategorical } from '../../../dists/index.ts'
import {
  add,
  arange,
  broadcastTo,
  div,
  exp,
  expandDims,
  floor,
  log,
  logSoftmax,
  logsumexp,
  mod,
  mul,
  reshape,
  square,
  stack,
  sub,
  sum,
  take,
  tensor,
  type Value,
} from '../../../tensor/index.ts'
import { type Model, observe, plate, sample } from '../../primitives.ts'

/** A mixture whose components are known: N rows, K components, one spread. */
export interface DiscreteMixture {
  readonly pi: readonly number[]
  readonly means: readonly number[]
  readonly y: readonly number[]
  readonly sd: number
}

/** The reference problem the tests share: three rows, three components, moderate overlap. */
export const REFERENCE: DiscreteMixture = {
  pi: [0.5, 0.3, 0.2],
  means: [-2, 0.5, 3],
  y: [-1.6, 0.2, 2.4],
  sd: 1,
}

/** The guide logits the tests evaluate at: not uniform, not extreme. */
export const REFERENCE_LOGITS: Value = tensor([
  [0.3, -0.2, 0.1],
  [0.0, 0.4, -0.3],
  [-0.5, 0.2, 0.6],
])

const rows = (m: DiscreteMixture): number => m.y.length
const components = (m: DiscreteMixture): number => m.pi.length

/** The model as a program: an assignment per row (`categorical`, an integer index, or `oneHotCategorical`, a one-hot vector) and the row's observation. */
export function mixtureProgram(m: DiscreteMixture, style: 'categorical' | 'oneHot'): Model {
  const means = tensor(m.means)
  return () => {
    plate('n', rows(m), () => {
      if (style === 'categorical') {
        const z = sample('z', categorical({ probs: m.pi }))
        observe('y', normal(take(means, z), m.sd), m.y)
      } else {
        const z = sample('z', oneHotCategorical({ probs: m.pi }))
        observe('y', normal(sum(mul(z, means), -1), m.sd), m.y)
      }
    })
  }
}

/** The number of joint states, K^N. */
export const stateCount = (m: DiscreteMixture): number => components(m) ** rows(m)

/** The component of row `i` in each joint state, `[K^N]` (row 0 varies slowest). */
function digit(m: DiscreteMixture, i: number): Value {
  const k = components(m)
  return mod(floor(div(arange(stateCount(m)), k ** (rows(m) - 1 - i))), k)
}

/** The per-row log joint terms `[N, K]`: log pi_k + log N(y_i; mean_k, sd). */
function rowTerms(m: DiscreteMixture): Value {
  const y = expandDims(tensor(m.y), 1)
  const z = div(sub(y, expandDims(tensor(m.means), 0)), m.sd)
  const logNormal = sub(mul(square(z), -0.5), 0.5 * Math.log(2 * Math.PI * m.sd * m.sd))
  return add(expandDims(log(tensor(m.pi)), 0), logNormal)
}

/** log p(z, y) for every joint state z, `[K^N]`. */
export function logJointTable(m: DiscreteMixture): Value {
  const terms = rowTerms(m)
  return sum(stack(Array.from({ length: rows(m) }, (_, i) => take(take(terms, i, 0), digit(m, i)))), 0)
}

/** log q(z) of the mean-field categorical guide with the given logits `[N, K]`, for every joint state, `[K^N]`. */
export function logGuideTable(m: DiscreteMixture, logits: Value): Value {
  const lq = logSoftmax(logits, -1)
  return sum(stack(Array.from({ length: rows(m) }, (_, i) => take(take(lq, i, 0), digit(m, i)))), 0)
}

/** The exact log evidence log p(y). */
export const exactLogEvidence = (m: DiscreteMixture): Value => logsumexp(logJointTable(m))

/** The exact posterior marginals `[N, K]` (the rows are independent given the known components). */
export const exactMarginals = (m: DiscreteMixture): Value => exp(logSoftmax(rowTerms(m), -1))

/**
 * The exact K-sample importance-weighted bound of the guide with the given logits: the sum over every K-tuple of joint states
 * of the product of their guide probabilities times log (1/K sum w), with w = p / q. K = 1 is the ELBO.
 */
export function exactBound(m: DiscreteMixture, logits: Value, draws: number): Value {
  const states = stateCount(m)
  const lq = logGuideTable(m, logits)
  const lw = sub(logJointTable(m), lq)
  // Axis j of a K-dimensional table is the state of draw j.
  const along = (v: Value, j: number): Value =>
    broadcastTo(
      reshape(
        v,
        Array.from({ length: draws }, (_, a) => (a === j ? states : 1)),
      ),
      Array.from({ length: draws }, () => states),
    )
  const logMean = sub(logsumexp(stack(Array.from({ length: draws }, (_, j) => along(lw, j))), 0), Math.log(draws))
  const weight = Array.from({ length: draws }, (_, j) => along(exp(lq), j)).reduce((a, b) => mul(a, b))
  return sum(mul(weight, logMean))
}

/** The exact ELBO of the guide with the given logits. */
export const exactElbo = (m: DiscreteMixture, logits: Value): Value => exactBound(m, logits, 1)
