/**
 * What the sparse autoencoders and the transcoders share: the mask of a top-k code, rows scaled to unit length, and the
 * JumpReLU code of Rajamanoharan et al. (2024) with its straight-through gradients for the thresholds.
 */
import {
  abs,
  add,
  cast,
  div,
  exp,
  greater,
  less,
  mul,
  neg,
  oneHot,
  primalOf,
  sqrt,
  square,
  sub,
  sum,
  topk,
  type Value,
  where,
} from '../tensor/index.ts'

/** How a code is kept sparse. */
export type SparseMode = 'l1' | 'topk' | 'jumprelu'

/**
 * The mask keeping each row's `k` largest entries (ties to the lower index). The indices come from `topk`, a bounded
 * heap selection (O(h log k) per row, no sort of the row), and the mask is the sum of their one-hot rows.
 */
export function topkMask(pre: Value, k: number): Value {
  const h = pre.shape[1] ?? 1
  return sum(oneHot(topk(primalOf(pre), k, -1).indices, h), 1)
}

/** The rows of a matrix scaled to unit length (a zero row stays zero). */
export function unitRows(w: Value): Value {
  const norm = sqrt(sum(square(w), -1, true))
  return div(w, where(less(norm, 1e-12), 1, norm))
}

/** A JumpReLU code and what the L0 penalty reads. */
export interface JumpCode {
  /** `z H(z - theta)` `[n, h]`. */
  readonly code: Value
  /** `H(z - theta)` per entry `[n, h]`: its sum over features is the L0 norm of the code. */
  readonly active: Value
}

/**
 * The JumpReLU of pre-activations `z` with per-feature thresholds `theta = exp(logThreshold)`: `z` where it exceeds the
 * threshold, zero elsewhere. The thresholds get a straight-through gradient from a rectangular kernel of width
 * `bandwidth` around each jump (the derivative of `z H(z - theta)` in theta is `-(theta / eps) K((z - theta) / eps)`,
 * of `H(z - theta)` it is `-(1 / eps) K((z - theta) / eps)`); the gradient in `z` is the exact one. The values are
 * those of the plain JumpReLU.
 */
export function jumpRelu(pre: Value, logThreshold: Value, bandwidth: number): JumpCode {
  const theta = exp(logThreshold)
  const thetaConst = primalOf(theta)
  const preConst = primalOf(pre)
  const keep = cast(greater(preConst, thetaConst), 'float64')
  const near = cast(less(abs(sub(preConst, thetaConst)), bandwidth / 2), 'float64')
  // A traced zero whose gradient in theta is one: it carries the straight-through terms.
  const delta = sub(theta, thetaConst)
  const codeSlope = mul(neg(div(thetaConst, bandwidth)), near)
  const activeSlope = mul(near, -1 / bandwidth)
  return {
    code: add(mul(pre, keep), mul(codeSlope, delta)),
    active: add(keep, mul(activeSlope, delta)),
  }
}
