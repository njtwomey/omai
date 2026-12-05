/**
 * Scalar functions shared by the CPU kernels: the logistic function and softplus, in the exact arithmetic of the elementwise
 * loops, so that a kernel that fuses them with other steps (the activations) rounds as the unfused chain does.
 */

/** The logistic function, split by sign so that `exp` never overflows. */
export function sigmoid(x: number): number {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x))
}

/** `softplus`: `x + log1p(e^-x)` for x > 0 and `log1p(e^x)` otherwise (NaN included), so neither branch overflows. */
export function softplus(x: number): number {
  return x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x))
}
