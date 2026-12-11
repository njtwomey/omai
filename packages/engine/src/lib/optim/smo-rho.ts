/**
 * The threshold of a support vector machine dual: libsvm's rho from a state of the dual (the mean of y_i G_i over the free
 * variables, else the middle of the interval the optimality conditions allow), shared by the solvers and their callers.
 */

/**
 * libsvm's rho of a state of the dual: the mean of y_i G_i over the free variables, else the middle of the feasible
 * interval. The decision function of a support vector machine is the kernel expansion minus rho.
 *
 * @param alpha - The dual variables.
 * @param grad - The gradient Q alpha + p (complete, as in a finished state).
 * @param y - Labels, +1 or -1.
 * @param C - Upper bounds, one per variable.
 * @returns rho.
 * @concept support-vector-machines
 * @example
 * ```ts
 * import { smoRho } from 'omai-engine/optim'
 * smoRho(Float64Array.of(0.5, 0.5), Float64Array.of(-0.5, 0.5), Float64Array.of(1, -1), Float64Array.of(1, 1)) // => -0.5
 * ```
 */
export function smoRho(alpha: Float64Array, grad: Float64Array, y: Float64Array, C: Float64Array): number {
  let ub = Infinity
  let lb = -Infinity
  let free = 0
  let sum = 0
  for (let i = 0; i < alpha.length; i++) {
    const yg = (y[i] ?? 1) * (grad[i] ?? 0)
    const a = alpha[i] ?? 0
    if (a >= (C[i] ?? 0)) {
      if ((y[i] ?? 1) === -1) ub = Math.min(ub, yg)
      else lb = Math.max(lb, yg)
    } else if (a <= 0) {
      if ((y[i] ?? 1) === 1) ub = Math.min(ub, yg)
      else lb = Math.max(lb, yg)
    } else {
      free += 1
      sum += yg
    }
  }
  return free > 0 ? sum / free : (ub + lb) / 2
}
