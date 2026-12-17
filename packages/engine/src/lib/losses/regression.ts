/**
 * Regression losses, torch.nn.functional style: mean squared and absolute errors, Huber, smooth L1 and log-cosh, the
 * pinball (quantile) and expectile losses, Poisson and Gaussian negative log-likelihoods, and the Tweedie deviance for
 * counts and positive skewed targets. Predictions and targets have one shape, or one of them is a single number:
 * nothing else is broadcast.
 */

import { OmaiError } from '../base/index.ts'
import { logaddexp, xlogy } from '../numerics/special/index.ts'
import {
  abs,
  add,
  div,
  exp,
  greater,
  less,
  log,
  maximum,
  mul,
  pow,
  promoteFloat,
  square,
  sub,
  type TensorLike,
  type Value,
  where,
} from '../tensor/index.ts'
import { checkScalar, type LossOptions, reduce } from './_reduce.ts'

/**
 * Predictions and targets must have one shape, or one of the two be a single number. Broadcasting is refused: `[n, 1]`
 * against `[n]` would silently compare every prediction with every target.
 */
function matched(who: string, input: Value, target: Value): void {
  const [a, b] = [input.shape, target.shape]
  if (a.length === 0 || b.length === 0 || (a.length === b.length && a.every((size, i) => size === b[i]))) return
  throw new OmaiError('shape', `${who}: input [${a.join(', ')}] and target [${b.join(', ')}] differ in shape`)
}

const pair = (who: string, input: TensorLike, target: TensorLike): [Value, Value] => {
  const [x, y] = promoteFloat(input, target) as [Value, Value]
  matched(who, x, y)
  return [x, y]
}

/**
 * Mean squared error (torch.nn.functional.mse_loss).
 *
 * @param input - Predictions.
 * @param target - Targets of the same shape, or a single number.
 * @param options - Reduction and weights.
 * @returns The loss, differentiable.
 * @throws OmaiError with code `shape` when the shapes differ (torch broadcasts them with a warning).
 * @concept losses
 * @index function Mean squared error, torch.nn.functional style.
 * @example
 * ```ts
 * import { mse } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * item(mse([1, 2], [1, 4])) // => 2
 * mse([[1], [2]], [1, 4]) // => throws shape
 * ```
 */
export function mse(input: TensorLike, target: TensorLike, options: LossOptions = {}): Value {
  const [x, y] = pair('mse', input, target)
  return reduce(square(sub(x, y)), options)
}

/**
 * Mean absolute error (torch.nn.functional.l1_loss).
 *
 * @param input - Predictions.
 * @param target - Targets.
 * @param options - Reduction and weights.
 * @returns The loss, differentiable away from zero residuals.
 * @index function Mean absolute error (torch.nn.functional.l1_loss).
 * @example
 * ```ts
 * import { mae } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * item(mae([1, 2], [1, 4])) // => 1
 * ```
 */
export function mae(input: TensorLike, target: TensorLike, options: LossOptions = {}): Value {
  const [x, y] = pair('mae', input, target)
  return reduce(abs(sub(x, y)), options)
}

/**
 * Huber loss: quadratic for |r| <= delta, linear beyond (torch.nn.functional.huber_loss).
 *
 * @param input - Predictions.
 * @param target - Targets.
 * @param options - Delta (default 1), reduction and weights.
 * @returns The loss, differentiable.
 * @index function Huber loss.
 * @example
 * ```ts
 * import { huber } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * item(huber([0], [3], { delta: 1 })) // => 2.5
 * ```
 */
export function huber(
  input: TensorLike,
  target: TensorLike,
  options: LossOptions & { readonly delta?: number } = {},
): Value {
  checkScalar('huber', 'delta', options.delta, 'positive')
  checkScalar('huber', 'delta', options.delta, 'positive')
  const [x, y] = pair('huber', input, target)
  const delta = options.delta ?? 1
  const r = abs(sub(x, y))
  const quadratic = mul(square(r), 0.5)
  const linear = mul(sub(r, 0.5 * delta), delta)
  return reduce(where(greater(r, delta), linear, quadratic), options)
}

/**
 * log(cosh(r)), computed as |r| + softplus(-2|r|) - log 2 to avoid overflow.
 *
 * @param input - Predictions.
 * @param target - Targets.
 * @param options - Reduction and weights.
 * @returns The loss, differentiable.
 * @example
 * ```ts
 * import { logCosh } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * item(logCosh([0], [0])) // => 0
 * ```
 */
export function logCosh(input: TensorLike, target: TensorLike, options: LossOptions = {}): Value {
  const [x, y] = pair('logCosh', input, target)
  const r = abs(sub(x, y))
  return reduce(sub(add(r, logaddexp(0, mul(r, -2))), Math.LN2), options)
}

/**
 * Pinball (quantile) loss for quantile level tau: max(tau r, (tau - 1) r) with r = target - input.
 *
 * @param input - Predicted quantiles.
 * @param target - Targets.
 * @param options - The level tau (default 0.5), reduction and weights.
 * @returns The loss, differentiable away from zero residuals.
 * @index function Pinball loss for quantile level tau.
 * @example
 * ```ts
 * import { pinball } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * item(pinball([0], [2], { tau: 0.9 })) // => 1.8
 * ```
 */
export function pinball(
  input: TensorLike,
  target: TensorLike,
  options: LossOptions & { readonly tau?: number } = {},
): Value {
  checkScalar('pinball', 'tau', options.tau, 'unit')
  checkScalar('pinball', 'tau', options.tau, 'unit')
  const [x, y] = pair('pinball', input, target)
  const tau = options.tau ?? 0.5
  const r = sub(y, x)
  return reduce(maximum(mul(r, tau), mul(r, tau - 1)), options)
}

/**
 * Poisson negative log-likelihood (torch.nn.functional.poisson_nll_loss): exp(input) - target input with log-rate
 * inputs, or input - target log(input + eps) with rates; `full` adds the Stirling term of log(target!).
 *
 * @param input - Log-rates (or rates when `logInput` is false).
 * @param target - Counts.
 * @param options - logInput (default true), full (default false), eps, reduction and weights.
 * @returns The loss, differentiable.
 * @index function Poisson negative log-likelihood.
 * @example
 * ```ts
 * import { poissonNll } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * item(poissonNll([0], [1])) // => 1
 * ```
 */
export function poissonNll(
  input: TensorLike,
  target: TensorLike,
  options: LossOptions & { readonly logInput?: boolean; readonly full?: boolean; readonly eps?: number } = {},
): Value {
  const [x, y] = pair('poissonNll', input, target)
  let terms = (options.logInput ?? true) ? sub(exp(x), mul(y, x)) : sub(x, mul(y, log(add(x, options.eps ?? 1e-8))))
  if (options.full === true) {
    // torch adds y log y - y + 0.5 log(2 pi y) where y > 1.
    const stirling = add(sub(mul(y, log(y)), y), mul(log(mul(y, 2 * Math.PI)), 0.5))
    terms = add(terms, where(greater(y, 1), stirling, 0))
  }
  return reduce(terms, options)
}

/**
 * Gaussian negative log-likelihood with predicted variances (torch.nn.functional.gaussian_nll_loss): 0.5 (log
 * max(var, eps) + (input - target)^2 / max(var, eps)), plus 0.5 log(2 pi) when `full`.
 *
 * @param input - Predicted means.
 * @param target - Targets.
 * @param variance - Predicted variances (positive).
 * @param options - full, eps (default 1e-6), reduction and weights.
 * @returns The loss, differentiable in means and variances.
 * @index function Gaussian negative log-likelihood with predicted variances.
 * @example
 * ```ts
 * import { gaussianNll } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * item(gaussianNll([0], [0], [1])) // => 0
 * ```
 */
export function gaussianNll(
  input: TensorLike,
  target: TensorLike,
  variance: TensorLike,
  options: LossOptions & { readonly full?: boolean; readonly eps?: number } = {},
): Value {
  const [x, y, v] = promoteFloat(input, target, variance) as [Value, Value, Value]
  matched('gaussianNll', x, y)
  const clamped = maximum(v, options.eps ?? 1e-6)
  let terms = mul(add(log(clamped), div(square(sub(x, y)), clamped)), 0.5)
  if (options.full === true) terms = add(terms, 0.5 * Math.log(2 * Math.PI))
  return reduce(terms, options)
}

/**
 * Smooth L1 loss: 0.5 r^2 / beta for |r| < beta, |r| - 0.5 beta beyond (torch.nn.functional.smooth_l1_loss). It equals
 * {@link huber} divided by beta.
 *
 * @param input - Predictions.
 * @param target - Targets.
 * @param options - Beta (default 1; 0 gives the absolute error), reduction and weights.
 * @returns The loss, differentiable.
 * @example
 * ```ts
 * import { smoothL1 } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * item(smoothL1([0], [3], { beta: 2 })) // => 2
 * ```
 */
export function smoothL1(
  input: TensorLike,
  target: TensorLike,
  options: LossOptions & { readonly beta?: number } = {},
): Value {
  checkScalar('smoothL1', 'beta', options.beta, 'nonNegative')
  checkScalar('smoothL1', 'beta', options.beta, 'nonNegative')
  const [x, y] = pair('smoothL1', input, target)
  const beta = options.beta ?? 1
  const r = abs(sub(x, y))
  if (beta === 0) return reduce(r, options)
  return reduce(where(less(r, beta), div(mul(square(r), 0.5), beta), sub(r, 0.5 * beta)), options)
}

/**
 * Expectile loss for level tau: |tau - 1(r < 0)| r^2 with r = target - input, the squared-error analogue of
 * {@link pinball} (its minimiser is the tau-expectile; tau = 0.5 gives half the squared error).
 *
 * @param input - Predicted expectiles.
 * @param target - Targets.
 * @param options - The level tau (default 0.5), reduction and weights.
 * @returns The loss, differentiable.
 * @index function Expectile loss for level tau.
 * @example
 * ```ts
 * import { expectile } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * item(expectile([0], [2], { tau: 0.75 })) // => 3
 * ```
 */
export function expectile(
  input: TensorLike,
  target: TensorLike,
  options: LossOptions & { readonly tau?: number } = {},
): Value {
  checkScalar('expectile', 'tau', options.tau, 'unit')
  checkScalar('expectile', 'tau', options.tau, 'unit')
  const [x, y] = pair('expectile', input, target)
  const tau = options.tau ?? 0.5
  const r = sub(y, x)
  return reduce(mul(where(less(r, 0), 1 - tau, tau), square(r)), options)
}

/**
 * Tweedie unit deviance for power p (sklearn.metrics.mean_tweedie_deviance, elementwise): p = 0 is the squared error,
 * p = 1 Poisson, p = 2 gamma, 1 < p < 2 compound Poisson-gamma; p in (0, 1) has no distribution and is rejected. With
 * `logInput` the input is log(mu), the usual parameterisation for training (as LightGBM's tweedie objective).
 *
 * @param input - Predicted means mu (positive), or log-means with `logInput`.
 * @param target - Targets (non-negative for p < 2, positive for p >= 2).
 * @param options - power (default 1.5), logInput (default false), reduction and weights.
 * @returns The loss, differentiable in the input.
 * @throws OmaiError with code `value` for a power in (0, 1).
 * @index function Tweedie unit deviance for power p.
 * @example
 * ```ts
 * import { tweedieDeviance } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * item(tweedieDeviance([2], [2], { power: 1.5 })) // => 0
 * ```
 */
export function tweedieDeviance(
  input: TensorLike,
  target: TensorLike,
  options: LossOptions & { readonly power?: number; readonly logInput?: boolean } = {},
): Value {
  const [x, y] = pair('tweedieDeviance', input, target)
  const p = options.power ?? 1.5
  if (p > 0 && p < 1) throw new OmaiError('value', `tweedieDeviance: power ${p} is not in (-inf, 0] or [1, inf)`)
  const mu = options.logInput === true ? exp(x) : x
  let terms: Value
  if (p === 0) terms = square(sub(y, mu))
  else if (p === 1) terms = mul(add(sub(xlogy(y, div(y, mu)), y), mu), 2)
  else if (p === 2) terms = mul(sub(add(log(div(mu, y)), div(y, mu)), 1), 2)
  else {
    const first = div(pow(maximum(y, 0), 2 - p), (1 - p) * (2 - p))
    const second = div(mul(y, pow(mu, 1 - p)), 1 - p)
    const third = div(pow(mu, 2 - p), 2 - p)
    terms = mul(add(sub(first, second), third), 2)
  }
  return reduce(terms, options)
}
