// The density and distribution function of the standard stable laws (index alpha, skew beta, the S1 parameterisation of
// scipy.stats.levy_stable) by Nolan's (1997) integrals over an angle, split where the integrand peaks and summed with a
// tanh-sinh rule on each side. Kernels on numbers; the operations on them are in stable.ts.

import { toFlat } from '../../tensor/index.ts'
import { doubleExponentialRule } from '../quadrature/gauss.ts'
import { gamma, ndtr } from './_kernels.ts'

let RULE: { readonly nodes: readonly number[]; readonly weights: readonly number[] } | undefined

// The rule on [-1, 1], built on first use.
function rule(): { readonly nodes: readonly number[]; readonly weights: readonly number[] } {
  if (RULE === undefined) {
    const { nodes, weights } = doubleExponentialRule('finite', 1 / 24)
    RULE = { nodes: toFlat(nodes), weights: toFlat(weights) }
  }
  return RULE
}

function integral(f: (theta: number) => number, a: number, b: number): number {
  const { nodes, weights } = rule()
  const middle = (a + b) / 2
  const half = (b - a) / 2
  let total = 0
  for (let i = 0; i < nodes.length; i++) {
    const v = f(middle + half * (nodes[i] as number))
    if (Number.isFinite(v)) total += (weights[i] as number) * v
  }
  return total * half
}

/** The integral of h(t(theta)) over (a, b), split where the monotone t crosses zero. */
function splitIntegral(t: (theta: number) => number, h: (t: number) => number, a: number, b: number): number {
  if (!(b - a > 0)) return 0
  const inset = (b - a) * 1e-12
  let low = a + inset
  let high = b - inset
  const rising = t(high) > t(low)
  if (t(low) < 0 === t(high) < 0) return integral((x) => h(t(x)), a, b)
  for (let k = 0; k < 100; k++) {
    const m = (low + high) / 2
    if (t(m) < 0 === rising) low = m
    else high = m
  }
  const m = (low + high) / 2
  return integral((x) => h(t(x)), a, m) + integral((x) => h(t(x)), m, b)
}

const densityTerm = (t: number): number => Math.exp(t - Math.exp(t))
const survivorTerm = (t: number): number => Math.exp(-Math.exp(t))
const complementTerm = (t: number): number => -Math.expm1(-Math.exp(t))

const valid = (alpha: number, beta: number): boolean => alpha > 0 && alpha <= 2 && beta >= -1 && beta <= 1
const tiny = (v: number): number => Math.max(v, 1e-300)

// alpha != 1, at x > 0: the angle's range and log(x^(alpha / (alpha - 1)) V(theta)).
function angle(x: number, alpha: number, beta: number): { from: number; t: (theta: number) => number } {
  const theta0 = Math.atan(beta * Math.tan((Math.PI * alpha) / 2)) / alpha
  const power = alpha / (alpha - 1)
  const base = Math.log(tiny(Math.cos(alpha * theta0))) / (alpha - 1) + power * Math.log(x)
  const t = (theta: number): number => {
    const cosine = Math.log(tiny(Math.cos(theta)))
    return (
      base +
      power * (cosine - Math.log(tiny(Math.sin(alpha * (theta0 + theta))))) +
      Math.log(tiny(Math.cos(alpha * theta0 + (alpha - 1) * theta))) -
      cosine
    )
  }
  return { from: -theta0, t }
}

// alpha = 1 with beta > 0: log(e^(-pi x / (2 beta)) V(theta)).
function angleOne(x: number, beta: number): (theta: number) => number {
  return (theta) => {
    const lean = Math.PI / 2 + beta * theta
    return (
      (-Math.PI * x) / (2 * beta) +
      Math.log(tiny((2 / Math.PI) * lean)) -
      Math.log(tiny(Math.cos(theta))) +
      (lean * Math.tan(theta)) / beta
    )
  }
}

/** The density of the standard stable law at x. */
export function stablePdfKernel(x: number, alpha: number, beta: number): number {
  if (!valid(alpha, beta) || Number.isNaN(x)) return Number.NaN
  if (!Number.isFinite(x)) return 0
  if (alpha === 2) return Math.exp((-x * x) / 4) / (2 * Math.sqrt(Math.PI))
  if (alpha === 1) {
    if (beta === 0) return 1 / (Math.PI * (1 + x * x))
    const t = angleOne(beta > 0 ? x : -x, Math.abs(beta))
    return splitIntegral(t, densityTerm, -Math.PI / 2, Math.PI / 2) / (2 * Math.abs(beta))
  }
  if (Math.abs(x) < 1e-12) {
    const zeta = -beta * Math.tan((Math.PI * alpha) / 2)
    const theta0 = Math.atan(-zeta) / alpha
    return (gamma(1 + 1 / alpha) * Math.cos(theta0)) / (Math.PI * (1 + zeta * zeta) ** (1 / (2 * alpha)))
  }
  const y = Math.abs(x)
  const { from, t } = angle(y, alpha, x > 0 ? beta : -beta)
  return (alpha * splitIntegral(t, densityTerm, from, Math.PI / 2)) / (Math.PI * Math.abs(alpha - 1) * y)
}

/** P(X <= x) under the standard stable law, each tail computed as itself. */
export function stableCdfKernel(x: number, alpha: number, beta: number): number {
  if (!valid(alpha, beta) || Number.isNaN(x)) return Number.NaN
  if (!Number.isFinite(x)) return x > 0 ? 1 : 0
  if (alpha === 2) return ndtr(x / Math.SQRT2)
  if (alpha === 1) {
    if (beta === 0) return x > 0 ? 1 - Math.atan(1 / x) / Math.PI : x < 0 ? Math.atan(-1 / x) / Math.PI : 0.5
    const t = angleOne(beta > 0 ? x : -x, Math.abs(beta))
    const h = beta > 0 ? survivorTerm : complementTerm
    return splitIntegral(t, h, -Math.PI / 2, Math.PI / 2) / Math.PI
  }
  if (x === 0) return 0.5 - Math.atan(beta * Math.tan((Math.PI * alpha) / 2)) / (alpha * Math.PI)
  if (x > 0) {
    const { from, t } = angle(x, alpha, beta)
    const part = splitIntegral(t, survivorTerm, from, Math.PI / 2) / Math.PI
    // Below 1 the integral adds to the mass left of zero; above 1 it is the upper tail.
    return alpha < 1 ? (Math.PI / 2 + from) / Math.PI + part : 1 - part
  }
  // The mass below a negative x is the upper tail of the mirrored law.
  const { from, t } = angle(-x, alpha, -beta)
  return splitIntegral(t, alpha < 1 ? complementTerm : survivorTerm, from, Math.PI / 2) / Math.PI
}
