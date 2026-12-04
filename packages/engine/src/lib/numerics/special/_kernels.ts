// Scalar kernels for the special functions. Each is a standard published method; accuracy targets are about 1e-14
// relative unless noted, and every kernel is checked against scipy fixtures.

import { EULER_GAMMA, factorialOf } from '../../base/index.ts'

export const SQRT_PI = 1.7724538509055159
export const SQRT_2PI = 2.5066282746310002
export const LOG_SQRT_2PI = 0.9189385332046728
export const EPS: number = Number.EPSILON
export const TINY = 1e-300

// ---------------------------------------------------------------------------------------------------------------------
// Error function family

/**
 * The Laplace continued fraction K(x) = x + (1/2) / (x + 1 / (x + (3/2) / (x + ...))) with erfc(x) = e^{-x^2} /
 * (sqrt(pi) K(x)), evaluated by modified Lentz. `start` skips the first terms: the fraction from the term with
 * numerator start / 2 onwards. Converges for x > 0, quickly for x above about 1.5.
 */
function erfcFraction(x: number, start = 1): number {
  let f = x
  let c = f
  let d = 0
  for (let k = start; k < 5000 + start; k++) {
    const a = k / 2
    d = x + a * d
    if (Math.abs(d) < TINY) d = TINY
    c = x + a / c
    if (Math.abs(c) < TINY) c = TINY
    d = 1 / d
    const delta = c * d
    f *= delta
    if (Math.abs(delta - 1) < EPS) break
  }
  return f
}

// The error function by the rational approximations of FDLIBM's s_erf.c (Sun Microsystems, 1993; the erf of glibc, musl,
// FreeBSD and Go), each with an error below 2^-57 against its target: on [0, 0.84375) erf(x) = x + x R(x^2); on
// [0.84375, 1.25) erf(1 + s) = c + P(s) / Q(s) with c = 0.845062911510467529297 (24 bits, so 1 - c is exact); above,
// erfc(x) = exp(-x^2 - 0.5625 + R(1 / x^2) / S(1 / x^2)) / x with one fit on [1.25, 1 / 0.35) and one on [1 / 0.35, 28).
const ERX = 0.8450629115104675
const EFX = 0.1283791670955126
const EFX8 = 1.0270333367641007
const PP0 = 0.12837916709551256
const PP1 = -0.3250421072470015
const PP2 = -0.02848174957559851
const PP3 = -0.005770270296489442
const PP4 = -0.000023763016656650163
const QQ1 = 0.39791722395915535
const QQ2 = 0.0650222499887673
const QQ3 = 0.005081306281875766
const QQ4 = 0.00013249473800432164
const QQ5 = -0.000003960228278775368
const PA0 = -0.0023621185607526594
const PA1 = 0.41485611868374833
const PA2 = -0.3722078760357013
const PA3 = 0.31834661990116175
const PA4 = -0.11089469428239668
const PA5 = 0.035478304325618236
const PA6 = -0.002166375594868791
const QA1 = 0.10642088040084423
const QA2 = 0.540397917702171
const QA3 = 0.07182865441419627
const QA4 = 0.12617121980876164
const QA5 = 0.01363708391202905
const QA6 = 0.011984499846799107
const RA0 = -0.009864944034847148
const RA1 = -0.6938585727071818
const RA2 = -10.558626225323291
const RA3 = -62.375332450326006
const RA4 = -162.39666946257347
const RA5 = -184.60509290671104
const RA6 = -81.2874355063066
const RA7 = -9.814329344169145
const SA1 = 19.651271667439257
const SA2 = 137.65775414351904
const SA3 = 434.56587747522923
const SA4 = 645.3872717332679
const SA5 = 429.00814002756783
const SA6 = 108.63500554177944
const SA7 = 6.570249770319282
const SA8 = -0.0604244152148581
const RB0 = -0.0098649429247001
const RB1 = -0.799283237680523
const RB2 = -17.757954917754752
const RB3 = -160.63638485582192
const RB4 = -637.5664433683896
const RB5 = -1025.0951316110772
const RB6 = -483.5191916086514
const SB1 = 30.33806074348246
const SB2 = 325.7925129965739
const SB3 = 1536.729586084437
const SB4 = 3199.8582195085955
const SB5 = 2553.0504064331644
const SB6 = 474.52854120695537
const SB7 = -22.44095244658582
// Below 2^-28 erf(x) = (2 / sqrt(pi)) x to the double precision; below 2^-1015 (the smallest normal number times 2^7)
// EFX x would lose bits to underflow, so it is formed as (8 x + 8 EFX x) / 8.
const ERF_TINY = 2 ** -28
const ERF_DENORMAL = 2 ** -1015
const ERF_TAIL = 1 / 0.35

/** R(x^2) of erf(x) = x + x R(x^2) on [0, 0.84375). */
function erfSmallRatio(x: number): number {
  const z = x * x
  const r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)))
  const s = 1 + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))))
  return r / s
}

/** P(s) / Q(s) of erf(1 + s) = ERX + P / Q, for s = |x| - 1 in [-0.15625, 0.25). */
function erfNearOne(s: number): number {
  const p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))))
  const q = 1 + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))))
  return p / q
}

/** R(1 / x^2) / S(1 / x^2) of erfc(x) = exp(-x^2 - 0.5625 + R / S) / x, for x in [1.25, 28). */
function erfcTailRatio(x: number): number {
  const s = 1 / (x * x)
  if (x < ERF_TAIL) {
    const r = RA0 + s * (RA1 + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7))))))
    const q = 1 + s * (SA1 + s * (SA2 + s * (SA3 + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8)))))))
    return r / q
  }
  const r = RB0 + s * (RB1 + s * (RB2 + s * (RB3 + s * (RB4 + s * (RB5 + s * RB6)))))
  const q = 1 + s * (SB1 + s * (SB2 + s * (SB3 + s * (SB4 + s * (SB5 + s * (SB6 + s * SB7))))))
  return r / q
}

// exp(-u) is 0 in doubles from u = 745.2 on; a margin above it keeps the exact-square split for every argument that matters.
const EXP_UNDERFLOW = 750

/**
 * exp(-h x^2 - 0.5625 + c) for h = 1 or 1/2, with x^2 formed exactly: z = fround(x) has 24 bits, so z^2 and
 * h z^2 + 0.5625 are exact, and only the small part h (z - x)(z + x) is rounded (FDLIBM splits x the same way, at 21
 * bits). Rounding x^2 directly would cost a relative error of x^2 eps. Beyond the underflow of the exponential the
 * result is 0: forming the two factors there would give 0 * Infinity = NaN whenever the small part is negative.
 */
function expMinusSquare(x: number, h: number, c: number): number {
  const z = Math.fround(x)
  const u = h * (z * z)
  if (u > EXP_UNDERFLOW) return 0
  return Math.exp(-u - 0.5625) * Math.exp(h * ((z - x) * (z + x)) + c)
}

/** erfc(x) for x in [1.25, 28): exp(-x^2) erfcx(x), with erfcx(x) = exp(-0.5625 + R / S) / x folded into the exponential. */
function erfcTail(x: number): number {
  return expMinusSquare(x, 1, erfcTailRatio(x)) / x
}

export function erf(x: number): number {
  if (Number.isNaN(x)) return Number.NaN
  const a = Math.abs(x)
  let v: number
  if (a < 0.84375) {
    if (a < ERF_TINY) return a < ERF_DENORMAL ? 0.125 * (8 * x + EFX8 * x) : x + EFX * x
    return x + x * erfSmallRatio(x)
  }
  if (a < 1.25) v = ERX + erfNearOne(a - 1)
  else if (a >= 6) v = 1
  else v = 1 - erfcTail(a)
  return x < 0 ? -v : v
}

export function erfc(x: number): number {
  if (Number.isNaN(x)) return Number.NaN
  const a = Math.abs(x)
  if (a < 0.84375) {
    // Below 1/4 erf(x) is small; above, 1/2 - (x - 1/2 + x R) keeps the digits that 1 - (x + x R) would lose.
    const xr = x * erfSmallRatio(x)
    return x < 0.25 ? 1 - (x + xr) : 0.5 - (xr + (x - 0.5))
  }
  if (a < 1.25) {
    const pq = erfNearOne(a - 1)
    return x > 0 ? 1 - ERX - pq : 1 + (ERX + pq)
  }
  if (x > 0) return x < 28 ? erfcTail(x) : 0
  return a < 6 ? 2 - erfcTail(a) : 2
}

// The derivative of erfcx switches to the continued fraction at 1/2, where it converges in a few hundred terms; below, it is
// formed from erfcx directly.
const ERFC_THRESHOLD = 0.5

/** exp(x^2) with x^2 formed exactly above 1 in size, as {@link expMinusSquare} does: rounding x^2 costs x^2 eps in relative error. */
function expSquare(x: number): number {
  if (Math.abs(x) < 1) return Math.exp(x * x)
  const z = Math.fround(x)
  return Math.exp(z * z) * Math.exp((x - z) * (x + z))
}

/**
 * Scaled complementary error function e^{x^2} erfc(x), stable for large positive x. From 5/4 on it is FDLIBM's rational form
 * of erfc with the exponential of -x^2 left out, exp(R(1 / x^2) / S(1 / x^2) - 0.5625) / x (valid up to Infinity: the fit is
 * exact at 1 / x^2 = 0); below, exp(x^2) times erfc(x), which overflows from x = -26.63 on.
 */
export function erfcx(x: number): number {
  if (Number.isNaN(x)) return Number.NaN
  if (x === Infinity) return 0
  if (x >= 1.25) return Math.exp(erfcTailRatio(x) - 0.5625) / x
  if (x < -26.7) return Infinity
  return expSquare(x) * erfc(x)
}

/** d/dx erfcx(x) = 2 x erfcx(x) - 2 / sqrt(pi), without the cancellation of that formula for large x. */
export function erfcxPrime(x: number): number {
  if (Number.isNaN(x)) return Number.NaN
  if (x >= ERFC_THRESHOLD) {
    // With K = x + (1/2) / K2: 2 x / (sqrt(pi) K) - 2 / sqrt(pi) = -(2 / sqrt(pi)) (1/2) / (K2 K).
    const k2 = erfcFraction(x, 2)
    const k = x + 0.5 / k2
    return -(1 / SQRT_PI) / (k2 * k)
  }
  return 2 * x * erfcx(x) - 2 / SQRT_PI
}

export function ndtr(x: number): number {
  if (Number.isNaN(x)) return Number.NaN
  const t = -x / Math.SQRT2
  // In the lower tail, exp(-x^2 / 2) is formed from x itself (not from t = -x / sqrt 2, whose rounding the exponential
  // would amplify by x^2); the rational part is insensitive to that rounding.
  if (t >= 1.25) return t < 40 ? (0.5 * expMinusSquare(x, 0.5, erfcTailRatio(t))) / t : 0
  return 0.5 * erfc(t)
}

/** log of the normal CDF, accurate in the far lower tail through erfcx. */
export function logNdtr(x: number): number {
  if (x > 0) return Math.log1p(-ndtr(-x)) + 0 // + 0: log1p(-0) is -0
  if (x > -5) return Math.log(ndtr(x))
  if (x === Number.NEGATIVE_INFINITY) return Number.NEGATIVE_INFINITY
  const z = -x / Math.SQRT2
  return Math.log(0.5) + Math.log(erfcx(z)) - z * z
}

// Acklam's rational approximation of the normal quantile, refined by one Halley step with the accurate erfc.
const QA = [
  -39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239,
] as const
const QB = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572] as const
const QC = [
  -0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968,
  2.938163982698783,
] as const
const QD = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416] as const

function acklamTail(q: number): number {
  const [c0, c1, c2, c3, c4, c5] = QC
  const [d0, d1, d2, d3] = QD
  return (((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5) / ((((d0 * q + d1) * q + d2) * q + d3) * q + 1)
}

const MIN_NORMAL = 2.2250738585072014e-308

export function ndtri(p: number): number {
  if (Number.isNaN(p) || p < 0 || p > 1) return Number.NaN
  if (p === 0) return -Infinity
  if (p === 1) return Infinity
  let x: number
  if (p < 0.02425) x = acklamTail(Math.sqrt(-2 * Math.log(p)))
  else if (p > 1 - 0.02425) x = -acklamTail(Math.sqrt(-2 * Math.log(1 - p)))
  else {
    const [a0, a1, a2, a3, a4, a5] = QA
    const [b0, b1, b2, b3, b4] = QB
    const q = p - 0.5
    const r = q * q
    x =
      ((((((a0 * r + a1) * r + a2) * r + a3) * r + a4) * r + a5) * q) /
      (((((b0 * r + b1) * r + b2) * r + b3) * r + b4) * r + 1)
  }
  // Denormal p has too few bits for the residual ndtr(x) - p (and exp(x^2 / 2) overflows): Newton steps on log ndtr(x) -
  // log p instead, whose slope is the Mills-ratio form sqrt(2 / pi) / erfcx(-x / sqrt 2).
  if (p < MIN_NORMAL) {
    const logP = Math.log(p)
    for (let i = 0; i < 2; i++) x -= (logNdtr(x) - logP) / (Math.sqrt(2 / Math.PI) / erfcx(-x / Math.SQRT2))
    return x
  }
  // Halley steps on the residual in the tail that is computed accurately. Within 1/4 of 1/2 the residual is formed as
  // erf(x / sqrt 2) / 2 - (p - 1/2): p - 1/2 is exact and erf of a small argument keeps its relative accuracy, where
  // ndtr(x) - p carried an absolute error of 1e-16 (a relative error of 1e-16 / |p - 1/2| in x, 1e-9 at the middle).
  const central = Math.abs(p - 0.5) < 0.25
  for (let i = 0; i < 2; i++) {
    const e = central ? 0.5 * erf(x / Math.SQRT2) - (p - 0.5) : p < 0.5 ? ndtr(x) - p : -(ndtr(-x) - (1 - p))
    const u = e * SQRT_2PI * Math.exp((x * x) / 2)
    x -= u / (1 + (x * u) / 2)
  }
  return x
}

export function erfinv(y: number): number {
  if (y <= -1) return y === -1 ? -Infinity : Number.NaN
  if (y >= 1) return y === 1 ? Infinity : Number.NaN
  // (1 - y) / 2 is exact for y > 1/2, so the tail keeps its precision.
  if (y > 0.5) return -ndtri((1 - y) / 2) / Math.SQRT2
  if (y < -0.5) return ndtri((1 + y) / 2) / Math.SQRT2
  // (y + 1) / 2 keeps only the bits of y that fit beside 1, so the quantile route is accurate to 1e-16 / |y| (8e-8 relative
  // at 1e-10, 0 below 1e-16). Near 0 the Maclaurin series is exact; between, a Halley step on erf itself repairs the start.
  if (Math.abs(y) < 0.01) {
    const z = y * y
    const [c3, c5, c7, c9, c11] = ERFINV_SERIES
    return (SQRT_PI / 2) * y * (1 + z * (c3 + z * (c5 + z * (c7 + z * (c9 + z * c11)))))
  }
  let x = ndtri((y + 1) / 2) / Math.SQRT2
  const e = erf(x) - y
  x -= e / ((2 / SQRT_PI) * Math.exp(-x * x) + x * e)
  return x
}

// erfinv(y) = sqrt(pi) / 2 (y + c3 y^3 + c5 y^5 + ...), the coefficients being pi/12, 7 pi^2 / 480, 127 pi^3 / 40320, ...
const ERFINV_SERIES = [
  Math.PI / 12,
  (7 * Math.PI ** 2) / 480,
  (127 * Math.PI ** 3) / 40320,
  (4369 * Math.PI ** 4) / 5806080,
  (34807 * Math.PI ** 5) / 182476800,
] as const

export function erfcinv(y: number): number {
  if (y <= 0) return y === 0 ? Infinity : Number.NaN
  if (y >= 2) return y === 2 ? -Infinity : Number.NaN
  return -ndtri(y / 2) / Math.SQRT2
}

// ---------------------------------------------------------------------------------------------------------------------
// Gamma family

const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
  12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
] as const

function lanczosSum(z: number): number {
  let a = LANCZOS[0]
  for (let i = 1; i < 9; i++) a += (LANCZOS[i] ?? 0) / (z + i)
  return a
}

/**
 * sin(pi x) without the rounding of pi x: with n the integer nearest to x, r = x - n lies in [-1/2, 1/2] and is exact (the
 * subtraction of two doubles within a factor of two of each other, for every x), and sin(pi x) = (-1)^n sin(pi r). On that
 * range the rounding of pi r is a relative error, which the sine keeps (it is largest where the sine is largest), so the
 * result is accurate next to every integer, where a reduction to [-1, 1] lost digits (sinpi(-2.999999) was off by 4e-11).
 * Zero at the integers, NaN for NaN and the infinities.
 */
export function sinpi(x: number): number {
  const n = Math.round(x)
  const r = x - n
  if (r === 0) return 0
  const s = Math.sin(Math.PI * r)
  return Math.abs(n % 2) === 1 ? -s : s
}

/**
 * cos(pi x) without the rounding of pi x, reduced as {@link sinpi} is: cos(pi x) = (-1)^n cos(pi r) with r = x - n exact, and
 * for |r| above 1/4, where the cosine is small and the rounding of pi r would be a large relative error (cospi(0.500001) was
 * off by 5e-11), cos(pi |r|) = sin(pi (1/2 - |r|)) with the difference again exact. Zero at the half integers.
 */
export function cospi(x: number): number {
  const n = Math.round(x)
  const a = Math.abs(x - n)
  if (a === 0.5) return 0
  const c = a <= 0.25 ? Math.cos(Math.PI * a) : Math.sin(Math.PI * (0.5 - a))
  return Math.abs(n % 2) === 1 ? -c : c
}

// zeta(k) for k = 2, 3, ..., for the Taylor series of lgamma about 1 (computed on first use).
let zetaValues: number[] | undefined
function zetaInt(k: number): number {
  zetaValues ??= Array.from({ length: 64 }, (_, i) => (i < 2 ? Number.NaN : hurwitzZeta(i, 1)))
  return zetaValues[k] ?? 1
}

/** log Gamma(1 + z) for |z| <= 0.25 by its Taylor series (keeps relative accuracy at the zeros 1 and 2). */
export function lgamma1p(z: number): number {
  let sum = -EULER_GAMMA * z
  let pow = -z
  for (let k = 2; k < 64; k++) {
    pow *= -z
    const term = (zetaInt(k) * pow) / k
    sum += term
    if (Math.abs(term) <= EPS * Math.abs(sum)) break
  }
  return sum
}

/** log |Gamma(x)| (Lanczos, g = 7, Taylor series near 1 and 2, reflection below 0.5). */
export function lgamma(x: number): number {
  if (Number.isNaN(x)) return Number.NaN
  if (x === Infinity) return Infinity
  // |Gamma| tends to 0 towards -Infinity (scipy.special.gammaln gives -inf).
  if (x === -Infinity) return -Infinity
  if (x <= 0 && Number.isInteger(x)) return Infinity
  // pi / |sin(pi x)| overflows below 1.4e-308 although Gamma(x) = 1 / x (1 + O(x)) has a finite log there.
  if (Math.abs(x) < 1e-290) return -Math.log(Math.abs(x))
  if (x < 0.5) return Math.log(Math.PI / Math.abs(sinpi(x))) - lgamma(1 - x)
  if (x === 1 || x === 2) return 0
  if (Math.abs(x - 1) <= 0.25) return lgamma1p(x - 1)
  if (Math.abs(x - 2) <= 0.25) return lgamma1p(x - 2) + Math.log1p(x - 2)
  if (x >= 10) return stirling(x)
  const z = x - 1
  const t = z + 7.5
  return LOG_SQRT_2PI + (z + 0.5) * Math.log(t) - t + Math.log(lanczosSum(z))
}

export const factorial: (n: number) => number = factorialOf

export function gamma(x: number): number {
  if (Number.isNaN(x)) return Number.NaN
  if (Number.isInteger(x)) {
    // The pole at zero is signed by the zero (scipy: gamma(0) = inf, gamma(-0) = -inf).
    if (x === 0) return Object.is(x, -0) ? -Infinity : Infinity
    if (x < 0) return Number.NaN
    return x <= 171 ? factorial(x - 1) : Infinity
  }
  if (x < 0.5) {
    const g = gamma(1 - x)
    if (g === Infinity) {
      // Gamma(1 - x) overflows below x = -170.6 but Gamma(x) is a subnormal down to -183.4: through the logs.
      return gammaSign(x) * Math.exp(Math.log(Math.PI / Math.abs(sinpi(x))) - lgamma(1 - x))
    }
    return Math.PI / (sinpi(x) * g)
  }
  if (x > 171.62) return Infinity
  const z = x - 1
  const t = z + 7.5
  // Split the power so t^(z + 1/2) never overflows before the exponential brings it back.
  const half = t ** ((z + 0.5) / 2)
  return SQRT_2PI * half * (Math.exp(-t) * half) * lanczosSum(z)
}

/** Reciprocal gamma 1 / Gamma(x), zero at the poles. */
export function rgamma(x: number): number {
  if (x <= 0 && Number.isInteger(x)) return 0
  return 1 / gamma(x)
}

// Bernoulli numbers B_2, B_4, ..., B_24.
const BERNOULLI = [
  1 / 6,
  -1 / 30,
  1 / 42,
  -1 / 30,
  5 / 66,
  -691 / 2730,
  7 / 6,
  -3617 / 510,
  43867 / 798,
  -174611 / 330,
  854513 / 138,
  -236364091 / 2730,
] as const

export function digamma(x: number): number {
  if (Number.isNaN(x)) return Number.NaN
  // The pole at zero is signed by the zero (scipy: digamma(0) = -inf, digamma(-0) = inf).
  if (x === 0) return Object.is(x, -0) ? Infinity : -Infinity
  if (x <= 0 && Number.isInteger(x)) return Number.NaN
  if (x < 0) return digamma(1 - x) - (Math.PI * cospi(x)) / sinpi(x)
  let acc = 0
  let y = x
  while (y < 10) {
    acc -= 1 / y
    y += 1
  }
  // Asymptotic series psi(y) ~ ln y - 1/(2y) - sum B_2k / (2k y^2k).
  const inv2 = 1 / (y * y)
  let term = inv2
  let series = 0
  for (let k = 1; k <= 8; k++) {
    series += ((BERNOULLI[k - 1] ?? 0) / (2 * k)) * term
    term *= inv2
  }
  return acc + Math.log(y) - 0.5 / y - series
}

/**
 * The trigamma function psi'(x), the derivative of {@link digamma}, by the recurrence psi'(x) = psi'(x + 1) + 1 / x^2 up to
 * y >= 10, then the asymptotic series psi'(y) ~ 1/y + 1/(2 y^2) + sum B_2k / y^(2k+1) (the structure of `digamma`, a tenth of
 * the cost of the general Hurwitz zeta code); below zero through the reflection psi'(x) = pi^2 / sin^2(pi x) - psi'(1 - x),
 * whose two terms do not cancel. Poles (+Infinity from both sides) at the non-positive integers.
 */
export function trigamma(x: number): number {
  if (Number.isNaN(x)) return Number.NaN
  if (x <= 0 && Number.isInteger(x)) return Infinity
  if (x < 0) {
    // sin^2(pi x) = sin^2(pi (x - round(x))), the argument reduced to [-1/2, 1/2] exactly (the sign does not matter squared).
    const r = Math.PI / Math.sin(Math.PI * (x - Math.round(x)))
    return r * r - trigamma(1 - x)
  }
  let acc = 0
  let y = x
  while (y < 10) {
    const r = 1 / y
    acc += r * r
    y += 1
  }
  const inv = 1 / y
  const inv2 = inv * inv
  let series = 0
  for (let k = 8; k >= 1; k--) series = (series + (BERNOULLI[k - 1] ?? 0)) * inv2
  return acc + inv * (1 + 0.5 * inv + series)
}

// (2k)! / B_2k for the Euler-Maclaurin tail of the Hurwitz zeta function (Cephes zeta.c).
const ZETA_A: number[] = BERNOULLI.map((b, k) => factorial(2 * k + 2) / b)

/** x 2^e for any integer e, stepwise so that an intermediate never overflows or underflows when the result is finite. */
function ldexp(x: number, e: number): number {
  let r = x
  let k = e
  while (k < -1000) {
    r *= 2 ** -1000
    k += 1000
  }
  while (k > 1000) {
    r *= 2 ** 1000
    k -= 1000
  }
  return r * 2 ** k
}

/**
 * zeta(s, q) as [m, K] with zeta(s, q) = m 2^-K, for s > 1 and q > 0. K is 0 unless q^-s underflows (q^-s below 1e-300:
 * the first terms are then formed as (a^(-s/2^j) 2^k)^(2^j), each factor in range, with the exponents s / 2^j exact), so
 * that the Euler-Maclaurin tail q^(1-s) / (s - 1) is not lost although it is representable.
 */
function hurwitzParts(s: number, q: number): [number, number] {
  let j = 0
  let kk = 0
  if (Number.isFinite(q) && s * Math.log(q) > 690) {
    while ((s * Math.log(q)) / 2 ** j > 690) j += 1
    kk = Math.round((s * Math.log2(q)) / 2 ** j)
  }
  const scaled = kk !== 0
  const pw = (a: number): number => {
    if (!scaled) return a ** -s
    let f = a ** (-s / 2 ** j) * 2 ** kk
    for (let i = 0; i < j; i++) f *= f
    return f
  }
  const parts = (sum: number): [number, number] => [sum, kk * 2 ** j]
  let sum = pw(q)
  let a = q
  let b = 0
  let i = 0
  while (i < 9 || a <= 9) {
    i += 1
    a += 1
    b = pw(a)
    sum += b
    if (Math.abs(b / sum) < EPS) return parts(sum)
  }
  const w = a
  sum += (b * w) / (s - 1) - 0.5 * b
  let fac = 1
  let k = 0
  for (let jj = 0; jj < 12; jj++) {
    fac *= s + k
    b /= w
    const t = (fac * b) / (ZETA_A[jj] ?? Infinity)
    sum += t
    if (Math.abs(t / sum) < EPS) break
    k += 1
    fac *= s + k
    b /= w
    k += 1
  }
  return parts(sum)
}

/** Hurwitz zeta function zeta(s, q) = sum_{k >= 0} (k + q)^{-s}, for s > 1 and q > 0 (Euler-Maclaurin). */
export function hurwitzZeta(s: number, q: number): number {
  if (s === 1) return Infinity
  // The poles of the first term, and the limit of the sum as s grows (its smallest term q^-s wins).
  if (s > 1 && q <= 0 && Number.isInteger(q)) return Infinity
  if (s === Infinity) return q > 1 ? 0 : q === 1 ? 1 : q > 0 ? Infinity : Number.NaN
  if (s < 1 || q <= 0) return Number.NaN
  const [m, e] = hurwitzParts(s, q)
  return e === 0 ? m : ldexp(m, -e)
}

/** d/ds of the Hurwitz zeta function, by differentiating its Euler-Maclaurin evaluation term by term. */
export function hurwitzZetaDs(s: number, q: number): number {
  if (!(s > 1) || !(q > 0)) return Number.NaN
  let sum = q ** -s
  let dsum = -Math.log(q) * sum
  let a = q
  let b = 0
  let db = 0
  let i = 0
  while (i < 9 || a <= 9) {
    i += 1
    a += 1
    b = a ** -s
    db = -Math.log(a) * b
    sum += b
    dsum += db
    if (Math.abs(b / sum) < EPS && Math.abs(db) < EPS * Math.abs(dsum)) return dsum
  }
  const w = a
  dsum += (db * w) / (s - 1) - (b * w) / ((s - 1) * (s - 1)) - 0.5 * db
  sum += (b * w) / (s - 1) - 0.5 * b
  let fac = 1
  let dfac = 0
  let k = 0
  for (let j = 0; j < 12; j++) {
    dfac = dfac * (s + k) + fac
    fac *= s + k
    b /= w
    db /= w
    const t = (fac * b) / (ZETA_A[j] ?? Infinity)
    const dt = (dfac * b + fac * db) / (ZETA_A[j] ?? Infinity)
    sum += t
    dsum += dt
    if (Math.abs(t / sum) < EPS && Math.abs(dt) < EPS * Math.abs(dsum)) break
    k += 1
    dfac = dfac * (s + k) + fac
    fac *= s + k
    b /= w
    db /= w
    k += 1
  }
  return dsum
}

// Coefficients (lowest degree first) of R_n(c) = Q_n(c) / n!, where c = cot z and Q_n(c) = d^n cot z / dz^n:
// Q_0 = c and Q_(n+1) = -(1 + c^2) Q_n'(c), so R_(n+1) = -(1 + c^2) R_n'(c) / (n + 1) (the Taylor coefficients of cot).
const cotPolynomials: (readonly number[])[] = [[0, 1]]

function cotPolynomial(n: number): readonly number[] {
  for (let m = cotPolynomials.length; m <= n; m++) {
    const prev = cotPolynomials[m - 1] ?? []
    const d = prev.slice(1).map((c, i) => c * (i + 1))
    cotPolynomials.push([...d, 0, 0].map((_, j) => -((d[j] ?? 0) + (d[j - 2] ?? 0)) / m))
  }
  return cotPolynomials[n] ?? []
}

/**
 * psi^(n)(x) for even n >= 2 and negative non-integer x by the reflection psi^(n)(x) = psi^(n)(1 - x) - pi d^n/dx^n cot(pi x)
 * (n even), with the derivative of the cotangent a polynomial in cot(pi x): the cancellation between the poles around x
 * is then inside a polynomial that is small at the points between the poles.
 */
function polygammaReflected(n: number, x: number): number {
  const c = cospi(x) / sinpi(x)
  const poly = cotPolynomial(n)
  let r = 0
  for (let j = poly.length - 1; j >= 0; j--) r = r * c + (poly[j] ?? 0)
  // pi d^n/dx^n cot(pi x) = pi^(n+1) n! R_n(c); beyond the double range (n above 140) through the logs.
  if (r === 0) return polygamma(n, 1 - x)
  const direct = Math.PI ** (n + 1) * factorial(n) * r
  const cot = Number.isFinite(direct)
    ? direct
    : Math.sign(r) * Math.exp((n + 1) * Math.log(Math.PI) + lgamma(n + 1) + Math.log(Math.abs(r)))
  return polygamma(n, 1 - x) - cot
}

export function polygamma(n: number, x: number): number {
  if (!Number.isInteger(n) || n < 0 || Number.isNaN(x)) return Number.NaN
  if (n === 0) return digamma(x)
  if (n === 1) return trigamma(x)
  // At the poles: +Infinity from both sides for odd n; for even n only the limit from the right (x = 0) exists.
  if (x <= 0 && Number.isInteger(x)) return n % 2 === 1 ? Infinity : x === 0 ? -Infinity : Number.NaN
  // Even n at negative x: the recurrence below adds terms n! / y^(n+1) of both signs around the neighbouring poles, which
  // cancel to the last digits between the poles (wrong from n = 4, the sign wrong from n = 20, NaN at n = 170).
  if (x < 0 && n % 2 === 0) return polygammaReflected(n, x)
  // psi^(n)(x) = psi^(n)(x + 1) - (-1)^n n! / x^(n+1), applied until the argument is positive.
  let shift = 0
  let y = x
  while (y < 1) {
    shift -= ((n % 2 === 0 ? 1 : -1) * factorial(n)) / y ** (n + 1)
    y += 1
  }
  if (y !== x) return polygamma(n, y) + shift
  const sign = n % 2 === 1 ? 1 : -1
  const fact = factorial(n)
  const [m, e] = hurwitzParts(n + 1, x)
  if (e === 0 && Number.isFinite(fact)) return sign * fact * m
  // n! zeta(n + 1, x) with a factor out of range (zeta below 1e-300, or n! above 170!): combine the exponents first.
  const logFact = Number.isFinite(fact) ? Math.log(fact) : lgamma(n + 1)
  const ef = Math.floor(logFact / Math.LN2) + 1
  const mf = Math.exp(logFact - ef * Math.LN2)
  return sign * ldexp(mf * m, ef - e)
}

// Stirling series: lgamma(x) = (x - 1/2) ln x - x + ln sqrt(2 pi) + correction(x), for x >= 10.
export function stirlingCorrection(x: number): number {
  const inv2 = 1 / (x * x)
  let pow = 1 / x
  let sum = 0
  for (let k = 1; k <= 8; k++) {
    sum += ((BERNOULLI[k - 1] ?? 0) / (2 * k * (2 * k - 1))) * pow
    pow *= inv2
  }
  return sum
}

function stirling(x: number): number {
  return (x - 0.5) * Math.log(x) - x + LOG_SQRT_2PI + stirlingCorrection(x)
}

/** log |B(a, b)|, without the cancellation of three large log-gammas when an argument is large. */
/** psi(x + h) - psi(x), without cancellation when h is small relative to x. */
export function digammaDiff(x: number, h: number): number {
  if (Number.isNaN(x) || Number.isNaN(h)) return Number.NaN
  if (h === 0) return 0
  if (!(x > 0 && x + h > 0)) return digamma(x + h) - digamma(x)
  // Shift both arguments to at least 10: psi(y + n) = psi(y) + sum_{j<n} 1 / (y + j).
  let shift = 0
  let y = x
  while (Math.min(y, y + h) < 10) {
    shift += h / ((y + h) * y)
    y += 1
  }
  // Asymptotic series, differenced term by term: ln, 1/(2y) and y^{-2k} differences without cancellation.
  const r = Math.log1p(h / y)
  let series = r + h / (2 * y * (y + h))
  let pow = 1 / (y * y)
  for (let k = 1; k <= 8; k++) {
    series -= ((BERNOULLI[k - 1] ?? 0) / (2 * k)) * pow * Math.expm1(-2 * k * r)
    pow /= y * y
  }
  return series + shift
}

export function lbeta(a: number, b: number): number {
  if (a <= 0 || b <= 0) return lgamma(a) + lgamma(b) - lgamma(a + b)
  const lo = Math.min(a, b)
  const hi = Math.max(a, b)
  if (lo >= 10) {
    const corr = stirlingCorrection(lo) + stirlingCorrection(hi) - stirlingCorrection(lo + hi)
    return LOG_SQRT_2PI - 0.5 * Math.log(hi) + corr + (lo - 0.5) * Math.log(lo / (lo + hi)) - hi * Math.log1p(lo / hi)
  }
  if (hi >= 10) {
    // lgamma(hi) - lgamma(hi + lo) by the Stirling series.
    const corr = stirlingCorrection(hi) - stirlingCorrection(hi + lo)
    return lgamma(lo) + corr - (hi - 0.5) * Math.log1p(lo / hi) - lo * Math.log(hi + lo) + lo
  }
  return lgamma(a) + lgamma(b) - lgamma(a + b)
}

/** The sign of Gamma(x): positive above 0, and (-1)^ceil(-x) between the poles below it (x not a non-positive integer). */
function gammaSign(x: number): number {
  return x > 0 || Math.ceil(-x) % 2 === 0 ? 1 : -1
}

const isGammaPole = (x: number): boolean => x <= 0 && Number.isInteger(x)

/**
 * The beta function B(a, b) = Gamma(a) Gamma(b) / Gamma(a + b), signed: for a negative non-integer argument B is negative
 * between some poles, which exp(lbeta) (the log of |B|) does not carry. A product of gammas that would overflow is
 * reordered (Gamma(hi) / Gamma(a + b) first) for positive arguments, and beyond that B is sign * exp(lbeta).
 */
export function beta(a: number, b: number): number {
  const s = a + b
  if (a > 0 && b > 0 && s < 171) {
    const direct = gamma(a) * gamma(b)
    if (Number.isFinite(direct)) return direct / gamma(s)
    return (gamma(Math.max(a, b)) / gamma(s)) * gamma(Math.min(a, b))
  }
  if (a > 0 && b > 0) return Math.exp(lbeta(a, b))
  // A pole of an argument (B infinite or undefined) or of a + b (B = 0), and the non-finite arguments, keep the value of
  // the log route.
  if (isGammaPole(a) || isGammaPole(b) || isGammaPole(s) || !Number.isFinite(s)) return Math.exp(lbeta(a, b))
  if (Math.abs(a) <= 100 && Math.abs(b) <= 100 && Math.abs(s) <= 100) {
    const direct = (gamma(a) * gamma(b)) / gamma(s)
    if (Number.isFinite(direct) && direct !== 0) return direct
  }
  return gammaSign(a) * gammaSign(b) * gammaSign(s) * Math.exp(lbeta(a, b))
}

export function lbinom(n: number, k: number): number {
  // C(n, k) = 1 / ((n + 1) B(n - k + 1, k + 1)), with the accurate lbeta.
  if (n > -1 && k > -1 && n - k > -1) return -Math.log1p(n) - lbeta(n - k + 1, k + 1)
  return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
}

export function binom(n: number, k: number): number {
  if (Number.isInteger(n) && Number.isInteger(k) && n >= 0) {
    if (k < 0 || k > n) return 0
    const m = Math.min(k, n - k)
    if (m < 60 && n < 1e6) {
      let r = 1
      for (let i = 1; i <= m; i++) r = (r * (n - m + i)) / i
      return Math.round(r)
    }
  }
  return 1 / ((n + 1) * beta(n - k + 1, k + 1))
}

// ---------------------------------------------------------------------------------------------------------------------
// Zeta, exponential integrals, Lambert W

export function zeta(s: number): number {
  return hurwitzZeta(s, 1)
}

// 1/e as the sum of the double nearest to it and a correction: x + 1/e is then formed without the cancellation that costs
// 16 digits next to the branch point.
const INV_E_HI = 0.36787944117144233
const INV_E_LO = -1.2428753672788363e-17

// Coefficients of W(x) = -1 + p - p^2 / 3 + 11 p^3 / 72 - ... with p = sqrt(2 (e x + 1)) (Corless et al. 1996, eq. 4.22).
const LAMBERT_BRANCH = [
  -1,
  1,
  -1 / 3,
  11 / 72,
  -43 / 540,
  769 / 17280,
  -221 / 8505,
  680863 / 43545600,
  -1963 / 204120,
  226287557 / 37623398400,
] as const

/** Lambert W on the principal branch (W >= -1), by Halley iteration (the series in p next to the branch point -1/e). */
export function lambertW(x: number): number {
  if (x < -INV_E_HI) return Number.NaN
  if (x === Infinity) return Infinity
  if (x === -INV_E_HI) return -1
  if (x === 0) return 0
  let w: number
  if (x < -0.25) {
    // e x + 1 = e (x + 1/e), with x + 1/e exact: x + INV_E_HI is exact (Sterbenz), INV_E_LO the rest of 1/e.
    const p = Math.sqrt(2 * Math.E * (x + INV_E_HI + INV_E_LO))
    if (p < 0.02) {
      let sum = 0
      for (let k = LAMBERT_BRANCH.length - 1; k >= 0; k--) sum = sum * p + (LAMBERT_BRANCH[k] ?? 0)
      return sum
    }
    w = -1 + p
  } else if (x < 1) w = x
  else w = Math.log(x) - Math.log(Math.log(x) + 1)
  for (let i = 0; i < 100; i++) {
    const ew = Math.exp(w)
    const f = w * ew - x
    let step = f / (ew * (w + 1) - ((w + 2) * f) / (2 * w + 2))
    // (w + 2) f overflows for x above 3e307: divide through by exp(w) first.
    if (step === 0 && f !== 0) {
      const r = w - x / ew
      step = r / (w + 1 - ((w + 2) * r) / (2 * w + 2))
    }
    w -= step
    if (Math.abs(step) <= EPS * (1 + Math.abs(w))) break
  }
  return w
}

/** Exponential integral E_n(x) (Numerical Recipes expint). */
export function expn(n: number, x: number): number {
  if (n < 0 || x < 0 || (x === 0 && n <= 1)) return n >= 0 && x === 0 ? Infinity : Number.NaN
  if (n === 0) return Math.exp(-x) / x
  if (x === 0) return 1 / (n - 1)
  const nm1 = n - 1
  if (x > 1) {
    let b = x + n
    let c = 1 / TINY
    let d = 1 / b
    let h = d
    for (let i = 1; i < 100000; i++) {
      const a = -i * (nm1 + i)
      b += 2
      d = 1 / (a * d + b)
      c = b + a / c
      const del = c * d
      h *= del
      if (Math.abs(del - 1) < EPS) break
    }
    return h * Math.exp(-x)
  }
  let ans = nm1 !== 0 ? 1 / nm1 : -Math.log(x) - EULER_GAMMA
  let fact = 1
  for (let i = 1; i < 100000; i++) {
    fact *= -x / i
    let del: number
    if (i !== nm1) del = -fact / (i - nm1)
    else {
      let psi = -EULER_GAMMA
      for (let ii = 1; ii <= nm1; ii++) psi += 1 / ii
      del = fact * (-Math.log(x) + psi)
    }
    ans += del
    if (Math.abs(del) < Math.abs(ans) * EPS) break
  }
  return ans
}

/** Exponential integral Ei(x) (series for small |x|, asymptotic for large x; E_1 for negative x). */
export function expi(x: number): number {
  if (x === 0) return -Infinity
  if (x < 0) return -expn(1, -x)
  if (x < -Math.log(EPS)) {
    let sum = 0
    let fact = 1
    for (let k = 1; k < 1000; k++) {
      fact *= x / k
      const term = fact / k
      sum += term
      if (term < EPS * sum) break
    }
    return sum + Math.log(x) + EULER_GAMMA
  }
  let sum = 0
  let term = 1
  for (let k = 1; k < 1000; k++) {
    const prev = term
    term *= k / x
    if (term < EPS) break
    if (term >= prev) {
      term = prev
      break
    }
    sum += term
  }
  // exp(x) overflows from 709.78 although Ei(x) is representable to 716.3: split it, dividing in between.
  if (x > 700) return Math.exp(x / 2) * ((1 + sum) / x) * Math.exp(x / 2)
  return (Math.exp(x) * (1 + sum)) / x
}
