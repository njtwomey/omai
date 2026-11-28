// FFT kernels on Float64Array pairs. A plan per length holds mixed-radix passes (radix 4, 2, 3 and 5, and a generic
// pass for other odd primes) in the self-sorting Stockham order of pocketfft, which numpy uses; a length with a large
// prime factor goes through Bluestein's chirp-z algorithm on a 2-3-5 smooth length instead. Real transforms of even
// length run as a complex transform of half the length with an O(n) untangling step. Plans are kept in a bounded cache.

/**
 * [cos(2 pi m / n), sin(2 pi m / n)] for an integer m, from an angle reduced to [0, pi / 4] by the symmetries of the
 * circle, so each root is within about an ulp and exact at multiples of pi / 2.
 */
export function rootOfUnity(m: number, n: number): [number, number] {
  const k = ((m % n) + n) % n
  // 4 k = q n + r with 0 <= r < n: the angle is (pi / 2) (q + r / n).
  const q = Math.floor((4 * k) / n)
  const r = 4 * k - q * n
  const a = (Math.PI / 2) * ((2 * r <= n ? r : n - r) / n)
  const x = 2 * r <= n ? Math.cos(a) : Math.sin(a)
  const y = 2 * r <= n ? Math.sin(a) : Math.cos(a)
  if (q === 0) return [x, y]
  if (q === 1) return [-y, x]
  if (q === 2) return [-x, -y]
  return [y, -x]
}

function unitRootInto(m: number, n: number, c: Float64Array, s: Float64Array, at: number): void {
  const [x, y] = rootOfUnity(m, n)
  c[at] = x
  s[at] = y
}

/** The smallest length at least `target` whose prime factors are all among `primes`. */
export function smoothLength(target: number, primes: readonly number[]): number {
  for (let n = Math.max(1, Math.ceil(target)); ; n++) {
    let m = n
    for (const p of primes) while (m % p === 0) m /= p
    if (m === 1) return n
  }
}

/** One pass of the mixed-radix transform: `radix`-point butterflies over `l1` groups of `ido` interleaved lines. */
interface Pass {
  readonly radix: number
  readonly l1: number
  readonly ido: number
  /** The twiddle exp(+2 pi i j l1 i / n) of output j >= 1 at position i, at (j - 1) * ido + i. */
  readonly wr: Float64Array
  readonly wi: Float64Array
  /** For the generic pass: the roots of order `radix` and scratch for the sums and differences of mirrored inputs. */
  readonly cr: Float64Array
  readonly ci: Float64Array
  readonly sr: Float64Array
  readonly si: Float64Array
  readonly dr: Float64Array
  readonly di: Float64Array
}

/** Bluestein's algorithm for one length: the chirp, the transform of its padded conjugate, and scratch space. */
interface Chirp {
  readonly m: number
  readonly inner: Plan
  /** w_k = exp(-i pi k^2 / n). */
  readonly wr: Float64Array
  readonly wi: Float64Array
  /** The transform of conj(w) wrapped to length m, divided by m. */
  readonly br: Float64Array
  readonly bi: Float64Array
  readonly ar: Float64Array
  readonly ai: Float64Array
}

/**
 * Everything a complex transform of one length needs: its passes or its Bluestein chirp, a scratch pair for the passes
 * and a line pair for the drivers below (a line gathered from a strided axis).
 */
interface Plan {
  readonly n: number
  readonly passes: readonly Pass[]
  readonly chirp: Chirp | undefined
  readonly sr: Float64Array
  readonly si: Float64Array
  readonly lr: Float64Array
  readonly li: Float64Array
  readonly size: number
}

/**
 * A real transform of even length n: the complex plan of n / 2, the roots exp(2 pi i k / n) for k < n / 2, the packed
 * line z (n / 2), and a half spectrum (n / 2 + 1) for the inverse driver below.
 */
interface RealPlan {
  readonly n: number
  readonly half: Plan
  readonly c: Float64Array
  readonly s: Float64Array
  readonly zr: Float64Array
  readonly zi: Float64Array
  readonly gr: Float64Array
  readonly gi: Float64Array
  readonly size: number
}

const EMPTY = new Float64Array(0)

/** The radices of Bluestein's inner transform. */
const SMOOTH = [2, 3, 5] as const

/** The factors of n in pocketfft's order: a 2 (if any is left over), the 4s, then odd primes ascending. */
function factorise(n: number): number[] {
  const out: number[] = []
  let rest = n
  while (rest % 4 === 0) {
    out.push(4)
    rest /= 4
  }
  if (rest % 2 === 0) {
    out.unshift(2)
    rest /= 2
  }
  for (let p = 3; p * p <= rest; p += 2) {
    while (rest % p === 0) {
      out.push(p)
      rest /= p
    }
  }
  if (rest > 1) out.push(rest)
  return out
}

/** pocketfft's estimate of the work of the mixed-radix transform of length n (radices above 5 cost 10% more). */
function costGuess(n: number): number {
  let cost = 0
  for (const f of factorise(n)) cost += f === 4 ? 4 : f <= 5 ? f : 1.1 * f
  return cost * n
}

/** Whether Bluestein's algorithm beats the generic pass for the large prime factors of n (pocketfft's rule). */
function useChirp(n: number): boolean {
  if (n < 50) return false
  const factors = factorise(n)
  const largest = factors.reduce((a, b) => Math.max(a, b), 1)
  if (largest * largest <= n) return false
  return 2 * 1.5 * costGuess(smoothLength(2 * n - 1, SMOOTH)) < costGuess(n)
}

function makePass(radix: number, l1: number, ido: number, n: number): Pass {
  const wr = new Float64Array((radix - 1) * ido)
  const wi = new Float64Array((radix - 1) * ido)
  for (let j = 1; j < radix; j++) {
    for (let i = 0; i < ido; i++) unitRootInto(j * l1 * i, n, wr, wi, (j - 1) * ido + i)
  }
  const generic = radix > 5
  const cr = generic ? new Float64Array(radix) : EMPTY
  const ci = generic ? new Float64Array(radix) : EMPTY
  if (generic) for (let k = 0; k < radix; k++) unitRootInto(k, radix, cr, ci, k)
  const half = generic ? (radix + 1) >> 1 : 0
  return {
    radix,
    l1,
    ido,
    wr,
    wi,
    cr,
    ci,
    sr: new Float64Array(half),
    si: new Float64Array(half),
    dr: new Float64Array(half),
    di: new Float64Array(half),
  }
}

function makeChirp(n: number): Chirp {
  const m = smoothLength(2 * n - 1, SMOOTH)
  const inner = planFor(m)
  const wr = new Float64Array(n)
  const wi = new Float64Array(n)
  // exp(-i pi k^2 / n) = exp(-2 pi i (k^2 mod 2n) / 2n), with k^2 reduced so the angle stays small and exact.
  for (let k = 0; k < n; k++) {
    unitRootInto((k * k) % (2 * n), 2 * n, wr, wi, k)
    wi[k] = -(wi[k] ?? 0)
  }
  const br = new Float64Array(m)
  const bi = new Float64Array(m)
  for (let k = 0; k < n; k++) {
    const r = (wr[k] ?? 0) / m
    const i = -(wi[k] ?? 0) / m
    br[k] = r
    bi[k] = i
    if (k > 0) {
      br[m - k] = r
      bi[m - k] = i
    }
  }
  transform(inner, br, bi, -1, 1)
  return { m, inner, wr, wi, br, bi, ar: new Float64Array(m), ai: new Float64Array(m) }
}

function makePlan(n: number): Plan {
  if (n > 1 && useChirp(n)) {
    const chirp = makeChirp(n)
    const lr = new Float64Array(n)
    const li = new Float64Array(n)
    return { n, passes: [], chirp, sr: EMPTY, si: EMPTY, lr, li, size: 6 * chirp.m + 4 * n }
  }
  const passes: Pass[] = []
  let l1 = 1
  let size = 4 * n
  for (const radix of factorise(n)) {
    const ido = n / (l1 * radix)
    const pass = makePass(radix, l1, ido, n)
    passes.push(pass)
    size += pass.wr.length * 2
    l1 *= radix
  }
  const scratch = { sr: new Float64Array(n), si: new Float64Array(n), lr: new Float64Array(n), li: new Float64Array(n) }
  return { n, passes, chirp: undefined, ...scratch, size }
}

// Plans by length, dropped all at once past a budget of entries or of float64 values held (about 32 MB).
const plans = new Map<number, Plan>()
const realPlans = new Map<number, RealPlan>()
let held = 0

function remember<T extends { readonly size: number }>(cache: Map<number, T>, n: number, value: T): T {
  if (plans.size + realPlans.size >= 64 || held + value.size > 4_000_000) {
    plans.clear()
    realPlans.clear()
    held = 0
  }
  cache.set(n, value)
  held += value.size
  return value
}

function planFor(n: number): Plan {
  return plans.get(n) ?? remember(plans, n, makePlan(n))
}

function realPlanFor(n: number): RealPlan {
  const found = realPlans.get(n)
  if (found !== undefined) return found
  const half = n / 2
  const c = new Float64Array(half)
  const s = new Float64Array(half)
  for (let k = 0; k < half; k++) unitRootInto(k, n, c, s, k)
  const plan = {
    n,
    half: planFor(half),
    c,
    s,
    zr: new Float64Array(half),
    zi: new Float64Array(half),
    gr: new Float64Array(half + 1),
    gi: new Float64Array(half + 1),
    size: 6 * half,
  }
  return remember(realPlans, n, plan)
}

function pass2(p: Pass, xr: Float64Array, xi: Float64Array, yr: Float64Array, yi: Float64Array, sign: number): void {
  const { l1, ido, wr, wi } = p
  const ldo = l1 * ido
  for (let k = 0; k < l1; k++) {
    for (let i = 0; i < ido; i++) {
      const a = i + 2 * ido * k
      const b = a + ido
      const ar = xr[a] ?? 0
      const ai = xi[a] ?? 0
      const br = xr[b] ?? 0
      const bi = xi[b] ?? 0
      const o = i + ido * k
      yr[o] = ar + br
      yi[o] = ai + bi
      const ur = ar - br
      const ui = ai - bi
      if (ido === 1) {
        yr[o + ldo] = ur
        yi[o + ldo] = ui
      } else {
        const c = wr[i] ?? 1
        const s = sign * (wi[i] ?? 0)
        yr[o + ldo] = ur * c - ui * s
        yi[o + ldo] = ur * s + ui * c
      }
    }
  }
}

function pass3(p: Pass, xr: Float64Array, xi: Float64Array, yr: Float64Array, yi: Float64Array, sign: number): void {
  const { l1, ido, wr, wi } = p
  const ldo = l1 * ido
  const h = sign * (Math.sqrt(3) / 2)
  for (let k = 0; k < l1; k++) {
    for (let i = 0; i < ido; i++) {
      const a = i + 3 * ido * k
      const x0r = xr[a] ?? 0
      const x0i = xi[a] ?? 0
      const x1r = xr[a + ido] ?? 0
      const x1i = xi[a + ido] ?? 0
      const x2r = xr[a + 2 * ido] ?? 0
      const x2i = xi[a + 2 * ido] ?? 0
      const tr = x1r + x2r
      const ti = x1i + x2i
      const mr = x0r - 0.5 * tr
      const mi = x0i - 0.5 * ti
      const dr = h * (x1r - x2r)
      const di = h * (x1i - x2i)
      const o = i + ido * k
      yr[o] = x0r + tr
      yi[o] = x0i + ti
      const u1r = mr - di
      const u1i = mi + dr
      const u2r = mr + di
      const u2i = mi - dr
      if (ido === 1) {
        yr[o + ldo] = u1r
        yi[o + ldo] = u1i
        yr[o + 2 * ldo] = u2r
        yi[o + 2 * ldo] = u2i
      } else {
        const c1 = wr[i] ?? 1
        const s1 = sign * (wi[i] ?? 0)
        const c2 = wr[ido + i] ?? 1
        const s2 = sign * (wi[ido + i] ?? 0)
        yr[o + ldo] = u1r * c1 - u1i * s1
        yi[o + ldo] = u1r * s1 + u1i * c1
        yr[o + 2 * ldo] = u2r * c2 - u2i * s2
        yi[o + 2 * ldo] = u2r * s2 + u2i * c2
      }
    }
  }
}

function pass4(p: Pass, xr: Float64Array, xi: Float64Array, yr: Float64Array, yi: Float64Array, sign: number): void {
  const { l1, ido, wr, wi } = p
  const ldo = l1 * ido
  for (let k = 0; k < l1; k++) {
    for (let i = 0; i < ido; i++) {
      const a = i + 4 * ido * k
      const x0r = xr[a] ?? 0
      const x0i = xi[a] ?? 0
      const x1r = xr[a + ido] ?? 0
      const x1i = xi[a + ido] ?? 0
      const x2r = xr[a + 2 * ido] ?? 0
      const x2i = xi[a + 2 * ido] ?? 0
      const x3r = xr[a + 3 * ido] ?? 0
      const x3i = xi[a + 3 * ido] ?? 0
      const t0r = x0r + x2r
      const t0i = x0i + x2i
      const t1r = x0r - x2r
      const t1i = x0i - x2i
      const t2r = x1r + x3r
      const t2i = x1i + x3i
      // sign i (x1 - x3), the odd terms turned by the quarter root.
      const t3r = -sign * (x1i - x3i)
      const t3i = sign * (x1r - x3r)
      const o = i + ido * k
      yr[o] = t0r + t2r
      yi[o] = t0i + t2i
      const u1r = t1r + t3r
      const u1i = t1i + t3i
      const u2r = t0r - t2r
      const u2i = t0i - t2i
      const u3r = t1r - t3r
      const u3i = t1i - t3i
      if (ido === 1) {
        yr[o + ldo] = u1r
        yi[o + ldo] = u1i
        yr[o + 2 * ldo] = u2r
        yi[o + 2 * ldo] = u2i
        yr[o + 3 * ldo] = u3r
        yi[o + 3 * ldo] = u3i
      } else {
        const c1 = wr[i] ?? 1
        const s1 = sign * (wi[i] ?? 0)
        const c2 = wr[ido + i] ?? 1
        const s2 = sign * (wi[ido + i] ?? 0)
        const c3 = wr[2 * ido + i] ?? 1
        const s3 = sign * (wi[2 * ido + i] ?? 0)
        yr[o + ldo] = u1r * c1 - u1i * s1
        yi[o + ldo] = u1r * s1 + u1i * c1
        yr[o + 2 * ldo] = u2r * c2 - u2i * s2
        yi[o + 2 * ldo] = u2r * s2 + u2i * c2
        yr[o + 3 * ldo] = u3r * c3 - u3i * s3
        yi[o + 3 * ldo] = u3r * s3 + u3i * c3
      }
    }
  }
}

const C1 = Math.cos((2 * Math.PI) / 5)
const C2 = Math.cos((4 * Math.PI) / 5)
const S1 = Math.sin((2 * Math.PI) / 5)
const S2 = Math.sin((4 * Math.PI) / 5)

function pass5(p: Pass, xr: Float64Array, xi: Float64Array, yr: Float64Array, yi: Float64Array, sign: number): void {
  const { l1, ido, wr, wi } = p
  const ldo = l1 * ido
  const s1 = sign * S1
  const s2 = sign * S2
  for (let k = 0; k < l1; k++) {
    for (let i = 0; i < ido; i++) {
      const a = i + 5 * ido * k
      const x0r = xr[a] ?? 0
      const x0i = xi[a] ?? 0
      const x1r = xr[a + ido] ?? 0
      const x1i = xi[a + ido] ?? 0
      const x2r = xr[a + 2 * ido] ?? 0
      const x2i = xi[a + 2 * ido] ?? 0
      const x3r = xr[a + 3 * ido] ?? 0
      const x3i = xi[a + 3 * ido] ?? 0
      const x4r = xr[a + 4 * ido] ?? 0
      const x4i = xi[a + 4 * ido] ?? 0
      const t1r = x1r + x4r
      const t1i = x1i + x4i
      const t2r = x2r + x3r
      const t2i = x2i + x3i
      const d1r = x1r - x4r
      const d1i = x1i - x4i
      const d2r = x2r - x3r
      const d2i = x2i - x3i
      const a1r = x0r + C1 * t1r + C2 * t2r
      const a1i = x0i + C1 * t1i + C2 * t2i
      const a2r = x0r + C2 * t1r + C1 * t2r
      const a2i = x0i + C2 * t1i + C1 * t2i
      // i b for b = s1 d1 + s2 d2 and b = s2 d1 - s1 d2.
      const b1r = -(s1 * d1i + s2 * d2i)
      const b1i = s1 * d1r + s2 * d2r
      const b2r = -(s2 * d1i - s1 * d2i)
      const b2i = s2 * d1r - s1 * d2r
      const o = i + ido * k
      yr[o] = x0r + t1r + t2r
      yi[o] = x0i + t1i + t2i
      const u1r = a1r + b1r
      const u1i = a1i + b1i
      const u2r = a2r + b2r
      const u2i = a2i + b2i
      const u3r = a2r - b2r
      const u3i = a2i - b2i
      const u4r = a1r - b1r
      const u4i = a1i - b1i
      if (ido === 1) {
        yr[o + ldo] = u1r
        yi[o + ldo] = u1i
        yr[o + 2 * ldo] = u2r
        yi[o + 2 * ldo] = u2i
        yr[o + 3 * ldo] = u3r
        yi[o + 3 * ldo] = u3i
        yr[o + 4 * ldo] = u4r
        yi[o + 4 * ldo] = u4i
      } else {
        const c1 = wr[i] ?? 1
        const w1 = sign * (wi[i] ?? 0)
        const c2 = wr[ido + i] ?? 1
        const w2 = sign * (wi[ido + i] ?? 0)
        const c3 = wr[2 * ido + i] ?? 1
        const w3 = sign * (wi[2 * ido + i] ?? 0)
        const c4 = wr[3 * ido + i] ?? 1
        const w4 = sign * (wi[3 * ido + i] ?? 0)
        yr[o + ldo] = u1r * c1 - u1i * w1
        yi[o + ldo] = u1r * w1 + u1i * c1
        yr[o + 2 * ldo] = u2r * c2 - u2i * w2
        yi[o + 2 * ldo] = u2r * w2 + u2i * c2
        yr[o + 3 * ldo] = u3r * c3 - u3i * w3
        yi[o + 3 * ldo] = u3r * w3 + u3i * c3
        yr[o + 4 * ldo] = u4r * c4 - u4i * w4
        yi[o + 4 * ldo] = u4r * w4 + u4i * c4
      }
    }
  }
}

/** A pass for an odd radix above 5: the DFT of each group by its definition, pairing mirrored inputs (O(radix^2)). */
function passGeneric(
  p: Pass,
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  sign: number,
): void {
  const { radix, l1, ido, wr, wi, cr, ci, sr, si, dr, di } = p
  const ldo = l1 * ido
  const half = (radix - 1) >> 1
  for (let k = 0; k < l1; k++) {
    for (let i = 0; i < ido; i++) {
      const a = i + radix * ido * k
      const x0r = xr[a] ?? 0
      const x0i = xi[a] ?? 0
      let y0r = x0r
      let y0i = x0i
      for (let j = 1; j <= half; j++) {
        const pr = xr[a + j * ido] ?? 0
        const pi = xi[a + j * ido] ?? 0
        const qr = xr[a + (radix - j) * ido] ?? 0
        const qi = xi[a + (radix - j) * ido] ?? 0
        sr[j] = pr + qr
        si[j] = pi + qi
        dr[j] = pr - qr
        di[j] = pi - qi
        y0r += pr + qr
        y0i += pi + qi
      }
      const o = i + ido * k
      yr[o] = y0r
      yi[o] = y0i
      for (let q = 1; q <= half; q++) {
        let ar = x0r
        let ai = x0i
        let br = 0
        let bi = 0
        let idx = 0
        for (let j = 1; j <= half; j++) {
          idx += q
          if (idx >= radix) idx -= radix
          const c = cr[idx] ?? 0
          const s = ci[idx] ?? 0
          ar += c * (sr[j] ?? 0)
          ai += c * (si[j] ?? 0)
          br += s * (dr[j] ?? 0)
          bi += s * (di[j] ?? 0)
        }
        // y_q = a + sign i b and y_(radix - q) = a - sign i b.
        const uqr = ar - sign * bi
        const uqi = ai + sign * br
        const umr = ar + sign * bi
        const umi = ai - sign * br
        const oq = o + q * ldo
        const om = o + (radix - q) * ldo
        if (ido === 1) {
          yr[oq] = uqr
          yi[oq] = uqi
          yr[om] = umr
          yi[om] = umi
        } else {
          const tq = (q - 1) * ido + i
          const tm = (radix - q - 1) * ido + i
          const cq = wr[tq] ?? 1
          const sq = sign * (wi[tq] ?? 0)
          const cm = wr[tm] ?? 1
          const sm = sign * (wi[tm] ?? 0)
          yr[oq] = uqr * cq - uqi * sq
          yi[oq] = uqr * sq + uqi * cq
          yr[om] = umr * cm - umi * sm
          yi[om] = umr * sm + umi * cm
        }
      }
    }
  }
}

/** Bluestein: X_k = w_k sum_j (x_j w_j) conj(w_(k - j)), w_j = exp(-i pi j^2 / n), as a convolution of length m. */
function bluestein(chirp: Chirp, re: Float64Array, im: Float64Array, sign: number): void {
  const { m, inner, wr, wi, br, bi, ar, ai } = chirp
  const n = wr.length
  // The inverse transform is the conjugate of the forward transform of the conjugate.
  const flip = sign < 0 ? 1 : -1
  for (let k = 0; k < n; k++) {
    const xr = re[k] ?? 0
    const xi = flip * (im[k] ?? 0)
    const c = wr[k] ?? 0
    const s = wi[k] ?? 0
    ar[k] = xr * c - xi * s
    ai[k] = xr * s + xi * c
  }
  ar.fill(0, n)
  ai.fill(0, n)
  transform(inner, ar, ai, -1, 1)
  for (let k = 0; k < m; k++) {
    const xr = ar[k] ?? 0
    const xi = ai[k] ?? 0
    const c = br[k] ?? 0
    const s = bi[k] ?? 0
    ar[k] = xr * c - xi * s
    ai[k] = xr * s + xi * c
  }
  transform(inner, ar, ai, 1, 1)
  for (let k = 0; k < n; k++) {
    const xr = ar[k] ?? 0
    const xi = ai[k] ?? 0
    const c = wr[k] ?? 0
    const s = wi[k] ?? 0
    re[k] = xr * c - xi * s
    im[k] = flip * (xr * s + xi * c)
  }
}

/** In-place DFT of one line: sum_j x_j exp(sign 2 pi i k j / n), times scale. */
function transform(plan: Plan, re: Float64Array, im: Float64Array, sign: number, scale: number): void {
  const n = plan.n
  if (plan.chirp !== undefined) bluestein(plan.chirp, re, im, sign)
  else if (plan.passes.length > 0) {
    let xr = re
    let xi = im
    let yr = plan.sr
    let yi = plan.si
    for (const p of plan.passes) {
      if (p.radix === 4) pass4(p, xr, xi, yr, yi, sign)
      else if (p.radix === 2) pass2(p, xr, xi, yr, yi, sign)
      else if (p.radix === 3) pass3(p, xr, xi, yr, yi, sign)
      else if (p.radix === 5) pass5(p, xr, xi, yr, yi, sign)
      else passGeneric(p, xr, xi, yr, yi, sign)
      const tr = xr
      const ti = xi
      xr = yr
      xi = yi
      yr = tr
      yi = ti
    }
    if (xr !== re) {
      re.set(xr)
      im.set(xi)
    }
  }
  if (scale !== 1) {
    for (let k = 0; k < n; k++) {
      re[k] = (re[k] ?? 0) * scale
      im[k] = (im[k] ?? 0) * scale
    }
  }
}

/** The number of lines before and after an axis of a row-major shape. */
function around(shape: readonly number[], axis: number): { outer: number; inner: number } {
  let outer = 1
  let inner = 1
  for (let d = 0; d < axis; d++) outer *= shape[d] ?? 1
  for (let d = axis + 1; d < shape.length; d++) inner *= shape[d] ?? 1
  return { outer, inner }
}

/**
 * The complex DFT along one axis of row-major data: X_k = scale sum_j x_j exp(sign 2 pi i k j / n), into new arrays
 * (the inputs are only read). Lines along the last axis are transformed where they lie in the output.
 */
export function complexAxis(
  re: ArrayLike<number>,
  im: ArrayLike<number>,
  shape: readonly number[],
  axis: number,
  sign: number,
  scale: number,
): { re: Float64Array; im: Float64Array } {
  const n = shape[axis] ?? 1
  const { outer, inner } = around(shape, axis)
  const outRe = new Float64Array(re.length)
  const outIm = new Float64Array(re.length)
  const plan = planFor(n)
  if (inner === 1) {
    for (let k = 0; k < re.length; k++) {
      outRe[k] = re[k] ?? 0
      outIm[k] = im[k] ?? 0
    }
    if (outer === 1) transform(plan, outRe, outIm, sign, scale)
    else {
      for (let o = 0; o < outer; o++) {
        const lineRe = outRe.subarray(o * n, o * n + n)
        const lineIm = outIm.subarray(o * n, o * n + n)
        transform(plan, lineRe, lineIm, sign, scale)
      }
    }
    return { re: outRe, im: outIm }
  }
  const { lr, li } = plan
  for (let o = 0; o < outer; o++) {
    for (let i = 0; i < inner; i++) {
      const base = o * n * inner + i
      for (let k = 0, at = base; k < n; k++, at += inner) {
        lr[k] = re[at] ?? 0
        li[k] = im[at] ?? 0
      }
      transform(plan, lr, li, sign, scale)
      for (let k = 0, at = base; k < n; k++, at += inner) {
        outRe[at] = lr[k] ?? 0
        outIm[at] = li[k] ?? 0
      }
    }
  }
  return { re: outRe, im: outIm }
}

/**
 * The half spectrum of a real line of even length n, read from `x` at `base` with `stride`, written to `yr`, `yi` from
 * `out` with `step` (n / 2 + 1 bins, forward sign): the complex transform of z_j = x_2j + i x_2j+1 (n / 2 points),
 * untangled into the even and odd parts. The zero and Nyquist bins are scaled by `edge`, the others by `sr` (real
 * parts) and `si` (imaginary parts).
 */
function realForwardLine(
  plan: RealPlan,
  x: ArrayLike<number>,
  base: number,
  stride: number,
  yr: Float64Array,
  yi: Float64Array,
  out: number,
  step: number,
  scales: { readonly edge: number; readonly sr: number; readonly si: number },
): void {
  const { half, c, s, zr, zi } = plan
  const h = zr.length
  for (let j = 0, at = base; j < h; j++, at += 2 * stride) {
    zr[j] = x[at] ?? 0
    zi[j] = x[at + stride] ?? 0
  }
  transform(half, zr, zi, -1, 1)
  const { edge, sr, si } = scales
  const z0r = zr[0] ?? 0
  const z0i = zi[0] ?? 0
  yr[out] = edge * (z0r + z0i)
  yi[out] = 0
  yr[out + h * step] = edge * (z0r - z0i)
  yi[out + h * step] = 0
  for (let k = 1, at = out + step; k < h; k++, at += step) {
    // E = (Z_k + conj Z_(h - k)) / 2, O = (Z_k - conj Z_(h - k)) / 2i, X_k = E + exp(-2 pi i k / n) O.
    const ar = zr[k] ?? 0
    const ai = zi[k] ?? 0
    const br = zr[h - k] ?? 0
    const bi = -(zi[h - k] ?? 0)
    const er = 0.5 * (ar + br)
    const ei = 0.5 * (ai + bi)
    const or = 0.5 * (ai - bi)
    const oi = -0.5 * (ar - br)
    const wc = c[k] ?? 1
    const ws = s[k] ?? 0
    yr[at] = sr * (er + (or * wc + oi * ws))
    yi[at] = si * (ei + (oi * wc - or * ws))
  }
}

/**
 * The real line of even length n whose Hermitian spectrum has the half `xr`, `xi` (n / 2 + 1 bins, imaginary parts
 * of the first and last ignored), times `scale`, written to `y` from `base` with `stride`: one inverse complex
 * transform of n / 2 points.
 */
function realInverseLine(
  plan: RealPlan,
  xr: Float64Array,
  xi: Float64Array,
  y: Float64Array,
  base: number,
  stride: number,
  scale: number,
): void {
  const { half, c, s, zr, zi } = plan
  const h = zr.length
  for (let k = 0; k < h; k++) {
    // Z_k = (X_k + conj X_(h - k)) + i (X_k - conj X_(h - k)) exp(2 pi i k / n).
    const ar = xr[k] ?? 0
    const ai = k === 0 ? 0 : (xi[k] ?? 0)
    const br = xr[h - k] ?? 0
    const bi = k === 0 ? 0 : -(xi[h - k] ?? 0)
    const dr = ar - br
    const di = ai - bi
    const wc = c[k] ?? 1
    const ws = s[k] ?? 0
    const or = dr * wc - di * ws
    const oi = dr * ws + di * wc
    zr[k] = ar + br - oi
    zi[k] = ai + bi + or
  }
  transform(half, zr, zi, 1, 1)
  for (let j = 0, at = base; j < h; j++, at += 2 * stride) {
    y[at] = scale * (zr[j] ?? 0)
    y[at + stride] = scale * (zi[j] ?? 0)
  }
}

/**
 * Which bins a real forward transform returns: `half` (the n / 2 + 1 non-negative frequencies), `doubled` (the same
 * with the bins that have a mirror counted twice) or `full` (all n).
 */
export type RealForwardMode = 'half' | 'doubled' | 'full'

/**
 * How a real inverse transform reads its input: `half` (numpy's irfft), `halved` (the bins that have a mirror halved)
 * or `full` (n bins).
 */
export type RealInverseMode = 'half' | 'halved' | 'full'

/** Whether bin k of a length-n real spectrum has a distinct mirror n - k (not the zero or the Nyquist bin). */
const mirrored = (k: number, n: number): boolean => k > 0 && 2 * k !== n

/**
 * The DFT of real data along one axis: X_k = scale w_k sum_j x_j exp(sign 2 pi i k j / n), for k < n / 2 + 1 (`half`
 * with w = 1, `doubled` with w = 2 for bins with a mirror) or for every k (`full`, the Hermitian extension). Even
 * lengths run through a complex transform of half the length.
 */
export function realForwardAxis(
  x: ArrayLike<number>,
  shape: readonly number[],
  axis: number,
  sign: number,
  scale: number,
  mode: RealForwardMode,
): { re: Float64Array; im: Float64Array; shape: number[] } {
  const n = shape[axis] ?? 1
  const h = (n >> 1) + 1
  const width = mode === 'full' ? n : h
  const { outer, inner } = around(shape, axis)
  const outRe = new Float64Array(outer * width * inner)
  const outIm = new Float64Array(outer * width * inner)
  const realPlan = n % 2 === 0 ? realPlanFor(n) : undefined
  const plan = realPlan === undefined ? planFor(n) : undefined
  // The forward sign gives the spectrum, the inverse sign its conjugate (the input is real); bins with a mirror count
  // twice when `doubled`.
  const twice = mode === 'doubled' ? 2 : 1
  const scales = { edge: scale, sr: twice * scale, si: twice * (sign > 0 ? -scale : scale) }
  for (let o = 0; o < outer; o++) {
    for (let i = 0; i < inner; i++) {
      const base = o * n * inner + i
      const out = o * width * inner + i
      if (realPlan !== undefined) realForwardLine(realPlan, x, base, inner, outRe, outIm, out, inner, scales)
      else if (plan !== undefined) {
        const { lr, li } = plan
        for (let k = 0, at = base; k < n; k++, at += inner) lr[k] = x[at] ?? 0
        li.fill(0)
        transform(plan, lr, li, -1, 1)
        outRe[out] = scales.edge * (lr[0] ?? 0)
        for (let k = 1, at = out + inner; k < h; k++, at += inner) {
          outRe[at] = scales.sr * (lr[k] ?? 0)
          outIm[at] = scales.si * (li[k] ?? 0)
        }
      }
      // The Hermitian extension X_(n - k) = conj X_k.
      for (let k = h, at = out + h * inner; k < width; k++, at += inner) {
        outRe[at] = outRe[out + (n - k) * inner] ?? 0
        outIm[at] = -(outIm[out + (n - k) * inner] ?? 0)
      }
    }
  }
  const outShape = shape.slice()
  outShape[axis] = width
  return { re: outRe, im: outIm, shape: outShape }
}

/**
 * The real signal of length n along one axis from spectrum data: y_j = scale Re sum_k G_k exp(sign 2 pi i k j / n),
 * where the sum runs over the Hermitian extension of the half spectrum (`half`, numpy's irfft, which ignores the
 * imaginary parts of the zero and Nyquist bins), over the half spectrum alone (`halved`), or over n given bins
 * (`full`). Even lengths run through a complex transform of half the length.
 */
export function realInverseAxis(
  re: ArrayLike<number>,
  im: ArrayLike<number>,
  shape: readonly number[],
  axis: number,
  n: number,
  sign: number,
  scale: number,
  mode: RealInverseMode,
): { y: Float64Array; shape: number[] } {
  const len = shape[axis] ?? 1
  const h = (n >> 1) + 1
  const { outer, inner } = around(shape, axis)
  const out = new Float64Array(outer * n * inner)
  const realPlan = n % 2 === 0 ? realPlanFor(n) : undefined
  const plan = realPlan === undefined ? planFor(n) : undefined
  const conj = sign < 0 ? -1 : 1
  // The half spectrum to sum over, per line: the Hermitian part of n bins (whose sum is the real part of their sum),
  // the given bins halved where they have a mirror, or the given bins; conjugated for the forward sign. An odd length
  // builds it in the plan's line, which then takes the mirrored bins.
  const gr = realPlan !== undefined ? realPlan.gr : (plan as Plan).lr
  const gi = realPlan !== undefined ? realPlan.gi : (plan as Plan).li
  for (let o = 0; o < outer; o++) {
    for (let i = 0; i < inner; i++) {
      const base = o * len * inner + i
      const at = o * n * inner + i
      for (let k = 0; k < h; k++) {
        let r = re[base + k * inner] ?? 0
        let q = im[base + k * inner] ?? 0
        if (mode === 'full') {
          const m = k === 0 ? 0 : n - k
          r = 0.5 * (r + (re[base + m * inner] ?? 0))
          q = 0.5 * (q - (im[base + m * inner] ?? 0))
        } else if (mode === 'halved' && mirrored(k, n)) {
          r *= 0.5
          q *= 0.5
        }
        gr[k] = r
        gi[k] = conj * q
      }
      gi[0] = 0
      if (realPlan !== undefined) {
        gi[h - 1] = 0
        realInverseLine(realPlan, gr, gi, out, at, inner, scale)
      } else if (plan !== undefined) {
        // The full Hermitian spectrum of the odd length, in place: bins h .. n - 1 mirror bins 1 .. h - 1.
        for (let k = 1; k < h; k++) {
          gr[n - k] = gr[k] ?? 0
          gi[n - k] = -(gi[k] ?? 0)
        }
        transform(plan, gr, gi, 1, 1)
        for (let k = 0, to = at; k < n; k++, to += inner) out[to] = scale * (gr[k] ?? 0)
      }
    }
  }
  const outShape = shape.slice()
  outShape[axis] = n
  return { y: out, shape: outShape }
}
