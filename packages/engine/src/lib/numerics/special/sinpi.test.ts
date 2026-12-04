// The reduction of the argument in `sinpi` and `cospi` (to r = x - round(x) in [-1/2, 1/2], exact, then the sine or cosine of
// pi r, the cosine through sin(pi (1/2 - |r|)) above |r| = 1/4) against mpmath at 60 digits, next to every integer and half
// integer and out to 1e15; and what depends on them: the reflections of lgamma, gamma, digamma and the even polygammas at
// negative arguments, and the Bessel functions of negative non-integer order. The previous reduction, to [-1, 1], took the
// sine of a rounded pi r near the integers: sinpi(-2.999999) was off by 4e-11, sinpi(-10.999999999999) by 6e-5.
import { describe, expect, it } from 'vitest'
import { iv, jv } from './_bessel.ts'
import { cospi, digamma, gamma, lgamma, polygamma, sinpi } from './_kernels.ts'

function rel(got: number, ref: number): number {
  return ref === 0 ? Math.abs(got) : Math.abs(got - ref) / Math.abs(ref)
}

describe('sinpi and cospi', () => {
  // [x, mpmath.sinpi(x), mpmath.cospi(x)], x a double, the values rounded to a double.
  const rows: readonly (readonly [number, number, number])[] = [
    [-2.999999, -3.1415926540237508e-6, -0.9999999999950652],
    [-2.000001, -3.1415926540237508e-6, 0.9999999999950652],
    [-0.500001, -0.9999999999950652, -3.141592653674964e-6],
    [-0.499999, -0.9999999999950652, 3.1415926535005707e-6],
    [0.500001, 0.9999999999950652, -3.141592653674964e-6],
    [0.499999, 0.9999999999950652, 3.1415926535005707e-6],
    [0.999999, 3.141592653674964e-6, -0.9999999999950652],
    [1.000001, -3.141592653326177e-6, -0.9999999999950652],
    [1.499999, -0.9999999999950652, -3.141592653326177e-6],
    [1.500001, -0.9999999999950652, 3.141592653326177e-6],
    [2.999999, 3.1415926540237508e-6, -0.9999999999950652],
    [3.000001, -3.1415926540237508e-6, -0.9999999999950652],
    [0.1, 0.30901699437494745, 0.9510565162951535],
    [0.3, 0.8090169943749475, 0.5877852522924731],
    [0.7, 0.8090169943749475, -0.587785252292473],
    [1.3, -0.8090169943749475, -0.587785252292473],
    [-3.7, 0.8090169943749471, 0.5877852522924736],
    [7.25, -Math.SQRT1_2, -Math.SQRT1_2],
    [10.500000001, 1.0, -3.141592913526335e-9],
    [10.499999999, 1.0, 3.141592913526335e-9],
    [100.000001, 3.1415926456528668e-6, 0.9999999999950652],
    [-100.000001, -3.1415926456528668e-6, 0.9999999999950652],
    [100000.5000001, 0.9999999999999507, -3.1416165752261735e-7],
    [10000000000.25, Math.SQRT1_2, Math.SQRT1_2],
    [10000000000.5, 1.0, 0.0],
    [10000000001.125, -0.3826834323650898, -0.9238795325112867],
    [10000000000.999, 0.003139861766004636, -0.9999950706218959],
    [1000000000000000.5, 1.0, 0.0],
    [1000000000000000.2, Math.SQRT1_2, Math.SQRT1_2],
    [1000000000000001.0, 0.0, -1.0],
    [1000000000000001.5, -1.0, 0.0],
    [-10000000000.25, -Math.SQRT1_2, Math.SQRT1_2],
    [-1000000000000000.5, -1.0, 0.0],
    [4503599627370495.5, -1.0, 0.0],
    [123456789.98765433, -0.03877534815648453, 0.9992479534006279],
    [3.0, 0.0, -1.0],
    [-4.0, 0.0, 1.0],
    [2.5, 1.0, 0.0],
    [-0.5, -1.0, 0.0],
  ]

  it('match mpmath to two units in the last place next to every integer and half integer, and out to 1e15', () => {
    for (const [x, s, c] of rows) {
      expect(rel(sinpi(x), s), `sinpi(${x})`).toBeLessThanOrEqual(4.5e-16)
      expect(rel(cospi(x), c), `cospi(${x})`).toBeLessThanOrEqual(4.5e-16)
    }
  })

  it('are exactly zero at the integers (sine) and at the half integers (cosine), with the signs of mpmath', () => {
    for (const k of [-1e15, -7, -1, 0, 1, 2, 3, 1e10, 1e15 + 1]) expect(sinpi(k) === 0, `sinpi(${k})`).toBe(true)
    for (const k of [-1e15 - 0.5, -2.5, -0.5, 0.5, 1.5, 1e10 + 0.5, 1e15 + 0.5])
      expect(cospi(k) === 0, `cospi(${k})`).toBe(true)
    expect(cospi(1)).toBe(-1)
    expect(cospi(2)).toBe(1)
    expect(sinpi(0.5)).toBe(1)
    expect(sinpi(-0.5)).toBe(-1)
    expect(sinpi(1.5)).toBe(-1)
  })

  it('satisfy the symmetries exactly: odd sine, even cosine, period 2, half-period sign change', () => {
    for (const x of [0.1, 0.3, 0.7, 1.3, 2.999999, 7.25, 123.456]) {
      expect(sinpi(-x)).toBe(-sinpi(x))
      expect(cospi(-x)).toBe(cospi(x))
      expect(sinpi(x + 2)).toBeCloseTo(sinpi(x), 12)
      expect(cospi(x + 1)).toBeCloseTo(-cospi(x), 12)
    }
  })

  it('give NaN for NaN and the infinities', () => {
    for (const x of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(Number.isNaN(sinpi(x)), `sinpi(${x})`).toBe(true)
      expect(Number.isNaN(cospi(x)), `cospi(${x})`).toBe(true)
    }
  })
})

describe('the reflections at negative arguments', () => {
  // [x, mpmath digamma(x), log |gamma(x)|, polygamma(2, x)] at 60 digits.
  const rows: readonly (readonly [number, number, number, number])[] = [
    [-2.999999, -999998.7437395476, 12.023752344715612, -1.9999999991613322e18],
    [-2.000001, 1000000.9226416622, 13.122362454481664, 1.9999999991613322e18],
    [-0.500001, 0.03648103917596129, 1.2655120869991388, -0.8289900533270993],
    [-0.499999, 0.03649890878036246, 1.2655121599790868, -0.8286032351450258],
    [-0.75, -2.894120200042932, 1.5757045971498584, -124.58699919679619],
    [-1.25, 3.714139120213528, 1.3664317612369763, 123.72136678366236],
    [-6.999999, -999997.9842155874, 5.290351212402139, -1.9999999991613322e18],
    [-7.000001, 1000002.0154985433, 5.290347181119182, 1.9999999991613322e18],
    [-10.999999999999, -999911107317.8273, 10.128624373426186, -1.999466691331666e36],
    [-50.9999999, -9999995.941541184, -136.29149655106536, -1.999999929883417e21],
    [-100.5, 4.6151246013380645, -364.90096830942736, -9.802720262719757e-5],
    [-1234.9999, -9992.880442551605, -7552.017784414005, -2000000001506.1218],
  ]

  it('digamma, lgamma and the second polygamma match mpmath next to the poles and the half integers', () => {
    for (const [x, d, l, p] of rows) {
      expect(rel(digamma(x), d), `digamma(${x})`).toBeLessThan(2e-14)
      expect(rel(lgamma(x), l), `lgamma(${x})`).toBeLessThan(2e-14)
      expect(rel(polygamma(2, x), p), `polygamma(2, ${x})`).toBeLessThan(2e-14)
    }
  })

  // [x, mpmath gamma(x)].
  const gammaRows: readonly (readonly [number, number])[] = [
    [-2.999999, -166666.87599669705],
    [-2.000001, -499999.53853888006],
    [-0.500001, -3.544907572473281],
    [-10.999999999, -25.052106373814972],
    [-50.5, -1.449954393907748e-65],
  ]

  it('gamma matches mpmath next to the poles, to the accuracy of its Lanczos sum (2e-14 at -50.5)', () => {
    for (const [x, g] of gammaRows) expect(rel(gamma(x), g), `gamma(${x})`).toBeLessThan(1e-13)
  })

  // [v, x, mpmath besselj(v, x), mpmath besseli(v, x)]: negative non-integer orders go through sin(pi v) and cos(pi v).
  const besselRows: readonly (readonly [number, number, number, number])[] = [
    [-2.999999, 0.5, -0.002431603263517727, 0.002769234499402721],
    [-3.000001, 0.5, -0.0026958573314531226, 0.002520988861721593],
    [-2.999999, 5.0, -0.3648315224148003, 10.331156583610628],
    [-0.999999, 2.0, -0.5767245276842318, 1.5906381342956908],
    [-1.500001, 20.0, -0.1665212158265241, 41115755.79686645],
    [1.25, 50.0, -0.1117432171933552, 2.8866300750777663e20],
  ]

  it('Bessel functions of negative non-integer order next to an integer match mpmath', () => {
    for (const [v, x, j, i] of besselRows) {
      expect(rel(jv(v, x), j), `jv(${v}, ${x})`).toBeLessThan(2e-13)
      expect(rel(iv(v, x), i), `iv(${v}, ${x})`).toBeLessThan(2e-13)
    }
  })
})
