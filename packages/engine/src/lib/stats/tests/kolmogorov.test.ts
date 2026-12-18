import { describe, expect, it } from 'vitest'
import { kstwo, normal } from '../../dists/index.ts'
import { kolmogn, kolmognp } from '../../numerics/special/index.ts'
import { key, normal as normalDraws } from '../../random/index.ts'
import { add, item, mul, toFlat } from '../../tensor/index.ts'
import { kstest } from './distribution.ts'
import { ks2samp, ks2sampSf } from './two-sample.ts'

// Reference values from scipy.stats 1.x: kstwo(n).cdf, sf, pdf, ppf, isf, mean and var, and the statistic_location and
// statistic_sign of kstest and ks_2samp.
const SCIPY: Record<
  string,
  { cdf: number[]; sf: number[]; pdf: number[]; ppf: number[]; isf: number[]; mean: number; var: number }
> = {
  '5': {
    cdf: [0, 0, 0.03840000000000002, 0.33599999999999997, 0.80600625, 0.96992],
    sf: [1, 1, 0.9616, 0.664, 0.19399374999999996, 0.03008000000000001],
    pdf: [0, 0, 1.9200000000000008, 3.936000000009396, 1.9643749999906706, 0.4320000000000001],
    ppf: [0.2303205060723668, 0.3419118604444544, 0.5632751983660635],
    isf: [0.5632751983660635, 0.781368776856381],
    mean: 0.3583385977551129,
    var: 0.01199732935612921,
  },
  '20': {
    cdf: [
      2.3201961595312535e-8, 0.023744905407845036, 0.647279826376585, 0.9569329333414838, 0.9996755358859044,
      0.9999997951698835,
    ],
    sf: [
      0.9999999767980384, 0.976255094592155, 0.352720173623415, 0.04306706665851623, 0.00032446411409554644,
      2.0483011649719853e-7,
    ],
    pdf: [
      0.000018561569276250028, 2.186827808429257, 5.834916768776566, 1.0964841204380114, 0.013033806594143648,
      0.000012105271057229534,
    ],
    ppf: [0.12060691452203409, 0.17734150203326088, 0.2940753144343292],
    isf: [0.2940753144343292, 0.4208511889847508],
    mean: 0.1863289796611504,
    var: 0.0032869131595654744,
  },
  '200': {
    cdf: [0.31973745041282964, 0.9658896491968462, 0.9999998276728027, 1, 1, 1],
    sf: [
      0.6802625495871704, 0.03411035080315383, 1.7317874617308334e-7, 1.8482195753126875e-16, 1.7611929039602656e-37,
      2.2284451128877564e-69,
    ],
    pdf: [
      23.81066099439522, 2.7608683741163986, 0.000028211052267579362, 9.094947017729282e-12, 6.063298011819521e-12,
      1.316391854629299e-66,
    ],
    ppf: [0.03959404873549121, 0.057704935305234586, 0.09515787601831346],
    isf: [0.09515787601831346, 0.13680426597485784],
    mean: 0.06060844932102909,
    var: 0.00033781533439333983,
  },
}
const XS = [0.05, 0.1, 0.2, 0.3, 0.45, 0.6]
// scipy.integrate.quad of sf and 2 x sf between consecutive multiples of 1 / (2n) (epsrel 1e-13).
const MOMENTS: Record<string, readonly [number, number]> = {
  '5': [0.3583386666666667, 0.011997285685841269],
  '20': [0.18632897977926896, 0.00328691240632923],
  '200': [0.06060839721959527, 0.0003378192587371676],
}

describe('kstwo: the exact law of the one-sample Kolmogorov-Smirnov statistic', () => {
  for (const n of [5, 20, 200]) {
    const ref = SCIPY[String(n)] as (typeof SCIPY)[string]
    it(`matches scipy.stats.kstwo(${n})`, () => {
      const d = kstwo(n)
      expect(toFlat(d.cdf(XS))).toEqual(ref.cdf.map((v) => expect.closeTo(v, 12)))
      // The tail is compared relative to its size, as scipy computes it directly.
      for (const [i, v] of ref.sf.entries()) {
        const got = toFlat(d.sf(XS))[i] ?? Number.NaN
        expect(Math.abs(got - v)).toBeLessThanOrEqual(1e-10 * Math.max(Math.abs(v), 1e-300) + 1e-14)
      }
      // scipy's density is a five-point difference where there is no closed form; where it is not rounding noise
      // (density above 1e-6), ours agrees to 1e-6 relative.
      for (const [i, v] of ref.pdf.entries()) {
        if (v < 1e-6) continue
        expect(Math.abs(item(d.prob(XS[i] ?? 0)) / v - 1)).toBeLessThan(1e-6)
      }
      expect(toFlat(d.ppf([0.1, 0.5, 0.95]))).toEqual(ref.ppf.map((v) => expect.closeTo(v, 8)))
      expect(toFlat(d.isf([0.05, 0.001]))).toEqual(ref.isf.map((v) => expect.closeTo(v, 8)))
      // scipy's generic moments (quad of x pdf over [0, 1]) are within 1e-7; quad of the survival function between the
      // multiples of 1 / (2n), where the distribution function is a polynomial, gives MOMENTS to 1e-12.
      const [mean, variance] = MOMENTS[String(n)] as [number, number]
      expect(item(d.mean())).toBeCloseTo(ref.mean, 6)
      expect(item(d.mean())).toBeCloseTo(mean, 9)
      expect(item(d.variance())).toBeCloseTo(variance, 9)
    })
  }

  it('draws samples whose distribution function is the law', () => {
    const d = kstwo(10)
    const s = toFlat(d.sample({ words: [0, 1] } as never, [400]))
    const p = kstest(s, (v) => item(d.cdf(v))).pValue
    expect(p).toBeGreaterThan(0.001)
  })

  it('the special functions are the same law', () => {
    expect(item(kolmogn(20, 0.2))).toBeCloseTo((SCIPY['20'] as { cdf: number[] }).cdf[2] ?? 0, 12)
    expect(item(kolmognp(5, 0.2))).toBeCloseTo(1.92, 12)
    expect(() => kstwo(0)).toThrow(/positive integer/)
  })
})

describe('where the Kolmogorov-Smirnov statistic is attained', () => {
  const x = [-1.2, -0.3, 0.1, 0.6, 1.4]
  it('kstest gives scipy statistic_location and statistic_sign', () => {
    const two = kstest(x, normal())
    expect([two.statistic, two.statisticLocation, two.statisticSign]).toEqual([
      expect.closeTo(0.18208857781104737, 12),
      -0.3,
      -1,
    ])
    const greater = kstest(x, normal(), { alternative: 'greater' })
    expect([greater.statistic, greater.statisticLocation, greater.statisticSign]).toEqual([
      expect.closeTo(0.08493032977829179, 12),
      -1.2,
      1,
    ])
    const less = kstest(x, normal(), { alternative: 'less' })
    expect([less.statisticLocation, less.statisticSign]).toEqual([-0.3, -1])
  })

  it('ks2samp gives scipy statistic_location and statistic_sign', () => {
    const a = [0.1, 0.5, 0.9, 1.3, 2, 2.2]
    const b = [0.4, 1.1, 1.5, 2.5, 3]
    const cases = [
      ['two-sided', [0.3999999999999999, 2.2, 1, 0.6883116883116883]],
      ['greater', [0.3999999999999999, 2.2, 1, 0.35714285714285715]],
      ['less', [0.033333333333333354, 0.4, -1, 0.9090909090909091]],
    ] as const
    for (const [alternative, [stat, location, sign, p]] of cases) {
      const r = ks2samp(a, b, { alternative })
      expect(r.statistic).toBeCloseTo(stat, 12)
      expect(r.statisticLocation).toBe(location)
      expect(r.statisticSign).toBe(sign)
      expect(r.pValue).toBeCloseTo(p, 10)
    }
  })
})

describe('ks2sampSf', () => {
  it('is the p-value ks2samp reports for the same statistic and sizes, exact or asymptotic, both sides', () => {
    const x = toFlat(normalDraws(key(1), [23]))
    const y = toFlat(add(mul(normalDraws(key(2), [31]), 1.4), 0.3))
    for (const alternative of ['two-sided', 'greater', 'less'] as const) {
      for (const method of ['exact', 'asymp'] as const) {
        const r = ks2samp(x, y, { alternative, method })
        expect(
          ks2sampSf(r.statistic, 23, 31, { twoSided: alternative === 'two-sided', method }),
          `${alternative} ${method}`,
        ).toBeCloseTo(r.pValue, 12)
      }
    }
  })

  it('is 1 at 0, falls as the statistic grows and takes the sizes in either order', () => {
    expect(ks2sampSf(0, 10, 12)).toBe(1)
    expect(ks2sampSf(0.3, 10, 12)).toBeGreaterThan(ks2sampSf(0.6, 10, 12))
    expect(ks2sampSf(0.4, 10, 14)).toBeCloseTo(ks2sampSf(0.4, 14, 10), 12)
    // Two samples of four as far apart as they can be (scipy.stats.ks_2samp([1, 2, 3, 4], [5, 6, 7, 8]).pvalue = 2 / 70).
    expect(ks2sampSf(1, 4, 4)).toBeCloseTo(2 / 70, 12)
  })

  it('refuses a statistic outside [0, 1] and sizes that are not whole numbers', () => {
    expect(() => ks2sampSf(1.2, 4, 4)).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => ks2sampSf(0.5, 0, 4)).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => ks2sampSf(0.5, 4.5, 4)).toThrow(expect.objectContaining({ code: 'value' }))
  })
})
