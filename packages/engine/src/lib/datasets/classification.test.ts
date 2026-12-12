import { describe, expect, it } from 'vitest'
import {
  bayesPredict,
  type ClassificationData,
  type DatasetGenerator,
  generate,
  rowCount,
  withLabelNoise,
} from '../data/index.ts'
import { matrixRank } from '../numerics/linalg/index.ts'
import { ndtr } from '../numerics/special/index.ts'
import { key } from '../random/index.ts'
import { sum, type Tensor, take, tensor, toFlat } from '../tensor/index.ts'
import {
  blobs,
  checkerboard,
  circles,
  gaussianClasses,
  gaussianQuantiles,
  gaussianRing,
  hastie10_2,
  makeBlobs,
  makeClassification,
  makeMultilabelClassification,
  moons,
  pinwheel,
  spirals,
  xor,
} from './index.ts'

const mean = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length

/** The Bayes rule's error on the sample agrees with the stated Bayes error within a few standard errors. */
function checkBayes(
  g: DatasetGenerator<ClassificationData>,
  knobs: Record<string, number | boolean | string>,
  seed = 1,
): void {
  const { data, truth } = generate(g, { key: key(seed), knobs })
  const pred = toFlat(bayesPredict(truth, data.x))
  const y = toFlat(data.y)
  const err = mean(pred.map((p, i) => (p === y[i] ? 0 : 1)))
  const b = truth.bayesError ?? Number.NaN
  const se = Math.sqrt(Math.max(b * (1 - b), 1e-4) / y.length)
  expect(Math.abs(err - b), g.name).toBeLessThan(5 * se + 0.005)
  const p = truth.posterior?.(take(data.x, tensor([0, 1, 2], { dtype: 'int32' }), 0)) as Tensor
  for (const s of toFlat(sum(p, 1))) expect(s).toBeCloseTo(1, 10)
}

describe('classification generators', () => {
  it('blobs: even split, the asked spread and an exact posterior', () => {
    const { data, truth } = generate(blobs, { key: key(0), knobs: { n: 3000, centers: 3, clusterStd: 2 } })
    const y = toFlat(data.y)
    expect([0, 1, 2].map((c) => y.filter((v) => v === c).length)).toEqual([1000, 1000, 1000])
    const centres = truth.latents?.['centers'] as number[][]
    const x = toFlat(data.x)
    const dev = y.flatMap((c, i) => [
      (x[2 * i] ?? 0) - (centres[c]?.[0] ?? 0),
      (x[2 * i + 1] ?? 0) - (centres[c]?.[1] ?? 0),
    ])
    expect(Math.sqrt(mean(dev.map((v) => v * v)))).toBeCloseTo(2, 1)
    expect(toFlat(truth.clusters as Tensor)).toEqual(y)
    checkBayes(blobs, { n: 4000, clusterStd: 3, boxSize: 4 })
  })

  it('moons and circles: noise around the arcs and a calibrated Bayes error', () => {
    const { data, truth } = generate(moons, { key: key(2), knobs: { n: 2000, noise: 0.2 } })
    const angle = toFlat(truth.latents?.['angle'] as Tensor)
    const x = toFlat(data.x)
    const y = toFlat(data.y)
    const dev = y.flatMap((c, i) => {
      const t = angle[i] ?? 0
      const [cx, cy] = c === 0 ? [Math.cos(t), Math.sin(t)] : [1 - Math.cos(t), 1 - Math.sin(t) - 0.5]
      return [(x[2 * i] ?? 0) - cx, (x[2 * i + 1] ?? 0) - cy]
    })
    expect(Math.sqrt(mean(dev.map((v) => v * v)))).toBeCloseTo(0.2, 1)
    checkBayes(moons, { n: 4000, noise: 0.3 })
    checkBayes(circles, { n: 4000, noise: 0.15, factor: 0.6 })
    expect(generate(moons, { knobs: { noise: 0 } }).truth.bayesError).toBe(0)
  })

  it('xor, spirals and checkerboards', () => {
    checkBayes(xor, { n: 4000, noise: 0.6 })
    checkBayes(spirals, { n: 3000, noise: 0.08 })
    checkBayes(checkerboard, { n: 4000, labelNoise: 0.2 })
    expect(generate(checkerboard, { knobs: { labelNoise: 0.8 } }).truth.bayesError).toBeCloseTo(0.2, 12)
    const s = generate(spirals, { key: key(4), knobs: { n: 90, arms: 3 } })
    expect([0, 1, 2].map((c) => toFlat(s.data.y).filter((v) => v === c).length)).toEqual([30, 30, 30])
  })

  it('Gaussian quantiles: equal classes and population thresholds', () => {
    const { data, truth } = generate(gaussianQuantiles, { key: key(5), knobs: { n: 3000, nClasses: 3, nFeatures: 2 } })
    const y = toFlat(data.y)
    expect([0, 1, 2].map((c) => y.filter((v) => v === c).length)).toEqual([1000, 1000, 1000])
    // chi2(2) quantiles at 1/3 and 2/3: 2 log(3/2) and 2 log 3.
    expect(truth.extra?.['thresholds']).toEqual([
      expect.closeTo(2 * Math.log(1.5), 10),
      expect.closeTo(2 * Math.log(3), 10),
    ])
    const agree = mean(toFlat(bayesPredict(truth, data.x)).map((p, i) => (p === y[i] ? 1 : 0)))
    expect(agree).toBeGreaterThan(0.97)
  })

  it('Hastie 10.2 is balanced', () => {
    const { data } = generate(hastie10_2, { key: key(6), knobs: { n: 4000 } })
    expect(Math.abs(mean(toFlat(data.y)) - 0.5)).toBeLessThan(4 * Math.sqrt(0.25 / 4000))
    expect(data.classes).toEqual(['-1', '1'])
  })
})

describe('makeClassification', () => {
  it('builds informative, redundant, repeated and noise features where the truth says', () => {
    const knobs = { n: 400, nFeatures: 10, nInformative: 3, nRedundant: 2, nRepeated: 1, flipY: 0 }
    const { data, truth } = generate(makeClassification, { key: key(7), knobs })
    expect(data.x.shape).toEqual([400, 10])
    const relevant = truth.relevantFeatures as number[]
    expect(relevant.length).toBe(6)
    const cols = (idx: readonly number[]) => take(data.x, tensor(idx as number[], { dtype: 'int32' }), 1)
    expect(matrixRank(cols(relevant))).toBe(3)
    const repeated = truth.extra?.['repeated'] as number[]
    expect(repeated.length).toBe(1)
    const noise = truth.extra?.['noise'] as number[]
    const z = toFlat(cols(noise))
    expect(Math.abs(mean(z))).toBeLessThan(0.1)
    expect(mean(z.map((v) => v * v))).toBeCloseTo(1, 0)
    expect(toFlat((truth.latents?.['cleanLabels'] as Tensor) ?? tensor([]))).toEqual(toFlat(data.y))
  })

  it('flips labels, imbalances classes and calibrates its Bayes error', () => {
    const { data, truth } = generate(makeClassification, {
      key: key(8),
      knobs: { n: 4000, nFeatures: 4, nInformative: 2, nRedundant: 0, flipY: 0.2, classSep: 1.5 },
    })
    const clean = toFlat(truth.latents?.['cleanLabels'] as Tensor)
    const changed = mean(toFlat(data.y).map((c, i) => (c === clean[i] ? 0 : 1)))
    // A flipped label is redrawn uniformly, so it changes half the time with two classes.
    expect(Math.abs(changed - 0.1)).toBeLessThan(4 * Math.sqrt(0.09 / 4000))
    checkBayes(makeClassification, { n: 4000, nFeatures: 5, nInformative: 2, nRedundant: 1, classSep: 0.8 }, 3)
    const imb = generate(makeClassification, { key: key(9), knobs: { n: 1000, imbalance: 9, flipY: 0 } })
    expect(mean(toFlat(imb.data.y))).toBeCloseTo(0.1, 2)
    const ordered = generate(makeClassification, { key: key(1), knobs: { shuffle: false, nFeatures: 6 } })
    expect(ordered.truth.extra?.['informative']).toEqual([0, 1])
    expect(rowCount(ordered.data)).toBe(100)
  })
})

describe('makeMultilabelClassification', () => {
  it('draws documents from the label mixture', () => {
    const { data, truth } = generate(makeMultilabelClassification, {
      key: key(10),
      knobs: { n: 300, nFeatures: 15, nClasses: 4, length: 40, allowUnlabeled: false },
    })
    expect(data.x.shape).toEqual([300, 15])
    const x = toFlat(data.x)
    const lengths = Array.from({ length: 300 }, (_, i) => x.slice(i * 15, (i + 1) * 15).reduce((a, b) => a + b, 0))
    expect(Math.abs(mean(lengths) - 40)).toBeLessThan(4 * Math.sqrt(40 / 300))
    const y = toFlat(data.y)
    const perRow = Array.from({ length: 300 }, (_, i) => y.slice(i * 4, (i + 1) * 4).reduce((a, b) => a + b, 0))
    expect(Math.min(...perRow.slice(0, 50).concat([1]))).toBeGreaterThanOrEqual(1)
    expect(perRow.every((v) => v >= 1 && v <= 4)).toBe(true)
    const probs = truth.latents?.['classProbabilities'] as number[]
    expect(probs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
  })
})

describe('blobs at given centres, Gaussian classes and labelled shapes', () => {
  it('makeBlobs: given centres, counts and spreads (make_blobs with arrays)', () => {
    const centres = [
      [0, 0],
      [6, 0],
      [0, 6],
      [6, 6],
    ]
    const sds = [0.8, 1.1, 0.7, 0.5]
    const { data, truth } = makeBlobs(key(3), { centers: centres, counts: [600, 600, 500, 400], sd: sds })
    const y = toFlat(data.y)
    expect([0, 1, 2, 3].map((c) => y.filter((v) => v === c).length)).toEqual([600, 600, 500, 400])
    expect(truth.latents?.['centers']).toEqual(centres)
    expect(truth.extra?.['priors']).toEqual([600 / 2100, 600 / 2100, 500 / 2100, 400 / 2100])
    const x = toFlat(data.x)
    for (const [c, s] of sds.entries()) {
      const dev = y.flatMap((v, i) => (v === c ? [(x[2 * i] ?? 0) - (centres[c]?.[0] ?? 0)] : []))
      // The sample standard deviation of 400 or more draws is within 10% of the asked one.
      expect(Math.abs(Math.sqrt(mean(dev.map((v) => v * v))) / s - 1)).toBeLessThan(0.1)
    }
    checkBayes(blobs, { n: 3000, clusterStd: 2, boxSize: 3, centers: 4, layout: 'polygon', separation: 1.5 })
  })

  it('makeBlobs: a polygon layout puts neighbours separation standard deviations apart', () => {
    const { truth } = makeBlobs(key(0), { centers: 3, layout: 'polygon', separation: 5, sd: 0.8, n: 30 })
    const c = truth.latents?.['centers'] as number[][]
    const gap = Math.hypot((c[1]?.[0] ?? 0) - (c[0]?.[0] ?? 0), (c[1]?.[1] ?? 0) - (c[0]?.[1] ?? 0))
    expect(gap).toBeCloseTo(4, 12)
    expect(c.map((p) => Math.hypot(p[0] ?? 0, p[1] ?? 0))).toEqual(c.map(() => expect.closeTo(4 / Math.sqrt(3), 12)))
    expect(() => makeBlobs(key(0), { centers: [[0, 0]], counts: [1, 2] })).toThrow(/counts/)
  })

  it('the blobs generator keeps its stream and takes up to 1000 centres', () => {
    const a = generate(blobs, { key: key(5), knobs: { n: 20, centers: 2 } })
    const b = makeBlobs(key(5), { n: 20, centers: 2 })
    expect(toFlat(a.data.x)).toEqual(toFlat(b.data.x))
    expect(generate(blobs, { knobs: { n: 1000, centers: 1000 } }).data.classes.length).toBe(1000)
  })

  it('gaussianRing: modes on a circle with their centres in the truth', () => {
    const { truth } = generate(gaussianRing, { knobs: { n: 80, modes: 8, radius: 2 } })
    const c = truth.latents?.['centers'] as number[][]
    expect(c.map((p) => Math.hypot(p[0] ?? 0, p[1] ?? 0))).toEqual(c.map(() => expect.closeTo(2, 12)))
    checkBayes(gaussianRing, { n: 3000, modes: 6, radius: 1, sd: 0.3 })
  })

  it('moons at random angles and the labelled pinwheel have calibrated Bayes errors', () => {
    const { truth } = generate(moons, { key: key(1), knobs: { n: 200, spacing: 'random' } })
    const angle = toFlat(truth.latents?.['angle'] as Tensor)
    expect(Math.min(...angle)).toBeGreaterThanOrEqual(0)
    expect(Math.max(...angle)).toBeLessThanOrEqual(Math.PI)
    checkBayes(moons, { n: 3000, noise: 0.3, spacing: 'random' })
    checkBayes(pinwheel, { n: 3000, arms: 4, noise: 0.2 })
  })

  it('checkerboard: the score is the Bayes log-odds', () => {
    const { truth } = generate(checkerboard, { knobs: { cells: 2, labelNoise: 0.2 } })
    const score = truth.extra?.['score'] as (x: Tensor) => Tensor
    expect(
      toFlat(
        score(
          tensor([
            [0.5, 0.5],
            [1.5, 0.5],
          ]),
        ),
      ),
    ).toEqual([expect.closeTo(Math.log(0.25), 12), expect.closeTo(Math.log(4), 12)])
  })

  it('gaussianClasses: the shared-covariance Bayes error is Phi(-Delta / 2) and the score is the LDA log-odds', () => {
    // Delta^2 = (mu1 - mu0)' S^-1 (mu1 - mu0) with S = [[2, 0.5], [0.5, 1]] and mu1 - mu0 = (2, 1): Delta^2 = 16 / 7.
    const cov = [
      [2, 0.5],
      [0.5, 1],
    ]
    const { data, truth } = gaussianClasses(key(2), {
      means: [
        [0, 0],
        [2, 1],
      ],
      covariances: cov,
      n: 6000,
    })
    expect(truth.extra?.['mahalanobis']).toBeCloseTo(Math.sqrt(16 / 7), 12)
    // scipy.stats.norm.cdf(-sqrt(16 / 7) / 2)
    expect(truth.bayesError).toBeCloseTo(0.22484589898444546, 12)
    checkBayes({ ...blobs, generate: () => ({ data, truth }) }, {})
    // LDA: w = S^-1 (mu1 - mu0) = (6/7, 4/7), b = -w . (mu0 + mu1) / 2 = -8/7 with equal priors.
    const score = truth.extra?.['score'] as (x: Tensor) => Tensor
    expect(
      toFlat(
        score(
          tensor([
            [1, 2],
            [-1, 0.5],
          ]),
        ),
      ),
    ).toEqual([expect.closeTo(6 / 7, 10), expect.closeTo(-12 / 7, 10)])
  })

  it('gaussianClasses: bayesErrorSamples sets the draws of the Monte Carlo Bayes error', () => {
    const options = { means: [[0], [2]], covariances: [[[1]], [[4]]], n: 10 }
    const exact = gaussianClasses(key(3), options).truth.bayesError ?? 0
    const coarse = gaussianClasses(key(3), { ...options, bayesErrorSamples: 2000 }).truth.bayesError ?? 0
    expect(coarse).not.toBe(exact)
    expect(Math.abs(coarse - exact)).toBeLessThan(0.02)
  })

  it('gaussianClasses: priors, separation, unequal covariances and label noise', () => {
    const skew = gaussianClasses(key(4), { means: [[0], [1]], prevalence: 0.2, n: 1000, sd: 1 })
    expect(toFlat(skew.data.y).filter((v) => v === 1).length).toBe(200)
    // pi0 Phi(-1/2 + ln(1/4)) + pi1 Phi(-1/2 - ln(1/4)) for Delta = 1.
    const lr = Math.log(0.25)
    const want = 0.8 * Number(toFlat(ndtr(-0.5 + lr))[0]) + 0.2 * Number(toFlat(ndtr(-0.5 - lr))[0])
    expect(skew.truth.bayesError).toBeCloseTo(want, 12)
    const far = gaussianClasses(key(4), {
      means: [
        [0, 0],
        [1, 0],
        [0, 3],
      ],
      separation: 3,
      n: 30,
    })
    const m = far.truth.extra?.['means'] as number[][]
    expect(Math.hypot((m[1]?.[0] ?? 0) - (m[0]?.[0] ?? 0), (m[1]?.[1] ?? 0) - (m[0]?.[1] ?? 0))).toBeCloseTo(3, 12)
    const wide = gaussianClasses(key(5), {
      means: [
        [0, 0],
        [1.5, 0],
      ],
      covariances: [
        [
          [1, 0],
          [0, 1],
        ],
        [
          [4, 0],
          [0, 0.25],
        ],
      ],
      n: 3000,
    })
    checkBayes({ ...blobs, generate: () => wide }, {})
    const noisy = withLabelNoise(wide, { rate: 0.1, key: key(6) })
    expect(noisy.truth.latents?.['flipped']).toBeDefined()
    expect(() => gaussianClasses(key(0), { means: [[0], [1], [2]], prevalence: 0.3 })).toThrow(/two classes/)
  })
})

describe('mixture generators: the program, the posterior and the data agree', () => {
  // The mixture program builds its one-hot table with oneHot: its joint density over (x, label) must be the generator's own,
  // the posterior must be that joint normalised over the labels, and its draws must be valid points of the same space.
  const cases: [string, DatasetGenerator<ClassificationData>, Record<string, number | string>][] = [
    ['moons', moons, { n: 40, noise: 0.2 }],
    ['moons at random angles', moons, { n: 30, noise: 0.1, spacing: 'random' }],
    ['circles', circles, { n: 40, noise: 0.1, factor: 0.5 }],
    ['pinwheel', pinwheel, { n: 40, arms: 3 }],
  ]
  for (const [name, g, knobs] of cases) {
    it(name, () => {
      const { data, truth } = generate(g, { key: key(7), knobs })
      const program = truth.program
      expect(program).toBeDefined()
      const n = data.x.shape[0] as number
      const classes = Math.max(...toFlat(data.y)) + 1
      const joint = Array.from({ length: classes }, (_, k) =>
        toFlat(
          program?.logProb(
            data.x,
            tensor(
              Array.from({ length: n }, () => k),
              { dtype: data.y.dtype },
            ),
          ) as Tensor,
        ),
      )
      const posterior = toFlat(truth.posterior?.(data.x) as Tensor)
      for (let i = 0; i < n; i++) {
        const row = joint.map((j) => j[i] as number)
        const top = Math.max(...row)
        const total = row.reduce((a, v) => a + Math.exp(v - top), 0)
        for (let k = 0; k < classes; k++)
          expect(posterior[i * classes + k] as number).toBeCloseTo(Math.exp((row[k] as number) - top) / total, 8)
      }
      // The recorded labels are points of positive density, and the program's draws are valid points of the same space.
      const own = toFlat(program?.logProb(data.x, data.y) as Tensor)
      for (const v of own) expect(Number.isFinite(v)).toBe(true)
      const drawn = program?.sample(key(8), 5)
      expect(drawn?.x.shape).toEqual([5, data.x.shape[1]])
      expect(drawn?.y?.shape).toEqual([5])
      for (const v of toFlat(drawn?.y as Tensor)) expect(Number.isInteger(v) && v >= 0 && v < classes).toBe(true)
      for (const v of toFlat(program?.logProb(drawn?.x as Tensor, drawn?.y as Tensor) as Tensor))
        expect(Number.isFinite(v)).toBe(true)
    })
  }
})
