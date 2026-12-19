import { describe, expect, it, vi } from 'vitest'
import {
  constantKernel,
  fixHyperparameters,
  maternKernel,
  productKernel,
  rbfKernel,
  sumKernel,
  whiteNoiseKernel,
} from '../kernels/index.ts'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { type EndEvent, metricSeries } from '../trace/index.ts'
import { gpRegression } from './regression.ts'

// The factorisations of the training matrix (18 rows), counted through the barrel the estimator imports from.
const factorisations = vi.hoisted(() => ({ count: 0, rows: 18 }))

vi.mock('../numerics/linalg/index.ts', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../numerics/linalg/index.ts')>()
  return {
    ...actual,
    choleskyJitter: (...args: Parameters<typeof actual.choleskyJitter>): ReturnType<typeof actual.choleskyJitter> => {
      if ((args[0] as { shape: readonly number[] }).shape[0] === factorisations.rows) factorisations.count += 1
      return actual.choleskyJitter(...args)
    },
  }
})

const x = Array.from({ length: 18 }, (_, i) => [i / 3])
const noisy = x.map(([v], i) => Math.sin(v as number) + 0.08 * Math.sin(37 * i))
const data = { x, y: noisy }

const kernel = sumKernel(
  productKernel(constantKernel({ value: 1 }), rbfKernel({ lengthScale: 1 })),
  whiteNoiseKernel({ noiseLevel: 0.05 }),
)

describe('gpRegression', () => {
  it('runs as a session: the likelihood climbs step by step, the early model and the probes are available', () => {
    const est = gpRegression({ kernel })
    const s = est.session(data, { key: key(1), logs: 'all' })
    s.advance({ steps: 2 })
    const early = s.fittedAt(2)
    expect(toFlat(early.predict([[1]])).length).toBe(1)
    const grid = s.probe(2, 'model/posterior', { resolution: 12, samples: 2, seed: 3 }) as {
      kind: string
      mean: number[]
      variance: number[]
      samples: number[][]
    }
    expect(grid.kind).toBe('posteriorGrid')
    expect(grid.mean).toHaveLength(12)
    expect(grid.samples).toHaveLength(2)
    s.advance()
    expect(s.status).toBe('converged')
    const lml = metricSeries(s.run(), 'gp/logMarginalLikelihood').values
    expect(lml.length).toBeGreaterThan(3)
    expect(lml[lml.length - 1] as number).toBeGreaterThan(lml[0] as number)
    for (let t = 1; t < lml.length; t++) expect(lml[t] as number).toBeGreaterThanOrEqual((lml[t - 1] as number) - 1e-6)
    expect(s.fittedAt(s.t).params.logMarginalLikelihood).toBeCloseTo(lml[lml.length - 1] as number, 8)
    const surface = s.probe(s.t, 'solver/surface', { resolution: 5 }) as { kind: string; values: number[][] }
    expect(surface.kind).toBe('hyperparameterSurface')
    expect(surface.values).toHaveLength(5)
  }, 60_000)

  it('serialises its state: seeking from a checkpoint gives the model a straight run gives', () => {
    const est = gpRegression({ kernel })
    const long = est.session(data, { key: key(1) })
    long.advance({ steps: 12 })
    const sought = long.fittedAt(8).params
    const direct = est.session(data, { key: key(1) })
    direct.advance({ steps: 8 })
    expect(sought).toEqual(direct.fittedAt(8).params)
  })

  it('interpolates smooth data and is uncertain away from it', () => {
    const fitted = gpRegression({ kernel, alpha: 1e-6 }).fit(data, { explain: false })
    const { mean, std } = fitted.predictWithStd([[2], [20]])
    expect(Math.abs((toFlat(mean)[0] as number) - Math.sin(2))).toBeLessThan(0.15)
    expect(toFlat(std)[1] as number).toBeGreaterThan(toFlat(std)[0] as number)
    expect(fitted.score(data)).toBeGreaterThan(0.95)
  })

  it('draws posterior samples whose mean approaches the posterior mean, and a covariance whose diagonal is the variance', () => {
    const fitted = gpRegression({ kernel: rbfKernel({ lengthScale: 1 }), optimise: false, alpha: 0.01 }).fit(data, {
      explain: false,
    })
    const at = [[0.5], [3], [8]]
    const draws = toFlat(fitted.sample(at, 2000, key(4)))
    const mean = toFlat(fitted.predict(at))
    for (let j = 0; j < 3; j++) {
      const column = Array.from({ length: 2000 }, (_, i) => draws[i * 3 + j] as number)
      expect(column.reduce((a, b) => a + b, 0) / 2000).toBeCloseTo(mean[j] as number, 1)
    }
    const cov = toFlat(fitted.predictCovariance(at))
    const std = toFlat(fitted.predictWithStd(at).std)
    for (let j = 0; j < 3; j++) expect(Math.sqrt(cov[j * 3 + j] as number)).toBeCloseTo(std[j] as number, 8)
  })

  it('keeps fixed hyperparameters and uses a better start among restarts', () => {
    const pinned = fixHyperparameters(rbfKernel({ lengthScale: 2 }), ['lengthScale'])
    const fitted = gpRegression({ kernel: pinned }).fit(data, { explain: false })
    expect(fitted.params.theta).toEqual([])
    const once = gpRegression({
      kernel: sumKernel(
        productKernel(constantKernel({ value: 1 }), maternKernel({ lengthScale: 0.1, nu: 1.5 })),
        whiteNoiseKernel({ noiseLevel: 1 }),
      ),
    })
    const more = once.with({ restarts: 3 })
    const a = once.fit(data, { explain: false, key: key(2) }).params.logMarginalLikelihood
    const b = more.fit(data, { explain: false, key: key(2) }).params.logMarginalLikelihood
    expect(b).toBeGreaterThanOrEqual(a - 1e-9)
  })

  it('revives from JSON and normalises targets', () => {
    const est = gpRegression({ kernel, normalizeY: true })
    const shifted = { x, y: noisy.map((v) => 100 + 5 * v) }
    const fitted = est.fit(shifted, { explain: false })
    const again = est.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(again.predict([[1.3]]))).toEqual(toFlat(fitted.predict([[1.3]])))
    expect(Math.abs((toFlat(fitted.predict([[2]]))[0] as number) - (100 + 5 * Math.sin(2)))).toBeLessThan(1.5)
    expect(fitted.predictDistribution([[1]]).mean).toBeDefined()
  })
})

describe('gpRegression when its line search can go no further', () => {
  const sine = {
    x: Array.from({ length: 16 }, (_, i) => [(i / 16) * 6]),
    y: Array.from({ length: 16 }, (_, i) => Math.sin((i / 16) * 6)),
  }
  const endOf = (gradTol: number) => {
    const s = gpRegression({ gradTol }).session(sine, { key: key(0), logs: 'all' })
    s.advance()
    return { status: s.status, end: s.run().events.find((e) => e.type === 'end') as EndEvent }
  }

  it('is converged on noise-free data when the gradient is small next to the starting one', () => {
    const { status, end } = endOf(1e-5)
    expect(status).toBe('converged')
    expect(end.reason).toMatch(/within the tolerance relative to the start.*\(\S+ against \S+\)$/)
    const theta = gpRegression().fit(sine).params.theta
    // The optimum of a stalled line search, to the digits that agree across platforms (the Linux CI runner gives
    // 2.397458 for the second, macOS 2.39742).
    expect(theta[0]).toBeCloseTo(1.107569, 3)
    expect(theta[1]).toBeCloseTo(2.39742, 3)
  })

  it('is completed, with the line search’s message, when the gradient is outside the tolerance, at the same point', () => {
    const { status, end } = endOf(1e-12)
    expect(status).toBe('completed')
    expect(end.reason).toMatch(/^abnormal termination in line search/)
    expect(gpRegression({ gradTol: 1e-12 }).fit(sine).params.theta).toEqual(gpRegression().fit(sine).params.theta)
  })
})

describe('gpRegression predictions, pinned bit for bit', () => {
  // The values were taken before the factor of K + alpha I was kept with the fit (every call factorised it again): the same
  // operations in the same order, so the same bits.
  const at = [[0.5], [2], [3.3], [7.5]]
  const fixed = gpRegression({ kernel, optimise: false, alpha: 1e-6, normalizeY: true }).fit(data, { explain: false })
  const pinned = {
    mean: [0.39126734658875567, 0.9651452067932014, -0.19874958310867327, 0.002682260396151952],
    std: [0.18744402992061035, 0.1856279789182303, 0.18555137557164975, 0.7137615850471135],
    cov: [
      0.03513526435287867, -0.0013029712554472514, 0.00010659256306642882, 0.00007310649820010735,
      -0.0013029712554472514, 0.03445774655726696, -0.0013188505088815917, 0.00018377129462758665,
      0.00010659256306642882, -0.0013188505088815917, 0.03442931297653142, -0.0010466243998622149,
      0.00007310649820010735, 0.00018377129462758665, -0.0010466243998622149, 0.5094556002889679,
    ],
    sample: [
      0.7425149103333705, 1.2553917941716068, -0.11984436184807372, 0.6456518660910333, 0.3986007018106968,
      0.9457240654868351, -0.08752387872542297, 0.5676768436621403,
    ],
    score: 0.9996545233407719,
  }

  it('gives the posterior mean, standard deviation, covariance and draws of the old route', () => {
    expect(toFlat(fixed.predict(at))).toEqual(pinned.mean)
    const { mean, std } = fixed.predictWithStd(at)
    expect(toFlat(mean)).toEqual(pinned.mean)
    expect(toFlat(std)).toEqual(pinned.std)
    expect(toFlat(fixed.predictCovariance(at))).toEqual(pinned.cov)
    expect(toFlat(fixed.sample(at, 2, key(7)))).toEqual(pinned.sample)
    expect(fixed.score(data)).toBe(pinned.score)
  })

  it('answers the same in any order and any number of times, and after a revival', () => {
    const fresh = gpRegression({ kernel, optimise: false, alpha: 1e-6, normalizeY: true }).fit(data, { explain: false })
    expect(toFlat(fresh.predictCovariance(at))).toEqual(pinned.cov)
    expect(toFlat(fresh.predict(at))).toEqual(pinned.mean)
    expect(toFlat(fresh.predictWithStd(at).std)).toEqual(pinned.std)
    expect(toFlat(fresh.predictCovariance(at))).toEqual(pinned.cov)
    const again = gpRegression({ kernel, optimise: false, alpha: 1e-6, normalizeY: true }).revive(fresh.params)
    expect(toFlat(again.predictWithStd(at).std)).toEqual(pinned.std)
    expect(toFlat(again.predict(at))).toEqual(pinned.mean)
  })

  it('factorises K + alpha I once per fitted value, however many predictions are asked', () => {
    const est = gpRegression({ kernel, optimise: false, alpha: 1e-6, normalizeY: true })
    const fitted = est.fit(data, { explain: false })
    factorisations.count = 0
    fitted.predict(at)
    fitted.predictWithStd(at)
    fitted.predictCovariance(at)
    fitted.sample(at, 2, key(7))
    fitted.score(data)
    fitted.predictDistribution(at)
    expect(factorisations.count).toBe(1)
    est.revive(fitted.params).predict(at)
    expect(factorisations.count).toBe(2)
  })

  it('holds no factor in the fitted parameters', () => {
    fixed.predict(at)
    expect(Object.keys(fixed.params).sort()).toEqual(['logMarginalLikelihood', 'theta', 'x', 'y', 'yMean', 'yStd'])
  })

  it('pins a Matern kernel over two inputs', () => {
    const xy = Array.from({ length: 12 }, (_, i) => [Math.sin(i * 1.7) * 2, Math.cos(i * 0.9)])
    const target = xy.map(
      ([a, b]) => (a as number) * 0.5 + Math.sin((b as number) * 2) + 0.05 * Math.cos(11 * (a as number)),
    )
    const fitted = gpRegression({
      kernel: maternKernel({ lengthScale: 1.5, nu: 2.5 }),
      optimise: false,
      alpha: 0.01,
    }).fit({ x: xy, y: target }, { explain: false })
    const where = [
      [0, 0],
      [1, -1],
      [-2, 0.5],
    ]
    expect(toFlat(fitted.predict(where))).toEqual([-0.16740326049377335, -0.5206141280135406, -0.14989241396869254])
    expect(toFlat(fitted.predictWithStd(where).std)).toEqual([
      0.23031648560492568, 0.12199620299159232, 0.4070645452321837,
    ])
    expect(toFlat(fitted.predictCovariance(where))).toEqual([
      0.05304568354140393, 0.0003342010046004651, 0.004015312893190237, 0.0003342010046004651, 0.014883073544365799,
      -0.00009182490718853686, 0.004015312893190237, -0.00009182490718853686, 0.16570154398508452,
    ])
    expect(toFlat(fitted.sample(where, 2, key(9)))).toEqual([
      0.22648114680649944, -0.6248273182782765, 0.18948606309081054, -0.33757588054158316, -0.4694973033485847,
      -0.39804189052958056,
    ])
  })

  it('pins a fit that optimises its hyperparameters', () => {
    const fitted = gpRegression({ alpha: 1e-4 }).fit(data, { explain: false })
    expect(fitted.params.theta).toEqual([0.49451513727787966, -0.37932236662788166])
    expect(fitted.params.logMarginalLikelihood).toBe(34.74866239654676)
    expect(toFlat(fitted.predict([[1], [2.5], [9]]))).toEqual([
      0.7740816093825325, 0.6652710166374005, 0.25267990058973977,
    ])
    expect(toFlat(fitted.predictWithStd([[1], [2.5], [9]]).std)).toEqual([
      0.005970383149202065, 0.0057290844050601345, 0.7630215461208056,
    ])
  })
})
