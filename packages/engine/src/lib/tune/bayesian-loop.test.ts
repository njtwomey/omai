import { describe, expect, it } from 'vitest'
import { argmaxOf, argminOf, varianceOf } from '../base/index.ts'
import { ackley, branin, type TestFunction } from '../datasets/index.ts'
import { choleskyJitter } from '../numerics/linalg/index.ts'
import { foldIn, type Key, key, normal, uniform } from '../random/index.ts'
import {
  add,
  asTensor,
  diagonal,
  div,
  item,
  matmul,
  mul,
  ones,
  reshape,
  tensor,
  toArray,
  toFlat,
  zeros,
} from '../tensor/index.ts'
import { iterate, observedRun, recorder, runAlgorithm } from '../trace/index.ts'
import {
  type BayesianOptimisationState,
  bayesianOptimisationAlgorithm,
  bayesianOptimisationChannels,
  expectedImprovement,
  fitGpSurrogate,
  type GpSurrogate,
  gpSurrogate,
  lowerConfidenceBound,
  ucbBeta,
} from './index.ts'

// The Forrester function on [0, 1]: minimum -6.02074 at x = 0.75725 (Forrester, Sobester and Keane 2008).
const forrester = (x: readonly number[]): number => {
  const v = x[0] ?? 0
  return (6 * v - 2) ** 2 * Math.sin(12 * v - 4)
}
const unit = { lo: [0], hi: [1] }

function last(alg: ReturnType<typeof bayesianOptimisationAlgorithm>, steps: number): BayesianOptimisationState {
  return runAlgorithm(alg, { maxSteps: steps, seed: 0 }).state
}

describe('bayesianOptimisationAlgorithm on an objective that is not a number somewhere', () => {
  const half = (x: readonly number[]): number => ((x[0] ?? 0) > 0.6 ? Number.NaN : ((x[0] ?? 0) - 0.3) ** 2)

  it.each([
    ['ei', {}],
    ['ucb', { acquisition: 'ucb' }],
    ['thompson', { acquisition: 'thompson' }],
    ['a batch', { batch: { size: 3 } }],
    ['lbfgsb', { search: 'lbfgsb' }],
  ] as const)('%s: passes over it, counts it and never tries a lost point again', (_name, options) => {
    const run = runAlgorithm(bayesianOptimisationAlgorithm(half, unit, { grid: 41, ...options }), {
      maxSteps: 15,
      seed: 0,
    })
    const { x, y, best, tally } = run.state
    expect(run.status).toBe('completed')
    expect(best).toBeLessThan(1e-3)
    const lost = x.filter((_, i) => Number.isNaN(y[i])).map((p) => p[0])
    expect(lost.length).toBeGreaterThan(0)
    expect(new Set(lost).size).toBe(lost.length)
    expect(tally).toEqual({ succeeded: y.length - lost.length, nan: lost.length })
  })

  it('draws untried points while nothing has a value, and ends diverged', () => {
    const run = runAlgorithm(
      bayesianOptimisationAlgorithm(() => Number.NaN, unit, { grid: 41 }),
      {
        maxSteps: 10,
        seed: 0,
      },
    )
    expect(run.status).toBe('diverged')
    expect([run.state.best, run.state.bestX]).toEqual([Number.POSITIVE_INFINITY, []])
    expect(run.state.tally).toEqual({ succeeded: 0, nan: 14 })
    expect(new Set(run.state.x.map((p) => p[0])).size).toBe(14)
  })

  it('still refuses an infinite value', () => {
    const alg = bayesianOptimisationAlgorithm(() => Number.POSITIVE_INFINITY, unit)
    expect(() => runAlgorithm(alg, { maxSteps: 1 })).toThrow(/returned Infinity/)
  })
})

describe('bayesianOptimisationAlgorithm', () => {
  it('holds the posterior of its observations, the acquisition on the grid and its maximiser', () => {
    const kernel = { lengthScales: [0.15], kernelScale: 20, noise: 1e-6 }
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4, grid: 101, kernel }), 3)
    expect(s.t).toBe(3)
    expect(s.evaluations).toBe(7)
    expect(s.y).toEqual(s.x.map((p) => forrester(p)))
    const want = gpSurrogate(s.x, s.y, kernel).predict(s.grid)
    expect(s.mean.map((v, i) => Math.abs(v - (want.mean[i] ?? 0))).every((d) => d < 1e-10)).toBe(true)
    expect(s.sd.map((v, i) => Math.abs(v - (want.std[i] ?? 0))).every((d) => d < 1e-10)).toBe(true)
    expect(s.best).toBe(Math.min(...s.y))
    const ei = toFlat(expectedImprovement(asTensor(s.mean), asTensor(s.sd), s.best))
    expect(s.acquisition.map((v, i) => Math.abs(v - (ei[i] ?? 0))).every((d) => d < 1e-12)).toBe(true)
    expect(s.nextIndex).toBe(argmaxOf(s.acquisition))
    expect(s.next).toEqual(s.grid[s.nextIndex])
  })

  it('finds the minimum of the Forrester function with expected improvement', () => {
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4 }), 10)
    expect(s.best).toBeLessThan(-5.95)
    expect(Math.abs((s.bestX[0] ?? 0) - 0.75725)).toBeLessThan(0.02)
  })

  it('widens the lower confidence bound on the Srinivas schedule', () => {
    const alg = bayesianOptimisationAlgorithm(forrester, unit, {
      init: 3,
      grid: 51,
      acquisition: 'ucb',
      beta: 'srinivas',
    })
    const states = Array.from(iterate(alg, { maxSteps: 2, seed: 1 }), (x) => x.state)
    for (const s of states) {
      expect(s.beta).toBeCloseTo(ucbBeta(s.t + 1, { candidates: 51 }), 12)
      const kappa = Math.sqrt(s.beta ?? 0)
      const bound = toFlat(lowerConfidenceBound(asTensor(s.mean), asTensor(s.sd), kappa))
      expect(s.acquisition.map((v, i) => Math.abs(v + (bound[i] ?? 0))).every((d) => d < 1e-12)).toBe(true)
    }
    expect(states[1]?.beta ?? 0).toBeGreaterThan(states[0]?.beta ?? 0)
  })

  it('proposes the minimiser of a posterior draw under Thompson sampling', () => {
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4, grid: 81, acquisition: 'thompson' }), 1)
    const draw = s.draw ?? []
    expect(draw).toHaveLength(81)
    expect(s.nextIndex).toBe(argminOf(draw))
    expect(s.acquisition).toEqual(draw.map((v) => -v))
  })

  it('keeps the sampled minima of max-value entropy search, none above the best value', () => {
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4, grid: 81, acquisition: 'mes' }), 1)
    expect(s.maxValues).toHaveLength(10)
    expect((s.maxValues ?? []).every((v) => v <= s.best)).toBe(true)
    expect(s.acquisition.every((v) => v >= 0)).toBe(true)
  })

  it('refines the best grid point by L-BFGS-B, staying in the box', () => {
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4, grid: 21, search: 'lbfgsb' }), 2)
    expect(s.nextIndex === -1 || s.nextIndex === argmaxOf(s.acquisition)).toBe(true)
    expect((s.next[0] ?? -1) >= 0 && (s.next[0] ?? 2) <= 1).toBe(true)
  })

  it('holds a given noise fixed (in the units of the standardised objective)', () => {
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 5, grid: 21, noise: 0.5 }), 0)
    expect(s.hyper.noise).toBeCloseTo(0.5 / varianceOf(s.y), 12)
  })

  it('resumes exactly: a run in one go and a run stepped by hand see the same points', () => {
    const alg = bayesianOptimisationAlgorithm(forrester, unit, { init: 3, grid: 41 })
    const once = runAlgorithm(alg, { maxSteps: 3, seed: 7 }).state
    const stepped = Array.from(iterate(alg, { maxSteps: 3, seed: 7 })).at(-1)?.state
    expect(stepped?.x).toEqual(once.x)
  })

  it('works over a box in two dimensions (Branin, minimum 0.397887)', () => {
    const branin = ([a = 0, b = 0]: readonly number[]): number =>
      (b - (5.1 / (4 * Math.PI ** 2)) * a * a + (5 / Math.PI) * a - 6) ** 2 +
      10 * (1 - 1 / (8 * Math.PI)) * Math.cos(a) +
      10
    const s = last(bayesianOptimisationAlgorithm(branin, { lo: [-5, 0], hi: [10, 15] }, { grid: 21 }), 12)
    expect(s.grid).toHaveLength(441)
    expect(s.best).toBeLessThan(1.5)
  })

  it('fills a batch by the kriging believer: the fantasy is the posterior mean, the surrogate conditioned on it', () => {
    const kernel = { lengthScales: [0.15], kernelScale: 20, noise: 1e-6 }
    const alg = bayesianOptimisationAlgorithm(forrester, unit, { init: 4, grid: 101, kernel, batch: { size: 3 } })
    const [s0, s1] = Array.from(iterate(alg, { maxSteps: 1, seed: 0 }), (x) => x.state) as BayesianOptimisationState[]
    const batch = s0?.batch ?? []
    expect(batch).toHaveLength(3)
    expect(new Set(s0?.batchIndices).size).toBe(3)
    expect(s0?.next).toEqual(batch[0])
    expect(s0?.fantasies?.[0]).toBeCloseTo(s0?.mean[s0.batchIndices?.[0] ?? 0] ?? 0, 10)
    // The second pick maximises expected improvement under the surrogate conditioned on the first point's fantasy.
    const xs = [...(s0?.x ?? []), batch[0] as number[]]
    const ys = [...(s0?.y ?? []), s0?.fantasies?.[0] as number]
    const p = gpSurrogate(xs, ys, kernel).predict(s0?.grid ?? [])
    const ei = toFlat(expectedImprovement(asTensor(p.mean), asTensor(p.std), Math.min(...ys)))
    const second = s0?.batchAcquisition?.[1] ?? []
    expect(second.map((v, i) => Math.abs(v - (ei[i] ?? 0))).every((d) => d < 1e-9)).toBe(true)
    // A step evaluates the whole batch.
    expect(s1?.evaluations).toBe(7)
    expect(s1?.x.slice(4)).toEqual(batch)
  })

  it('conditions a fitted surrogate on fantasies as a zero-mean process in the units of the objective', () => {
    // What the batch strategies rely on: the fitted posterior is gpSurrogate with the scale and noise times the variance
    // the fit standardised by, and its mean added back.
    const x = [[0.1], [0.3], [0.45], [0.8], [0.95]]
    const y = x.map((p) => forrester(p))
    const fitted = fitGpSurrogate(x, y)
    const mu = y.reduce((a, b) => a + b, 0) / y.length
    const v = varianceOf(y)
    const h = fitted.hyper
    const same = gpSurrogate(
      x,
      y.map((value) => value - mu),
      { lengthScales: h.lengthScales, kernelScale: h.kernelScale * v, noise: h.noise * v },
    )
    const at = [[0.2], [0.6], [0.77]]
    const a = fitted.predict(at)
    const b = same.predict(at)
    for (const [i, m] of a.mean.entries()) {
      expect((b.mean[i] ?? 0) + mu).toBeCloseTo(m, 8)
      expect(b.std[i] ?? 0).toBeCloseTo(a.std[i] ?? 0, 8)
    }
  })

  it('fills a batch by a constant liar, or by independent posterior draws', () => {
    const liar = last(
      bayesianOptimisationAlgorithm(forrester, unit, {
        init: 4,
        grid: 51,
        batch: { size: 3, strategy: 'constant-liar-min' },
      }),
      0,
    )
    expect(liar.fantasies).toEqual([Math.min(...liar.y), Math.min(...liar.y)])
    const thompson = last(
      bayesianOptimisationAlgorithm(forrester, unit, {
        init: 4,
        grid: 51,
        acquisition: 'thompson',
        batch: { size: 3 },
      }),
      0,
    )
    expect(thompson.batch).toHaveLength(3)
    expect(thompson.fantasies).toEqual([])
    expect(() => bayesianOptimisationAlgorithm(forrester, unit, { batch: { size: 2, strategy: 'thompson' } })).toThrow()
  })

  it('takes a default grid within the acquisition limit, and Sobol points where no regular grid fits', () => {
    const bowl = (x: readonly number[]): number => x.reduce((a, b) => a + (b - 0.3) ** 2, 0)
    const cube = (d: number) => ({ lo: toFlat(zeros([d])), hi: toFlat(ones([d])) })
    const points = (d: number, acquisition: 'ei' | 'thompson'): number =>
      (bayesianOptimisationAlgorithm(bowl, cube(d), { acquisition }).config as { readonly grid: number }).grid
    // The regular grids of the other acquisitions are as before (15^3, 8^4, 3^8, 3^10 points).
    expect([3, 4, 8, 10].map((d) => points(d, 'ei'))).toEqual([3375, 4096, 6561, 59049])
    // Thompson sampling takes the largest side within 2048 points: 12^3, 6^4, 4^5.
    expect([1, 2, 3, 4, 5].map((d) => points(d, 'thompson'))).toEqual([201, 1681, 1728, 1296, 1024])
    // From 7 dimensions (Thompson) and 11 (the others) not even 3 a side fit: Sobol' points, the same in every run.
    expect(points(7, 'thompson')).toBe(2048)
    expect(points(11, 'ei')).toBe(4096)
    const s = runAlgorithm(bayesianOptimisationAlgorithm(bowl, cube(11), { init: 12, maxIterations: 10 }), {
      maxSteps: 1,
      seed: 0,
    }).state
    expect(s.grid).toHaveLength(4096)
    expect(s.grid.every((p) => p.length === 11 && p.every((v) => v >= 0 && v <= 1))).toBe(true)
    expect(s.evaluations).toBe(13)
    const again = runAlgorithm(bayesianOptimisationAlgorithm(bowl, cube(11), { init: 12, maxIterations: 10 }), {
      maxSteps: 0,
      seed: 3,
    }).state
    expect(again.grid).toEqual(s.grid)
  })

  it('refuses a malformed box and Thompson sampling off the grid', () => {
    expect(() => bayesianOptimisationAlgorithm(forrester, { lo: [1], hi: [0] })).toThrow()
    expect(() =>
      bayesianOptimisationAlgorithm(forrester, unit, { acquisition: 'thompson', search: 'lbfgsb' }),
    ).toThrow()
    expect(() => bayesianOptimisationAlgorithm(forrester, unit, { acquisition: 'thompson', grid: 3000 })).toThrow()
  })
})

describe('bayesianOptimisationAlgorithm: Thompson draws and L-BFGS-B seeds', () => {
  // One draw as the loop made it before its draws shared a factor: the covariance on the grid factored for this draw alone.
  const drawOf = (surrogate: GpSurrogate, mean: readonly number[], grid: readonly (readonly number[])[], k: Key) => {
    const cov = surrogate.covariance(grid)
    const scale = Math.max(...toFlat(diagonal(cov)), 1e-300)
    const l = choleskyJitter(div(cov, scale)).l
    const z = normal(k, [grid.length, 1])
    return toFlat(add(asTensor(mean), mul(reshape(matmul(l, z), [-1]), Math.sqrt(scale))))
  }
  const kernel = { lengthScales: [0.15], kernelScale: 20, noise: 1e-6 }

  it('draws a Thompson batch from one factor, each draw the one its own key gives', () => {
    const alg = bayesianOptimisationAlgorithm(forrester, unit, {
      init: 4,
      grid: 41,
      kernel,
      acquisition: 'thompson',
      batch: { size: 3 },
    })
    const root = key(5)
    const s = alg.init(root)
    // The proposal's key is foldIn(root, 2): the first draw takes foldIn(k, 0), batch member j foldIn(foldIn(k, 2), j).
    const k = foldIn(root, 2)
    const surrogate = gpSurrogate(s.x, s.y, kernel)
    expect(s.draw).toEqual(drawOf(surrogate, s.mean, s.grid, foldIn(k, 0)))
    for (const j of [1, 2]) {
      const want = drawOf(surrogate, s.mean, s.grid, foldIn(foldIn(k, 2), j)).map((v) => -v)
      expect(s.batchAcquisition?.[j]).toEqual(want)
    }
  })

  it('draws Thompson batch members under a liar from the conditioned surrogate', () => {
    const alg = bayesianOptimisationAlgorithm(forrester, unit, {
      init: 4,
      grid: 41,
      kernel,
      acquisition: 'thompson',
      batch: { size: 2, strategy: 'constant-liar-min' },
    })
    const root = key(9)
    const s = alg.init(root)
    const k = foldIn(root, 2)
    expect(s.draw).toEqual(drawOf(gpSurrogate(s.x, s.y, kernel), s.mean, s.grid, foldIn(k, 0)))
    const xs = [...s.x, s.next]
    const ys = [...s.y, Math.min(...s.y)]
    const conditioned = gpSurrogate(xs, ys, kernel)
    const mean = conditioned.predict(s.grid).mean
    const want = drawOf(conditioned, mean, s.grid, foldIn(foldIn(k, 2), 1)).map((v) => -v)
    expect(s.batchAcquisition?.[1]).toEqual(want)
  })

  it('refines from the three best grid points by L-BFGS-B (points pinned from the sort-based seeding)', () => {
    const s = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4, grid: 21, search: 'lbfgsb' }), 3)
    const pinned = [
      0.5408851159736514, 0.29699058923870325, 0.15125859342515469, 0.8780519478023052, 0, 0.19212241149331652,
      0.16874837341949334,
    ]
    expect(s.x.map((p) => p[0])).toEqual(pinned.map((v) => expect.closeTo(v, 10)))
    expect(s.next[0]).toBeCloseTo(0.4156896124518353, 10)
    const branin = ([a = 0, b = 0]: readonly number[]): number =>
      (b - (5.1 / (4 * Math.PI ** 2)) * a * a + (5 / Math.PI) * a - 6) ** 2 +
      10 * (1 - 1 / (8 * Math.PI)) * Math.cos(a) +
      10
    const box = { lo: [-5, 0], hi: [10, 15] }
    const options = { init: 5, grid: 11, search: 'lbfgsb', acquisition: 'ucb' } as const
    const t = runAlgorithm(bayesianOptimisationAlgorithm(branin, box, options), { maxSteps: 3, seed: 1 }).state
    const points = [
      [2.9212403809651732, 7.190369185991585],
      [-3.3379705948755145, 14.847779567353427],
      [1.5568287763744593, 1.7106405459344387],
      [9.328648280352354, 9.074739692732692],
      [7.248446117155254, 2.3914665961638093],
      [-5, 9.306158478969918],
      [2.722774062041931, 15],
      [-5, 0],
    ]
    expect(t.x).toEqual(points.map((p) => p.map((v) => expect.closeTo(v, 9))))
  })
})

describe('the points tried on the tape of bayesianOptimisationAlgorithm', () => {
  const f = (x: readonly number[]): number => ((x[0] ?? 0) - 0.3) ** 2 + ((x[1] ?? 0) + 0.2) ** 2
  const square = { lo: [-1, -1], hi: [1, 1] }

  it('are the initial design and then each batch, and give the values on the tape again', () => {
    for (const batch of [1, 3]) {
      const options = { init: 4, grid: 9, maxIterations: 5, ...(batch > 1 ? { batch: { size: batch } } : {}) }
      const { observed, state } = observedRun(
        bayesianOptimisationAlgorithm(f, square, options),
        bayesianOptimisationChannels,
        { point: true, value: true },
        { maxSteps: 3, seed: 0 },
      )
      const points = observed.point.values.map((p) => toArray(p) as number[][])
      expect(points.map((p) => p.length)).toEqual([4, batch, batch, batch])
      expect(points.flat()).toEqual(state.x)
      expect(points.map((p) => f(p.at(-1) as number[]))).toEqual(Array.from(observed.value.values.data))
    }
  })

  it('stay off a tape that does not ask for them', () => {
    const rec = recorder()
    runAlgorithm(bayesianOptimisationAlgorithm(f, square, { grid: 9, maxIterations: 5 }), {
      maxSteps: 2,
      seed: 0,
      tracer: rec,
    })
    expect(rec.events.filter((e) => e.type === 'tensor')).toEqual([])
  })
})

/** The best value found, less the known minimum, averaged over three seeds. */
const regret = (make: () => ReturnType<typeof bayesianOptimisationAlgorithm>, steps: number, optimum: number): number =>
  [0, 1, 2].reduce((sum, seed) => sum + (runAlgorithm(make(), { maxSteps: steps, seed }).state.best - optimum) / 3, 0)

/** A testbed of the library as the loop's objective and box. */
function testbed(f: TestFunction): {
  readonly objective: (x: readonly number[]) => number
  readonly box: { readonly lo: number[]; readonly hi: number[] }
  readonly minimum: number
} {
  return {
    objective: (x) => item(f.f(tensor([...x]))),
    box: { lo: f.bounds.map((b) => b[0] as number), hi: f.bounds.map((b) => b[1] as number) },
    minimum: f.minimum,
  }
}

// Gardner et al. (2014), first simulation: the best point that satisfies the constraint has value -1.999986.
const wave = ([a = 0, b = 0]: readonly number[]): number => Math.cos(2 * a) * Math.cos(b) + Math.sin(a)
const disc = ([a = 0, b = 0]: readonly number[]): number => Math.cos(a) * Math.cos(b) - Math.sin(a) * Math.sin(b) - 0.5
const square6 = { lo: [0, 0], hi: [6, 6] }

describe('bayesianOptimisationAlgorithm with a forest surrogate', () => {
  for (const f of [branin(), ackley()])
    it(`beats the same number of random points on ${f.name}, by the median of five seeds`, () => {
      const median = (v: number[]): number => [...v].sort((p, q) => p - q)[2] as number
      const { objective, box, minimum } = testbed(f)
      const found = [0, 1, 2, 3, 4].map(
        (seed) =>
          runAlgorithm(bayesianOptimisationAlgorithm(objective, box, { init: 8, surrogate: 'forest' }), {
            maxSteps: 22,
            seed,
          }).state.best - minimum,
      )
      // 30 points drawn uniformly over the box.
      const drawn = [0, 1, 2, 3, 4].map((seed) => {
        const u = toArray(uniform(key(seed), [30, box.lo.length])) as number[][]
        const at = (p: number[]): number[] =>
          p.map((v, j) => (box.lo[j] as number) + v * ((box.hi[j] as number) - (box.lo[j] as number)))
        return Math.min(...u.map((p) => objective(at(p)))) - minimum
      })
      expect(median(found), f.name).toBeLessThan(median(drawn))
    })

  it('draws every fourth proposal at random, and every proposal when asked', () => {
    const alg = bayesianOptimisationAlgorithm(forrester, unit, { init: 4, surrogate: 'forest' })
    const flags = [...iterate(alg, { maxSteps: 8, seed: 0 })].map((s) => s.state.random)
    expect(flags).toEqual([false, false, false, true, false, false, false, true, false])
    const all = last(bayesianOptimisationAlgorithm(forrester, unit, { init: 4, interleaveRandom: 1 }), 5)
    expect(all.random).toBe(true)
    expect(new Set(all.x.map((p) => p[0])).size).toBe(all.x.length)
  })

  it('draws one tree under Thompson sampling, and fills a batch', () => {
    const s = last(
      bayesianOptimisationAlgorithm(forrester, unit, {
        init: 6,
        grid: 51,
        surrogate: { trees: 8 },
        acquisition: 'thompson',
        interleaveRandom: 0,
        batch: { size: 3 },
      }),
      2,
    )
    expect(s.batch).toHaveLength(3)
    expect(s.draw).toHaveLength(51)
    // A draw is flat between the splits of its tree, and the proposal is one of its minimisers.
    expect(s.draw?.[s.nextIndex]).toBe(Math.min(...(s.draw as number[])))
    const liar = last(
      bayesianOptimisationAlgorithm(forrester, unit, { init: 6, surrogate: 'forest', batch: { size: 2 } }),
      2,
    )
    expect(liar.evaluations).toBe(10)
    expect(liar.fantasies).toHaveLength(1)
  })
})

describe('bayesianOptimisationAlgorithm with constraints', () => {
  it('finds the best point that satisfies them', () => {
    const s = runAlgorithm(bayesianOptimisationAlgorithm(wave, square6, { init: 6, constraints: [disc] }), {
      maxSteps: 18,
      seed: 1,
    }).state
    expect(s.best).toBeLessThan(-1.98)
    expect(disc(s.bestX)).toBeLessThanOrEqual(0)
    expect(s.feasible).toBe(s.constraintValues?.filter(([v = 1]) => v <= 0).length)
    expect(s.probabilityFeasible).toHaveLength(s.grid.length)
    expect(s.best).toBe(Math.min(...s.y.filter((_, i) => (s.constraintValues?.[i]?.[0] ?? 1) <= 0)))
  })

  it('looks for a point that satisfies them before it looks for a good one', () => {
    const s = last(
      bayesianOptimisationAlgorithm(forrester, unit, {
        init: [[0], [0.2], [0.4]],
        grid: 51,
        constraints: [(x) => 0.9 - (x[0] ?? 0)],
      }),
      0,
    )
    expect(s.best).toBe(Number.POSITIVE_INFINITY)
    expect(s.bestX).toEqual([])
    expect(s.acquisition).toEqual(s.probabilityFeasible)
    expect(s.next[0]).toBeGreaterThan(0.4)
  })

  it('goes on in batches and with a forest', () => {
    const s = last(
      bayesianOptimisationAlgorithm(wave, square6, {
        init: 8,
        constraints: [disc],
        surrogate: 'forest',
        batch: { size: 3 },
      }),
      4,
    )
    expect(s.evaluations).toBe(20)
    expect(s.constraintValues).toHaveLength(20)
    expect(s.batch).toHaveLength(3)
    expect(disc(s.bestX)).toBeLessThanOrEqual(0)
  })
})

describe('bayesianOptimisationAlgorithm on the log scale', () => {
  // Spans five orders of magnitude, with its minimum 1 at (0.6, 0.2).
  const skew = ([a = 0, b = 0]: readonly number[]): number => Math.exp(12 * ((a - 0.6) ** 2 + (b - 0.2) ** 2))
  const square1 = { lo: [0, 0], hi: [1, 1] }

  it('models the logarithm and finds a minimum the plain surrogate misses', () => {
    const logged = regret(() => bayesianOptimisationAlgorithm(skew, square1, { init: 6, logCost: true }), 8, 1)
    const plain = regret(() => bayesianOptimisationAlgorithm(skew, square1, { init: 6 }), 8, 1)
    expect(logged).toBeLessThan(0.01)
    expect(plain).toBeGreaterThan(10 * logged)
  })

  it('refuses an objective that is not positive', () => {
    const alg = bayesianOptimisationAlgorithm(forrester, unit, { init: 4, logCost: true })
    expect(() => alg.init(key(0))).toThrow(/objective is positive/)
  })
})

describe('bayesianOptimisationAlgorithm with q-EI batches', () => {
  it('fills a batch with distinct points that do better together', () => {
    const s = last(bayesianOptimisationAlgorithm(wave, square6, { init: 6, batch: { size: 4, strategy: 'qei' } }), 4)
    expect(new Set(s.batchIndices).size).toBe(4)
    expect(s.best).toBeLessThan(-1.9)
  })

  it('refuses options that do not go together', () => {
    const make = (options: Parameters<typeof bayesianOptimisationAlgorithm>[2]) => () =>
      bayesianOptimisationAlgorithm(forrester, unit, options)
    expect(make({ surrogate: 'forest', search: 'lbfgsb' })).toThrow(/no gradient/)
    expect(make({ surrogate: 'forest', batch: { size: 2, strategy: 'qei' } })).toThrow(/joint covariance/)
    expect(make({ surrogate: 'forest', kernel: { lengthScales: [1], kernelScale: 1, noise: 0 } })).toThrow(/no kernel/)
    expect(make({ constraints: [disc], acquisition: 'ucb' })).toThrow(/constraints go with/)
    expect(make({ constraints: [disc], search: 'lbfgsb' })).toThrow(/on the grid/)
    expect(make({ logCost: true, acquisition: 'pi' })).toThrow(/log-scale/)
    expect(make({ constraints: [disc], batch: { size: 2, strategy: 'qei' } })).toThrow(/q-EI batches/)
    expect(make({ interleaveRandom: -1 })).toThrow(/whole number/)
  })
})
