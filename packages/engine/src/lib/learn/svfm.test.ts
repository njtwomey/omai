import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { key, normal, uniform } from '../random/index.ts'
import { add, less, mul, neg, reshape, type Tensor, toArray, toFlat, where } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { svfm, svfmAlgorithm } from './svfm.ts'

/** The failure cases of a neural ODE in one dimension (Twomey et al. 2020, fig. 1): start x, end y. */
function failure(kind: 'splitting' | 'crossing', n: number): { x: Tensor; y: Tensor } {
  const side = where(less(uniform(key(2), [n]), 0.5), -1, 1) as Tensor
  const jitter = mul(normal(key(1), [n]), 0.05) as Tensor
  const noise = mul(normal(key(3), [n]), 0.05) as Tensor
  if (kind === 'crossing') {
    const start = add(side, jitter) as Tensor
    return { x: reshape(start, [n, 1]) as Tensor, y: neg(start) as Tensor }
  }
  return { x: reshape(jitter, [n, 1]) as Tensor, y: add(side, noise) as Tensor }
}

const split = failure('splitting', 60)
const crossing = failure('crossing', 60)

describe('svfm', () => {
  it('splits: two fields end near +1 and -1 with weights near a half, where one field ends in the middle', () => {
    const two = svfm({ components: 2, steps: 300 }).fit(split, { key: key(0) })
    const ends = toArray(two.components(split.x).means) as number[][][]
    const first = [ends[0]?.[0]?.[0] ?? 0, ends[1]?.[0]?.[0] ?? 0].sort((a, b) => a - b)
    expect(first[0]).toBeCloseTo(-1, 0)
    expect(first[1]).toBeCloseTo(1, 0)
    const weights = toArray(two.components(split.x).weights) as number[][]
    for (const w of weights[0] ?? []) expect(Math.abs(w - 0.5)).toBeLessThan(0.25)
    // Each row is within a few hundredths of one of its component ends; with one field, no row is.
    const truth = toFlat(split.y)
    const near = truth.map((y, b) =>
      Math.min(Math.abs((ends[0]?.[b]?.[0] ?? 0) - y), Math.abs((ends[1]?.[b]?.[0] ?? 0) - y)),
    )
    expect(near.reduce((s, v) => s + v, 0) / near.length).toBeLessThan(0.15)
    const one = toFlat(
      svfm({ components: 1, steps: 300 })
        .fit(split, { key: key(0) })
        .predict(split.x),
    )
    const off = one.map((v, b) => Math.abs(v - (truth[b] ?? 0)))
    expect(off.reduce((s, v) => s + v, 0) / off.length).toBeGreaterThan(0.8)
  })

  it('splits under forward filtering too', () => {
    const fitted = svfm({ components: 2, selection: 'forward-filtering', steps: 400 }).fit(split, { key: key(0) })
    const ends = toArray(fitted.components(split.x).means) as number[][][]
    const first = [ends[0]?.[0]?.[0] ?? 0, ends[1]?.[0]?.[0] ?? 0].sort((a, b) => a - b)
    expect(first[0]).toBeCloseTo(-1, 0)
    expect(first[1]).toBeCloseTo(1, 0)
  })

  it('crosses: a mixture swaps two groups of points that one field cannot', () => {
    const one = svfm({ components: 1, steps: 400 }).fit(crossing, { key: key(0) })
    const two = svfm({ components: 2, steps: 400 }).fit(crossing, { key: key(0) })
    expect(one.score(crossing)).toBeLessThan(0.1)
    expect(two.score(crossing)).toBeGreaterThan(0.7)
  })

  it('with one component is a neural ODE: its end is the RK4 solution of the fitted field', () => {
    const fitted = svfm({ components: 1, hidden: 6, steps: 5, grid: 4 }).fit(split, { key: key(1) })
    const { fields } = fitted.params
    const at = (a: number[][][], i: number, j: number, k: number): number => a[i]?.[j]?.[k] ?? Number.NaN
    const field = (z: number, t: number): number => {
      const [l0, l1] = fields
      let out = at(l1?.bias ?? [], 0, 0, 0)
      for (let j = 0; j < 6; j++) {
        const hidden = Math.max(
          0,
          at(l0?.weight ?? [], 0, 0, j) * z + at(l0?.weight ?? [], 0, 1, j) * t + at(l0?.bias ?? [], 0, 0, j),
        )
        out += hidden * at(l1?.weight ?? [], 0, j, 0)
      }
      return out
    }
    const dt = 1 / 4
    const solve = (z0: number): number => {
      let z = z0
      for (let i = 0; i < 4; i++) {
        const t = i * dt
        const k1 = field(z, t)
        const k2 = field(z + (dt / 2) * k1, t + dt / 2)
        const k3 = field(z + (dt / 2) * k2, t + dt / 2)
        const k4 = field(z + dt * k3, t + dt)
        z += (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
      }
      return z
    }
    const starts = toFlat(split.x)
    const ends = toFlat(fitted.components(split.x).means)
    starts.forEach((z, b) => {
      expect(ends[b]).toBeCloseTo(solve(z), 10)
    })
    expect(toFlat(fitted.predict(split.x))).toEqual(ends)
  })
})

describe('the objective', () => {
  it('has the mixture density, transport and variance parts of the paper, checked against scalar loops on the fitted model', () => {
    const n = 60
    const T = 4
    const run = runAlgorithm(
      svfmAlgorithm(split, {
        components: 2,
        hidden: 5,
        grid: T,
        steps: 1,
        learningRate: 1e-12,
        batchSize: n,
        losses: { transport: 0.5, variance: 2 },
      }),
      { maxSteps: 1 },
    )
    const s = run.state
    const cube = (v: unknown): number[][][] => toArray(v as Tensor) as number[][][]
    const at = (a: number[][][], i: number, j: number, k: number): number => a[i]?.[j]?.[k] ?? Number.NaN
    const [f0, f1] = s.params.fields
    const [w0, b0, w1, b1] = [cube(f0?.weight), cube(f0?.bias), cube(f1?.weight), cube(f1?.bias)]
    const [pw, pb] = [cube(s.params.prior[0]?.weight), cube(s.params.prior[0]?.bias)]
    const noise = Math.exp(toFlat(s.params.logNoise as Tensor)[0] ?? Number.NaN)
    const field = (k: number, z: number, t: number): number => {
      let out = at(b1, k, 0, 0)
      for (let j = 0; j < 5; j++) {
        const hidden = Math.max(0, at(w0, k, 0, j) * z + at(w0, k, 1, j) * t + at(b0, k, 0, j))
        out += hidden * at(w1, k, j, 0)
      }
      return out
    }
    const dt = 1 / T
    const step = (k: number, z: number, t: number): number => {
      const k1 = field(k, z, t)
      const k2 = field(k, z + (dt / 2) * k1, t + dt / 2)
      const k3 = field(k, z + (dt / 2) * k2, t + dt / 2)
      const k4 = field(k, z + dt * k3, t + dt)
      return z + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    }
    const xs = toFlat(split.x)
    const ys = toFlat(split.y)
    let nll = 0
    let transport = 0
    let variance = 0
    xs.forEach((x, b) => {
      const logits = [0, 1].map((k) => 0.2 * (at(pw, 0, 0, k) * x + at(pb, 0, 0, k)))
      const top = Math.max(...logits)
      const sum = logits.reduce((acc, l) => acc + Math.exp(l - top), 0)
      const pi = logits.map((l) => Math.exp(l - top) / sum)
      const density = [0, 1].map((k) => {
        let z = x
        const fields: number[] = []
        for (let i = 0; i < T; i++) {
          const next = step(k, z, i * dt)
          transport += ((pi[k] ?? 0) * (next - z) ** 2) / (n * T)
          z = next
          fields.push(field(k, z, (i + 1) * dt))
        }
        const mean = fields.reduce((acc, f) => acc + f, 0) / T
        variance += fields.reduce((acc, f) => acc + (pi[k] ?? 0) * (f - mean) ** 2, 0) / (n * T)
        const miss = ((ys[b] ?? 0) - z) / noise
        return ((pi[k] ?? 0) * Math.exp(-0.5 * miss * miss)) / (noise * Math.sqrt(2 * Math.PI))
      })
      nll -= Math.log((density[0] ?? 0) + (density[1] ?? 0)) / n
    })
    expect(s.predictive).toBeCloseTo(nll, 6)
    expect(s.transport).toBeCloseTo(transport, 8)
    expect(s.variance).toBeCloseTo(variance, 8)
    expect(s.loss).toBeCloseTo(nll + 0.5 * transport + 2 * variance, 6)
  })

  const final = (selection: 'pick-and-stick' | 'forward-filtering', transport: number, variance: number) =>
    runAlgorithm(svfmAlgorithm(split, { components: 2, selection, steps: 150, losses: { transport, variance } }), {
      maxSteps: 150,
    }).state

  it('takes the variance loss to near zero when it is weighted, under pick and stick', () => {
    expect(final('pick-and-stick', 0, 20).variance).toBeLessThan(final('pick-and-stick', 0, 0).variance / 10)
  })

  it('takes the variance loss to near zero when it is weighted, under forward filtering', () => {
    expect(final('forward-filtering', 0, 20).variance).toBeLessThan(final('forward-filtering', 0, 0).variance / 10)
  })

  it('takes the transport loss down when it is weighted, under forward filtering', () => {
    expect(final('forward-filtering', 20, 0).transport).toBeLessThan(final('forward-filtering', 0, 0).transport * 0.8)
  })
})

describe('the weights and paths', () => {
  const x = split.x
  it('sum to one at every grid time, stay put under pick and stick and keep the mixture mean under the filter', () => {
    const T = 4
    for (const selection of ['pick-and-stick', 'forward-filtering'] as const) {
      const fitted = svfm({ components: 3, selection, grid: T, steps: 3, hidden: 6 }).fit(split, { key: key(0) })
      const { weights, paths } = fitted.paths(x, { frames: 1 })
      expect(weights.shape).toEqual([T + 1, 60, 3])
      expect(paths.shape).toEqual([T + 1, 3, 60, 1])
      const w = toArray(weights) as number[][][]
      for (const grid of w) for (const row of grid) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
      if (selection === 'pick-and-stick') expect(w[T]).toEqual(w[0])
      // The filter's moment matching makes each component's state a convex mixture of the states the components arrived at,
      // and the mean of the mixture is what predict returns.
      const p = toArray(paths) as number[][][][]
      const ends = toArray(fitted.components(x).means) as number[][][]
      const mixed = toArray(fitted.components(x).weights) as number[][]
      toFlat(fitted.predict(x)).forEach((value, b) => {
        const arrived = [0, 1, 2].map((j) => p[T]?.[j]?.[b]?.[0] ?? 0)
        let expected = 0
        for (let k = 0; k < 3; k++) {
          const end = ends[k]?.[b]?.[0] ?? 0
          expected += (mixed[b]?.[k] ?? 0) * end
          if (selection === 'pick-and-stick') expect(end).toBeCloseTo(arrived[k] ?? 0, 12)
          else {
            expect(end).toBeGreaterThanOrEqual(Math.min(...arrived) - 1e-12)
            expect(end).toBeLessThanOrEqual(Math.max(...arrived) + 1e-12)
          }
        }
        expect(value).toBeCloseTo(expected, 12)
      })
    }
  })

  it('agree between the components, the paths and the samples: a sampled row is on the path of the component it follows', () => {
    const T = 5
    const rows = 400
    const start = reshape(mul(uniform(key(9), [rows]), 0.05), [rows, 1]) as Tensor
    for (const selection of ['pick-and-stick', 'forward-filtering'] as const) {
      const fitted = svfm({ components: 2, selection, steps: 60 }).fit(split, { key: key(0) })
      const drawn = fitted.sample(start, key(5), { frames: 2 })
      const all = fitted.paths(start, { frames: 2 })
      expect(drawn.paths.shape).toEqual([2 * T + 1, rows, 1])
      expect(drawn.components.shape).toEqual([T, rows])
      const c = toArray(drawn.components) as number[][]
      const sampled = toArray(drawn.paths) as number[][][]
      const every = toArray(all.paths) as number[][][][]
      for (let f = 1; f <= 2 * T; f++) {
        for (const b of [0, 17, 203, 399]) {
          const comp = c[Math.floor((f - 1) / 2)]?.[b] ?? -1
          expect(sampled[f]?.[b]?.[0]).toBeCloseTo(every[f]?.[comp]?.[b]?.[0] ?? Number.NaN, 12)
        }
      }
      expect(sampled[0]).toEqual(toArray(start) as number[][])
      if (selection === 'pick-and-stick') {
        // A row keeps its component, and the shares of the rows are the weights.
        for (let i = 1; i < T; i++) expect(c[i]).toEqual(c[0])
        const share = (c[0] ?? []).filter((k) => k === 0).length / rows
        const w = (toArray(fitted.components(start).weights) as number[][]).reduce((a, r) => a + (r[0] ?? 0), 0) / rows
        expect(Math.abs(share - w)).toBeLessThan(0.08)
      }
    }
  })
})

describe('the estimator', () => {
  it('works on a state of two coordinates, and reports the weights and where the components go in a query', () => {
    const start = normal(key(4), [30, 2]) as Tensor
    const end = normal(key(5), [30, 2]) as Tensor
    const fitted = svfm({
      components: 2,
      steps: 2,
      hidden: 4,
      grid: 2,
      batchSize: 10,
      selection: 'forward-filtering',
    }).fit({ x: start, y: end }, { key: key(0) })
    expect(fitted.predict(start).shape).toEqual([30, 2])
    expect(fitted.components(start).means.shape).toEqual([2, 30, 2])
    expect(fitted.components(start).spread.shape).toEqual([2, 30])
    expect(fitted.paths(start, { frames: 3 }).paths.shape).toEqual([7, 2, 30, 2])
    const q = svfm({ steps: 2, hidden: 4 })
      .withObservables({ predict: 'all' })
      .fit(split, { key: key(0) })
      .query(split.x)
    expect(q.observed['query/prior'].shape).toEqual([60, 2])
    expect(q.observed['query/weights'].shape).toEqual([60, 2])
    expect(q.observed['query/means'].shape).toEqual([2, 60, 1])
  })

  it('refuses options out of range, ends of the wrong length, queries of the wrong width and no frames', () => {
    const code = (f: () => unknown): string | undefined => {
      try {
        f()
      } catch (e) {
        return e instanceof OmaiError ? e.code : 'other'
      }
      return undefined
    }
    expect(code(() => svfm({ components: 0 }))).toBe('value')
    expect(code(() => svfm({ stickiness: 1 }))).toBe('value')
    expect(code(() => svfm({ losses: { transport: -1 } }))).toBe('value')
    expect(code(() => svfm({ learningRate: 0 }))).toBe('value')
    expect(code(() => svfmAlgorithm({ x: [[0], [1]], y: [1] }))).toBe('shape')
    const fitted = svfm({ steps: 1, hidden: 3 }).fit(split, { key: key(0) })
    expect(code(() => fitted.predict([[1, 2]]))).toBe('shape')
    expect(code(() => fitted.paths(split.x, { frames: 0 }))).toBe('value')
  })
})
