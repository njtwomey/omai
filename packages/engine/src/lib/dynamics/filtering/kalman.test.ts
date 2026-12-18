import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import { arange, item, reshape, sin, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { observedRun, policies, recorder, runAlgorithm, stateToJson } from '../../trace/index.ts'
import {
  kalmanFilter,
  kalmanFilterAlgorithm,
  kalmanFilterChannels,
  kalmanLogLikelihood,
  nees,
  nisTest,
  rtsSmoother,
  rtsSmootherAlgorithm,
  rtsSmootherChannels,
  steadyStateKalman,
} from './kalman.ts'

describe('the Kalman filter', () => {
  it('equals batch weighted least squares on a static linear-Gaussian model (property)', () => {
    fc.assert(
      fc.property(
        fc.array(fc.double({ min: -3, max: 3, noNaN: true }), { minLength: 2, maxLength: 8 }),
        fc.double({ min: 0.1, max: 4, noNaN: true }),
        (zs, r) => {
          // x is a fixed 2-vector observed through h_t = [1, t]; prior N(0, 10 I).
          const model = {
            F: [
              [1, 0],
              [0, 1],
            ],
            H: [[1, 0]],
            Q: [
              [0, 0],
              [0, 0],
            ],
            R: [[r]],
            x0: [0, 0],
            P0: [
              [10, 0],
              [0, 10],
            ],
          }
          // A time-varying H is the same as stacking the observations: use the information form directly.
          let a = 0.1
          let b = 0
          let c = 0.1
          let u = 0
          let v = 0
          zs.forEach((z, t) => {
            a += 1 / r
            b += t / r
            c += (t * t) / r
            u += z / r
            v += (t * z) / r
          })
          const det = a * c - b * b
          const ls = [(c * u - b * v) / det, (a * v - b * u) / det]
          // Run the filter with the time-varying observation row by augmenting time into F: x = [x1, x2], z = x1 + t x2.
          let x = [0, 0]
          let P = [10, 0, 0, 10]
          zs.forEach((z, t) => {
            const f = kalmanFilter({ ...model, H: [[1, t]], x0: x, P0: [P.slice(0, 2), P.slice(2)] }, [[z]])
            x = toFlat(f.means)
            P = toFlat(f.covariances)
          })
          return Math.abs((x[0] ?? 0) - (ls[0] ?? 0)) < 1e-8 && Math.abs((x[1] ?? 0) - (ls[1] ?? 0)) < 1e-8
        },
      ),
      { numRuns: 30 },
    )
  })

  const cv = {
    F: [
      [1, 1],
      [0, 1],
    ],
    H: [[1, 0]],
    Q: [
      [0.01, 0],
      [0, 0.01],
    ],
    R: [[1]],
    x0: [0, 0],
    P0: [
      [1, 0],
      [0, 1],
    ],
  }

  it('skips missing observations and smooths through gaps', () => {
    const z = [[1], [Number.NaN], [3], [Number.NaN], [5]]
    const f = kalmanFilter(cv, z)
    expect(f.observed).toEqual([1, 0, 1, 0, 1])
    expect(Number.isNaN(f.nis[1] ?? 0)).toBe(true)
    const s = rtsSmoother(cv, f)
    const m = toFlat(s.means)
    // The smoothed position at the gap lies between its neighbours.
    expect((m[2] ?? 0) > (m[0] ?? 0) && (m[2] ?? 0) < (m[4] ?? 0)).toBe(true)
  })

  it('the log-likelihood is differentiable in the noise variance', () => {
    const z = [[0.5], [1.7], [2.2], [3.9]]
    const ll = (r: Value): Value => kalmanLogLikelihood({ ...cv, R: reshape(r, [1, 1]) }, z)
    const g = item(grad(ll)(tensor(1.3)))
    const h = 1e-6
    const fd = (item(ll(tensor(1.3 + h))) - item(ll(tensor(1.3 - h)))) / (2 * h)
    expect(Math.abs(g - fd)).toBeLessThan(1e-6)
  })

  it('the time-varying covariance converges to the steady state, and a correct model is consistent', () => {
    const ss = steadyStateKalman(cv.F, cv.H, cv.Q, cv.R)
    const T = 200
    const noise = toFlat(normal(key(5), [T, 3]))
    const xs: number[][] = []
    const zs: number[][] = []
    let x = [0, 0]
    for (let t = 0; t < T; t++) {
      x = [(x[0] ?? 0) + (x[1] ?? 0) + 0.1 * (noise[3 * t] ?? 0), (x[1] ?? 0) + 0.1 * (noise[3 * t + 1] ?? 0)]
      xs.push(x)
      zs.push([(x[0] ?? 0) + (noise[3 * t + 2] ?? 0)])
    }
    const f = kalmanFilter(cv, zs)
    const Plast = toFlat(f.predictedCovariances).slice(-4)
    toFlat(ss.prior).forEach((v, i) => {
      expect(Math.abs(v - (Plast[i] ?? 0))).toBeLessThan(1e-6)
    })
    expect(nisTest(f).consistent).toBe(true)
    const e = nees(f, xs)
    expect(e.reduce((a, b) => a + b, 0) / T).toBeLessThan(3)
  })
})

describe('what the filter and the smoother put on the tape', () => {
  // Two sensors, with one reading missing at the second step and both at the third.
  const model = {
    F: [
      [1, 0.5],
      [0, 1],
    ],
    H: [
      [1, 0],
      [0, 1],
    ],
    Q: [
      [0.1, 0],
      [0, 0.1],
    ],
    R: [
      [1, 0],
      [0, 1],
    ],
    x0: [0, 0],
    P0: [
      [1, 0],
      [0, 2],
    ],
  }
  const z = [
    [1, 0.5],
    [Number.NaN, 1],
    [Number.NaN, Number.NaN],
    [2, 1.5],
  ]

  it('the channels are the moments the filter returns, and the innovation covers what was observed', () => {
    const { algorithm, steps } = kalmanFilterAlgorithm(model, z)
    const { observed } = observedRun(algorithm, kalmanFilterChannels, 'all', { maxSteps: steps })
    const f = kalmanFilter(model, z)
    const flat = (name: keyof typeof observed & `filter/${string}`) => observed[name].values.flatMap((v) => toFlat(v))
    // Step 0 holds the prior.
    expect(flat('filter/cov')).toEqual([...toFlat(tensor(model.P0)), ...toFlat(f.covariances)])
    expect(flat('filter/predicted-mean')).toEqual(toFlat(f.predictedMeans))
    expect(flat('filter/predicted-cov')).toEqual(toFlat(f.predictedCovariances))
    expect(Array.from(observed['filter/innovation'].steps.data)).toEqual([1, 2, 4])
    expect(observed['filter/innovation'].values.map((v) => v.shape)).toEqual([[2], [1], [2]])
    expect(observed['filter/gain'].values.map((v) => v.shape)).toEqual([
      [2, 2],
      [2, 1],
      [2, 2],
    ])
    // The second step saw the second sensor alone: y = z - x_pred, S = P_pred + R, K = P_pred H^T / S.
    const x = toFlat(f.predictedMeans).slice(2, 4)
    const P = toFlat(f.predictedCovariances).slice(4, 8)
    const second = (name: 'filter/innovation' | 'filter/innovation-cov' | 'filter/gain') =>
      toFlat(observed[name].values[1] as Value)
    expect(second('filter/innovation')[0]).toBeCloseTo(1 - (x[1] ?? 0), 12)
    const S = second('filter/innovation-cov')[0] ?? 0
    expect(S).toBeCloseTo((P[3] ?? 0) + 1, 12)
    const K = second('filter/gain')
    expect(K[0]).toBeCloseTo((P[1] ?? 0) / S, 12)
    expect(K[1]).toBeCloseTo((P[3] ?? 0) / S, 12)
  })

  it('a default tape holds the two metrics and no tensor', () => {
    const rec = recorder()
    const { algorithm, steps } = kalmanFilterAlgorithm(model, z)
    runAlgorithm(algorithm, { maxSteps: steps, tracer: rec })
    const kinds = rec.events.flatMap((e) => (e.type === 'metric' || e.type === 'tensor' ? [`${e.type} ${e.name}`] : []))
    expect([...new Set(kinds)].sort()).toEqual(['metric logLikelihood', 'metric nis'])
  })

  it('the smoother records its pass backwards, ending at what it returns', () => {
    const f = kalmanFilter(model, z)
    const s = rtsSmoother(model, f)
    const { algorithm, steps } = rtsSmootherAlgorithm(model, f)
    const { observed } = observedRun(algorithm, rtsSmootherChannels, 'all', { maxSteps: steps })
    const inTimeOrder = (values: readonly Value[]) => [...values].reverse().flatMap((v) => toFlat(v))
    expect(inTimeOrder(observed['smoother/mean'].values)).toEqual(toFlat(s.means))
    expect(inTimeOrder(observed['smoother/cov'].values)).toEqual(toFlat(s.covariances))
    expect(inTimeOrder(observed['smoother/gain'].values)).toEqual(toFlat(s.gains as Value))
    // A tracer given to the function records the same pass.
    const rec = recorder()
    rtsSmoother(model, f, { tracer: rec, policy: policies.debug })
    const means = rec.events.flatMap((e) => (e.type === 'tensor' && e.name === 'smoother/mean' ? [e.values] : []))
    expect(means).toHaveLength(z.length)
    expect(rec.events.at(-1)).toMatchObject({ type: 'end', status: 'completed', reason: 'all 4 estimates smoothed' })
  })

  it('the state of the smoother holds the step it is at, not the pass so far', () => {
    const walk = { F: [[1]], H: [[1]], Q: [[0.1]], R: [[1]], x0: [0], P0: [[1]] }
    const f = kalmanFilter(walk, reshape(sin(arange(300)), [300, 1]))
    const { algorithm } = rtsSmootherAlgorithm(walk, f)
    const size = (steps: number): number =>
      JSON.stringify(stateToJson(runAlgorithm(algorithm, { maxSteps: steps }).state)).length
    // Keeping the pass in the state would copy it at every step, and make the later states larger.
    expect(size(250) / size(10)).toBeLessThan(2)
    const s = rtsSmoother(walk, f)
    expect([...toFlat(s.means)]).toHaveLength(300)
  })

  it('the smoother keeps the control inputs the filter predicted with', () => {
    const walk = { F: [[1]], H: [[1]], Q: [[1]], R: [[1]], x0: [0], P0: [[1]], B: [[1]] }
    // The state is pushed by 10 at the second step and is seen to have moved by 10: nothing is left to revise.
    const f = kalmanFilter(walk, [[0], [10]], { inputs: [[0], [10]] })
    expect(toFlat(f.means)).toEqual([0, 10])
    expect(toFlat(rtsSmoother(walk, f).means)).toEqual([0, 10])
  })

  it('the smoother of one observation is that filtered estimate', () => {
    const f = kalmanFilter(model, [[1, 0.5]])
    const s = rtsSmoother(model, f)
    expect([toFlat(s.means), s.gains]).toEqual([toFlat(f.means), undefined])
  })
})
