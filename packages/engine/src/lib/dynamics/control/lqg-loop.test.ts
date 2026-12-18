import { describe, expect, it } from 'vitest'
import { foldIn, key } from '../../random/index.ts'
import { add, matmul, neg, sub, tensor, toArray, toFlat, type Value } from '../../tensor/index.ts'
import { encodeState, nullTracer, runAlgorithm, startRun, stepContext } from '../../trace/index.ts'
import { type LqgLoopState, lqgLoopAlgorithm, lqgLoopChannels } from './lqg-loop.ts'
import { dlqe, dlqr } from './optimal.ts'

const scalar = { a: [[1.1]], b: [[1]], c: [[1]] }
const weights = { q: [[1]], r: [[1]], w: [[0.1]], v: [[0.2]] }
const k = dlqr(scalar.a, scalar.b, weights.q, weights.r).K
const estimator = dlqe(scalar.a, [[1]], scalar.c, weights.w, weights.v)
const kValue = (toArray(k) as number[][])[0]?.[0] ?? Number.NaN
const lValue = (toArray(estimator.L) as number[][])[0]?.[0] ?? Number.NaN
const pValue = (toArray(estimator.P) as number[][])[0]?.[0] ?? Number.NaN

/** Step an algorithm by hand, keeping the states. */
function stepsOf(
  loop: ReturnType<typeof lqgLoopAlgorithm>,
  count: number,
  seed: number,
  logged?: (path: string, value: unknown) => void,
): LqgLoopState[] {
  const run = startRun(nullTracer, { name: 'x', seed, config: {} })
  let state = loop.init(key(seed))
  const out: LqgLoopState[] = []
  for (let i = 0; i < count; i++) {
    const ctx = {
      ...stepContext(i, foldIn(key(seed), i), run),
      ...(logged === undefined ? {} : { log: logged, wants: () => true }),
    }
    state = loop.step(state, ctx)
    out.push(state)
  }
  return out
}

describe('lqgLoopAlgorithm', () => {
  it('without noise is the closed loop x+ = (A - B K) x, and the estimate closes on the state as (A - L C)^k', () => {
    const plant = {
      a: [
        [1, 1],
        [0, 1],
      ],
      b: [[0], [1]],
      c: [[1, 0]],
    }
    const w = {
      q: [
        [1, 0],
        [0, 1],
      ],
      r: [[1]],
      w: [
        [0, 0],
        [0, 0],
      ],
      v: [[0]],
    }
    const gain = dlqr(plant.a, plant.b, w.q, w.r).K
    const observer = dlqe(
      plant.a,
      [
        [1, 0],
        [0, 1],
      ],
      plant.c,
      [
        [0.1, 0],
        [0, 0.1],
      ],
      [[1]],
    ).L
    const loop = lqgLoopAlgorithm(plant, w, { k: gain, l: observer }, { x0: [1, -1], xHat0: [0, 0], steps: 12 })
    const states = stepsOf(loop, 12, 3)
    // The loop by hand: u = -K xHat, x+ = A x + B u, xHat+ = A xHat + B u + L (y - C xHat) with y = C x.
    let x: Value = tensor([[1], [-1]])
    let xHat: Value = tensor([[0], [0]])
    const a = tensor(plant.a)
    const b = tensor(plant.b)
    const c = tensor(plant.c)
    states.forEach((s) => {
      const u = neg(matmul(gain, xHat))
      const y = matmul(c, x)
      const innovation = sub(y, matmul(c, xHat))
      const nextX = add(matmul(a, x), matmul(b, u))
      const nextXHat = add(add(matmul(a, xHat), matmul(b, u)), matmul(observer, innovation))
      x = nextX
      xHat = nextXHat
      for (const i of [0, 1]) {
        expect(toFlat(s.x)[i]).toBeCloseTo(toFlat(x)[i] ?? Number.NaN, 10)
        expect(toFlat(s.xHat)[i]).toBeCloseTo(toFlat(xHat)[i] ?? Number.NaN, 10)
      }
    })
    const last = states.at(-1) as LqgLoopState
    expect(Math.hypot(...toFlat(last.x))).toBeLessThan(Math.hypot(1, 1))
  })

  it('has an estimation error of stationary variance P, the Riccati solution of the estimator', () => {
    const loop = lqgLoopAlgorithm(scalar, weights, { k, l: estimator.L }, { x0: [0.5], xHat0: [0], steps: 6000 })
    const states = stepsOf(loop, 6000, 7).slice(200)
    const errors = states.map((s) => (toFlat(s.x)[0] ?? 0) - (toFlat(s.xHat)[0] ?? 0))
    const mean = errors.reduce((a, e) => a + e, 0) / errors.length
    const variance = errors.reduce((a, e) => a + (e - mean) ** 2, 0) / errors.length
    expect(Math.abs(mean)).toBeLessThan(0.02)
    expect(variance / pValue).toBeGreaterThan(0.92)
    expect(variance / pValue).toBeLessThan(1.08)
  })

  it('has the long-run cost of the stationary covariance of (state, error), for feedback on the estimate and on the state', () => {
    const [a, b, q, r, w, v] = [1.1, 1, 1, 1, 0.1, 0.2]
    /** Stationary E[x^2] and E[(x - e)^2] of x+ = (a - b K) x + b K e + w, e+ = (a - L c) e + w - L v, by iterating. */
    type Two = readonly [readonly [number, number], readonly [number, number]]
    const times = (m: Two, n: Two): Two => [
      [m[0][0] * n[0][0] + m[0][1] * n[1][0], m[0][0] * n[0][1] + m[0][1] * n[1][1]],
      [m[1][0] * n[0][0] + m[1][1] * n[1][0], m[1][0] * n[0][1] + m[1][1] * n[1][1]],
    ]
    const theory = (onEstimate: boolean): number => {
      const closed = a - b * kValue
      const f: Two = onEstimate
        ? [
            [closed, b * kValue],
            [0, a - lValue],
          ]
        : [
            [closed, 0],
            [0, a - lValue],
          ]
      const ft: Two = [
        [f[0][0], f[1][0]],
        [f[0][1], f[1][1]],
      ]
      const noise: Two = [
        [w, w],
        [w, w + lValue * lValue * v],
      ]
      let s: Two = [
        [1, 0],
        [0, 1],
      ]
      for (let i = 0; i < 2000; i++) {
        const next = times(times(f, s), ft)
        s = [
          [next[0][0] + noise[0][0], next[0][1] + noise[0][1]],
          [next[1][0] + noise[1][0], next[1][1] + noise[1][1]],
        ]
      }
      const input = onEstimate ? s[0][0] - 2 * s[0][1] + s[1][1] : s[0][0]
      return q * s[0][0] + r * kValue * kValue * input
    }
    const average = (feedback: 'estimate' | 'state'): number => {
      const loop = lqgLoopAlgorithm(scalar, weights, { k, l: estimator.L }, { feedback, x0: [0], steps: 8000 })
      const states = stepsOf(loop, 8000, 11)
      return ((states.at(-1) as LqgLoopState).cost - (states[999] as LqgLoopState).cost) / 7000
    }
    const [onEstimate, onState] = [theory(true), theory(false)]
    // Knowing the state is worth something: the estimate adds the cost of its error.
    expect(onEstimate).toBeGreaterThan(onState * 1.02)
    expect(average('estimate') / onEstimate).toBeGreaterThan(0.9)
    expect(average('estimate') / onEstimate).toBeLessThan(1.1)
    expect(average('state') / onState).toBeGreaterThan(0.9)
    expect(average('state') / onState).toBeLessThan(1.1)
  })

  it('accepts a noise covariance that is singular: no noise on a coordinate means that coordinate follows its dynamics', () => {
    const plant = {
      a: [
        [1, 1],
        [0, 1],
      ],
      b: [[0], [1]],
      c: [[1, 0]],
    }
    const w = {
      q: [
        [1, 0],
        [0, 1],
      ],
      r: [[1]],
      w: [
        [0, 0],
        [0, 1],
      ],
      v: [[0.1]],
    }
    const gain = dlqr(plant.a, plant.b, w.q, w.r).K
    const observer = dlqe(
      plant.a,
      [
        [1, 0],
        [0, 1],
      ],
      plant.c,
      w.w,
      w.v,
    ).L
    const loop = lqgLoopAlgorithm(plant, w, { k: gain, l: observer }, { x0: [1, 0], steps: 5 })
    const [first] = stepsOf(loop, 1, 5)
    // The first coordinate moves by the second, which is zero, and no noise reaches it.
    expect(toFlat((first as LqgLoopState).x)[0]).toBeCloseTo(1, 12)
    // The noise acts on the second coordinate only: with no input yet it is all that moves it.
    expect(Math.abs(toFlat((first as LqgLoopState).x)[1] ?? 0)).toBeGreaterThan(0)
  })

  it('logs the contract paths each step, with the cost accumulating and the error the length of x - xHat', () => {
    const loop = lqgLoopAlgorithm(scalar, weights, { k, l: estimator.L }, { x0: [1], steps: 4 })
    const seen: Record<string, number[]> = {}
    stepsOf(loop, 4, 2, (path, value) => {
      const entry = seen[path] ?? []
      entry.push(typeof value === 'number' ? value : (toFlat(value as Value)[0] ?? Number.NaN))
      seen[path] = entry
    })
    expect(Object.keys(seen).sort()).toEqual(Object.keys(lqgLoopChannels).sort())
    const stage = seen['lqg/stageCost'] ?? []
    const cost = seen['lqg/cost'] ?? []
    cost.forEach((c, i) => {
      expect(c).toBeCloseTo(
        stage.slice(0, i + 1).reduce((acc, v) => acc + v, 0),
        12,
      )
    })
    const [x, xHat, error] = [seen['lqg/x'] ?? [], seen['lqg/xHat'] ?? [], seen['lqg/estimationError'] ?? []]
    error.forEach((e, i) => {
      expect(e).toBeCloseTo(Math.abs((x[i] ?? 0) - (xHat[i] ?? 0)), 12)
    })
  })

  it('resumes from a serialised state to the same states, since the noise of a step comes from its key', () => {
    const loop = lqgLoopAlgorithm(scalar, weights, { k, l: estimator.L }, { x0: [1], steps: 12 })
    const full = runAlgorithm(loop, { maxSteps: 13, seed: 4 }).state
    const half = runAlgorithm(loop, { maxSteps: 5, seed: 4 })
    const stored = encodeState(loop, half.state)
    expect(stored).toBeDefined()
    const resumed = runAlgorithm(loop, {
      maxSteps: 13,
      seed: 4,
      start: { state: stored, step: 5, serialised: true },
    }).state
    expect(toFlat(resumed.x)).toEqual(toFlat(full.x))
    expect(resumed.cost).toBeCloseTo(full.cost, 12)
    expect(full.step).toBe(12)
  })

  it('refuses matrices that do not fit together and a noise covariance that is not positive semi-definite', () => {
    expect(() => lqgLoopAlgorithm(scalar, weights, { k: [[1, 2]], l: estimator.L })).toThrow(
      expect.objectContaining({ code: 'shape' }),
    )
    expect(() => lqgLoopAlgorithm(scalar, weights, { k, l: estimator.L }, { x0: [1, 2] })).toThrow(
      expect.objectContaining({ code: 'shape' }),
    )
    expect(() => lqgLoopAlgorithm(scalar, { ...weights, w: [[-1]] }, { k, l: estimator.L })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
  })

  it('stops as diverged when the state leaves the finite numbers', () => {
    const unstable = { a: [[1e200]], b: [[1]], c: [[1]] }
    const loop = lqgLoopAlgorithm(unstable, weights, { k: [[0]], l: [[0]] }, { x0: [1], steps: 10 })
    expect(runAlgorithm(loop, { maxSteps: 11, seed: 1 }).status).toBe('diverged')
  })
})
