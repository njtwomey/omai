import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { foldIn, key, normal } from '../random/index.ts'
import { add, exp, item, linspace, mul, reshape, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import * as D from './index.ts'

/** The exact denoiser of data N(0, s^2): D(x; sigma) = x s^2 / (s^2 + sigma^2). */
const gaussianDenoiser =
  (s: number): D.LevelDenoiser =>
  (x, sigma) => {
    const levels = typeof sigma === 'number' ? [sigma] : sigma
    return mul(x, reshape(tensor(levels.map((u) => (s * s) / (s * s + u * u))), [-1, 1]))
  }

const flat = (v: Value): number[] => Array.from(toFlat(v))

/** The key the losses draw their noise from: fold index 1 of the given key. */
const foldKey = (k: ReturnType<typeof key>): ReturnType<typeof key> => foldIn(k, 1)

describe('ddimStep', () => {
  it('is D + (to / from)(x - D), and the estimate itself at level 0', () => {
    expect(toArray(D.ddimStep([[4], [8]], [[1], [2]], 2, 1))).toEqual([[2.5], [5]])
    expect(toArray(D.ddimStep([[4]], [[1]], 2, 0))).toEqual([[1]])
  })

  it('keeps the noise of the sample when the denoiser is exact: x_0 + from eps goes to x_0 + to eps', () => {
    const x0 = tensor([
      [1, -2],
      [0.5, 3],
    ])
    const eps = normal(key(1), [2, 2])
    const at = (levels: readonly number[]): Value => add(x0, mul(eps, tensor(levels.map((u) => [u]))))
    const got = D.ddimStep(at([2, 5]), x0, [2, 5], [0.5, 1])
    for (const [i, v] of flat(got).entries()) expect(v).toBeCloseTo(flat(at([0.5, 1]))[i] ?? Number.NaN, 12)
  })

  it('does the same on a schedule, where the signal also scales: alpha_t x_0 + sigma_t eps to alpha_s x_0 + sigma_s eps', () => {
    const schedule = D.linearSchedule()
    const x0 = tensor([[1.5], [-0.5]])
    const eps = normal(key(2), [2, 1])
    const at = (t: number): Value => add(mul(x0, schedule.alpha(t)), mul(eps, schedule.sigma(t)))
    const got = D.ddimStep(at(0.8), x0, 0.8, [0.3, 0.1], { schedule })
    // Row i goes to its own target time.
    expect(flat(got)[0]).toBeCloseTo(flat(at(0.3))[0] ?? Number.NaN, 12)
    expect(flat(got)[1]).toBeCloseTo(flat(at(0.1))[1] ?? Number.NaN, 12)
  })

  it('refuses a list of levels that is not one per sample', () => {
    expect(() => D.ddimStep([[1], [2]], [[0], [0]], [1, 2, 3], 0.5)).toThrow(/one number per sample/)
  })
})

describe('heunStep and ddimSample', () => {
  const s = 1
  const denoise = gaussianDenoiser(s)
  /** The exact solution of the probability-flow ODE for N(0, s^2) data. */
  const exact = (x: number, from: number, to: number): number =>
    (x * Math.sqrt(s * s + to * to)) / Math.sqrt(s * s + from * from)

  it('is exact on dx/dsigma = x / sigma, whose solutions are linear in sigma', () => {
    expect(toArray(D.heunStep((x) => mul(x, 0), [[4]], 2, 1))).toEqual([[2]])
  })

  it('has the orders of its methods: halving the step halves the DDIM error and quarters the Heun error', () => {
    const error = (method: 'ddim' | 'heun', n: number): number => {
      const grid = toArray(linspace(3, 2, n + 1)) as number[]
      return Math.abs((flat(D.ddimSample(denoise, grid, [[1.5]], { method }))[0] ?? Number.NaN) - exact(1.5, 3, 2))
    }
    expect(error('ddim', 4) / error('ddim', 8)).toBeCloseTo(2, 0)
    expect(error('heun', 4) / error('heun', 8)).toBeCloseTo(4, 0)
    expect(error('heun', 4)).toBeLessThan(0.15 * error('ddim', 4))
  })

  it('takes a level per sample, and a plain Euler step for the samples that end at 0', () => {
    const x = tensor([[1.5], [-0.7], [2.1]])
    const together = flat(D.heunStep(denoise, x, [3, 3, 2], [2, 0, 1]))
    const alone = (i: number, from: number, to: number): number =>
      flat(D.heunStep(denoise, tensor([[flat(x)[i] ?? 0]]), from, to))[0] ?? Number.NaN
    expect(together[0]).toBeCloseTo(alone(0, 3, 2), 14)
    expect(together[2]).toBeCloseTo(alone(2, 2, 1), 14)
    // At level 0 the Euler step lands on the denoised estimate.
    expect(together[1]).toBeCloseTo(flat(denoise(tensor([[-0.7]]), 3))[0] ?? Number.NaN, 14)
    expect(flat(D.heunStep(denoise, x, 3, 0))).toEqual(flat(D.heunStep(denoise, x, [3, 3, 3], [0, 0, 0])))
  })

  it('follows the ODE through a grid, Heun closer to the exact flow than DDIM, and ends on the denoiser at 0', () => {
    const grid = [8, 4, 2, 1, 0.5, 0.25, 0]
    const start = tensor([[8.2], [-4]])
    const truth = flat(start).map((v) => exact(v, 8, 0))
    const error = (method: 'ddim' | 'heun'): number =>
      Math.max(...flat(D.ddimSample(denoise, grid, start, { method })).map((v, i) => Math.abs(v - (truth[i] ?? 0))))
    expect(error('heun')).toBeLessThan(error('ddim'))
    expect(error('heun')).toBeLessThan(0.05)
    expect(() => D.ddimSample(denoise, [1], start)).toThrow(/two levels/)
  })
})

describe('consistencyParameterisation and preconditionedDenoiser', () => {
  it('has the boundary condition f(x, epsilon) = x: c_skip 1 and c_out 0 at the smallest level', () => {
    const c = D.consistencyParameterisation({ sigmaMin: 0.01, sigmaData: 0.5 })
    expect(c(0.01).cSkip).toBe(1)
    expect(c(0.01).cOut).toBe(0)
    expect(c(1).cSkip).toBeCloseTo(0.25 / (0.99 ** 2 + 0.25), 15)
    expect(c(1).cOut).toBeCloseTo((0.5 * 0.99) / Math.sqrt(1.25), 15)
    expect(c(80).cSkip).toBeLessThan(c(1).cSkip)
  })

  it('shares its input and noise scalings with EDM', () => {
    const [c, e] = [D.consistencyParameterisation()(2), D.edmPreconditioning(2, 0.5)]
    expect(c.cIn).toBe(e.cIn)
    expect(c.cNoise).toBe(e.cNoise)
  })

  it('makes f(x, epsilon) = x whatever the network says, and equals the formula elsewhere, a level per sample', () => {
    const precondition = D.consistencyParameterisation()
    const raw = (input: Value): Value => add(mul(input, 7), 3)
    const f = D.preconditionedDenoiser(raw, precondition)
    const x = tensor([
      [0.3, -1],
      [2, 0.5],
    ])
    expect(flat(f(x, 0.002))).toEqual(flat(x))
    const together = flat(f(x, [0.5, 3]))
    for (const [row, sigma] of [0.5, 3].entries()) {
      const c = precondition(sigma)
      for (const d of [0, 1]) {
        const v = flat(x)[row * 2 + d] ?? 0
        expect(together[row * 2 + d]).toBeCloseTo(c.cSkip * v + c.cOut * (7 * c.cIn * v + 3), 14)
      }
    }
  })
})

describe('the consistency losses', () => {
  const s = 1
  const levels = [0.002, 0.1, 0.5, 2, 10]
  const teacher = gaussianDenoiser(s)
  /** The exact consistency function of N(0, s^2) data: the end of the ODE trajectory through (x, sigma). */
  const exactF: D.LevelDenoiser = (x, sigma) => {
    const u = typeof sigma === 'number' ? [sigma] : sigma
    return mul(x, reshape(tensor(u.map((v) => s / Math.sqrt(s * s + v * v))), [-1, 1]))
  }
  const x0 = normal(key(5), [32, 1])

  it('vanishes for the exact consistency function and an exact teacher, up to the solver error', () => {
    const fine = toArray(exp(linspace(Math.log(0.01), Math.log(6), 24))) as number[]
    const loss = (options: Partial<D.ConsistencyDistillationOptions>): number =>
      item(D.consistencyDistillationLoss(exactF, exactF, teacher, x0, key(1), { levels: fine, ...options }))
    const heun = loss({})
    expect(heun).toBeLessThan(1e-6)
    expect(loss({ solver: 'euler' })).toBeGreaterThan(10 * heun)
    // A function that is not constant along trajectories is penalised far more.
    const identity = (x: Value): Value => x
    expect(
      item(D.consistencyDistillationLoss(identity, identity, teacher, x0, key(1), { levels: fine })),
    ).toBeGreaterThan(1000 * heun)
  })

  it('is the distance of the two outputs, l2 or pseudo-Huber, on the draws it describes', () => {
    // With the identity as student and target and a zero teacher, the teacher step is x -> (lower / upper) x.
    const levelsOne = [0.5, 2]
    const k = key(9)
    const zero = (x: Value): Value => mul(x, 0)
    const x = mul(normal(key(0), [4, 1]), 0) // x0 = 0, so x = upper z with z from the key below
    const z = normal(foldKey(k), [4, 1])
    const xs = flat(mul(z, 2))
    const stepped = xs.map((v) => v * 0.25)
    const l2 = xs.reduce((a, v, i) => a + (v - (stepped[i] ?? 0)) ** 2, 0) / 4
    expect(
      item(
        D.consistencyDistillationLoss(
          (v) => v,
          (v) => v,
          zero,
          x,
          k,
          { levels: levelsOne, solver: 'euler' },
        ),
      ),
    ).toBeCloseTo(l2, 12)
    const c = 0.00054
    const huber = xs.reduce((a, v, i) => a + Math.sqrt((v - (stepped[i] ?? 0)) ** 2 + c * c) - c, 0) / 4
    expect(
      item(
        D.consistencyDistillationLoss(
          (v) => v,
          (v) => v,
          zero,
          x,
          k,
          { levels: levelsOne, solver: 'euler', distance: 'pseudo-huber' },
        ),
      ),
    ).toBeCloseTo(huber, 12)
  })

  it('holds the target constant: the gradient in a parameter shared by student and target ignores the target', () => {
    const levelsOne = [0.5, 2]
    const k = key(9)
    const x = mul(normal(key(0), [4, 1]), 0)
    const xs = flat(mul(normal(foldKey(k), [4, 1]), 2))
    const loss = (c: Value): Value =>
      D.consistencyDistillationLoss(
        (v) => mul(v, c),
        (v) => mul(v, c),
        (v) => mul(v, 0),
        x,
        k,
        { levels: levelsOne, solver: 'euler' },
      )
    const c = 1.3
    const want = (2 * c * xs.reduce((a, v) => a + (1 - 0.25) * v * v, 0)) / 4
    expect(item(grad(loss)(tensor(c)))).toBeCloseTo(want, 10)
  })

  it('compares neighbouring levels of one noise draw in consistency training, and needs no teacher', () => {
    const levelsOne = [0.5, 2]
    const k = key(4)
    const x = mul(normal(key(0), [4, 1]), 0)
    const z = flat(normal(foldKey(k), [4, 1]))
    const want = z.reduce((a, v) => a + (1.5 * v) ** 2, 0) / 4
    expect(
      item(
        D.consistencyTrainingLoss(
          (v) => v,
          (v) => v,
          x,
          k,
          { levels: levelsOne },
        ),
      ),
    ).toBeCloseTo(want, 12)
    expect(item(D.consistencyTrainingLoss(exactF, exactF, x0, k, { levels }))).toBeGreaterThan(0)
  })

  it('refuses levels that are not increasing and positive', () => {
    for (const bad of [[1], [1, 1], [2, 1], [0, 1]])
      expect(() => D.consistencyTrainingLoss(exactF, exactF, x0, key(0), { levels: bad })).toThrow(/levels must be/)
  })
})

describe('consistencySample', () => {
  const f: D.LevelDenoiser = (x, sigma) => mul(x, 1 / (1 + (sigma as number)))

  it('is the function of one noise draw at the first level, and re-noises before each later level', () => {
    const k = key(7)
    const z0 = normal(foldIn(k, 0), [3, 1])
    expect(flat(D.consistencySample(f, k, { levels: [10], shape: [3, 1] }))).toEqual(flat(f(mul(z0, 10), 10)))
    const first = f(mul(z0, 10), 10)
    const z1 = normal(foldIn(k, 1), [3, 1])
    const second = f(add(first, mul(z1, Math.sqrt(2 * 2 - 0.002 ** 2))), 2)
    for (const [i, v] of flat(D.consistencySample(f, k, { levels: [10, 2], shape: [3, 1] })).entries())
      expect(v).toBeCloseTo(flat(second)[i] ?? Number.NaN, 14)
  })

  it('refuses levels that do not decrease or reach epsilon', () => {
    for (const bad of [[], [1, 2], [1, 0.001]])
      expect(() => D.consistencySample(f, key(0), { levels: bad, shape: [1, 1] })).toThrow(/levels must be decreasing/)
  })
})

describe('progressiveDistillationTarget', () => {
  it('is the estimate whose DDIM step lands on the two-step result, in EDM levels', () => {
    expect(toArray(D.progressiveDistillationTarget([[4]], [[3]], 2, 1))).toEqual([[2]])
    const x = tensor([[1.2], [-0.4]])
    const end = tensor([[0.3], [0.9]])
    const [from, to] = [
      [3, 2],
      [1, 0],
    ] as const
    const target = D.progressiveDistillationTarget(x, end, from, to)
    const back = D.ddimStep(x, target, from, to)
    for (const [i, v] of flat(back).entries()) expect(v).toBeCloseTo(flat(end)[i] ?? Number.NaN, 12)
  })

  it('does the same on a schedule', () => {
    const schedule = D.cosineSchedule()
    const x = tensor([[1.2], [-0.4]])
    const end = tensor([[0.3], [0.9]])
    const target = D.progressiveDistillationTarget(x, end, 0.7, [0.4, 0.2], { schedule })
    const back = D.ddimStep(x, target, 0.7, [0.4, 0.2], { schedule })
    for (const [i, v] of flat(back).entries()) expect(v).toBeCloseTo(flat(end)[i] ?? Number.NaN, 12)
  })

  it('is the denoiser itself when the teacher is exact and its two steps are one: x_end = D + r (x - D)', () => {
    // A teacher whose two DDIM steps equal one DDIM step (a constant denoiser c) has the target c.
    const c = 0.7
    const x = tensor([[1.2], [-0.4]])
    const xMid = D.ddimStep(x, tensor([[c], [c]]), 4, 2)
    const xEnd = D.ddimStep(xMid, tensor([[c], [c]]), 2, 1)
    for (const v of flat(D.progressiveDistillationTarget(x, xEnd, 4, 1))) expect(v).toBeCloseTo(c, 12)
  })
})
