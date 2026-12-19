import { describe, expect, it } from 'vitest'
import {
  burgersProblem,
  convectionProblem,
  dampedOscillation,
  heatProblem,
  layerProblem,
  oscillatorProblem,
  type PdeProblem,
  poissonProblem,
} from '../dynamics/pde/index.ts'
import { key, normal, uniform } from '../random/index.ts'
import {
  add,
  item,
  linspace,
  mean,
  mul,
  reshape,
  sqrt,
  square,
  sub,
  type Tensor,
  type TensorLike,
  toFlat,
} from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import {
  type PhysicsInformedOptions,
  physicsInformedAlgorithm,
  physicsInformedNetwork,
} from './physics-informed-network.ts'

const small = { hidden: [10, 10], points: 64, learningRate: 0.02 }

const train = (
  problem: PdeProblem,
  data: { readonly x: TensorLike; readonly y: TensorLike },
  options: PhysicsInformedOptions,
  maxSteps: number,
) => runAlgorithm(physicsInformedAlgorithm(problem, data, options), { maxSteps })

describe('physics-informed training, forward', () => {
  it('solves the heat equation from its conditions, soft and hard', () => {
    const problem = heatProblem()
    const soft = train(problem, problem.conditions(), { ...small, steps: 400 }, 400)
    const hard = train(problem, problem.conditions(), { ...small, steps: 300, constraint: 'hard' }, 300)
    expect(soft.state.error).toBeLessThan(0.03)
    expect(hard.state.error).toBeLessThan(0.03)
    // The conditions hold exactly when they are built in.
    expect(hard.state.dataLoss).toBeLessThan(1e-20)
    expect(soft.status).toBe('completed')
  }, 30_000)

  it('solves Poisson, a boundary layer and Burgers at a viscosity that trains quickly', () => {
    const poisson = poissonProblem()
    const layer = layerProblem()
    const burgers = burgersProblem({ nu: 0.5 })
    const a = train(poisson, poisson.conditions(), { ...small, steps: 300, constraint: 'hard' }, 300)
    const b = train(layer, layer.conditions(), { ...small, steps: 600, constraint: 'hard' }, 600)
    const c = train(burgers, burgers.conditions(), { ...small, points: 128, steps: 400, constraint: 'hard' }, 400)
    expect(a.state.error).toBeLessThan(0.02)
    expect(b.state.error).toBeLessThan(0.1)
    expect(c.state.error).toBeLessThan(0.1)
  }, 30_000)

  it('keeps the whole domain in view: the grid, the points and the field are recorded', () => {
    const problem = heatProblem()
    const run = train(problem, problem.conditions(), { ...small, steps: 3 }, 3)
    expect(run.state.field.shape).toEqual([1681])
    expect(run.state.points.shape).toEqual([64, 2])
    const steps = 3
    expect(run.state.iteration).toBe(steps)
  })
})

describe('physics-informed training, the remedies', () => {
  const problem = heatProblem()
  const base = { ...small, steps: 30 }

  it('Fourier features widen the first layer to a sine and a cosine of each frequency', () => {
    const run = train(problem, problem.conditions(), { ...base, fourier: { features: 6, scale: 1 } }, 30)
    expect(run.state.frequencies.shape).toEqual([2, 6])
    expect(run.state.net.layers[0]?.w.shape).toEqual([12, 10])
  })

  it('weights the data loss by tangent-kernel traces or by gradient norms, and records what it chose', () => {
    const ntk = train(problem, problem.conditions(), { ...base, balance: 'ntk', balanceEvery: 10 }, 30)
    const gradient = train(problem, problem.conditions(), { ...base, balance: 'gradient', balanceEvery: 10 }, 30)
    expect(ntk.state.weights[1]).not.toBe(1)
    expect(gradient.state.weights[1]).not.toBe(1)
    expect(Number.isFinite(ntk.state.weights[0] as number)).toBe(true)
  })

  it('redraws the collocation points where the residual is large', () => {
    const fixed = train(problem, problem.conditions(), { ...base, sampling: 'sobol' }, 30)
    const adaptive = train(problem, problem.conditions(), { ...base, sampling: 'adaptive', resampleEvery: 10 }, 30)
    const start = train(problem, problem.conditions(), { ...base, sampling: 'adaptive', resampleEvery: 10 }, 5)
    expect(toFlat(adaptive.state.points)).not.toEqual(toFlat(start.state.points))
    expect(toFlat(fixed.state.points)).toEqual(
      toFlat(train(problem, problem.conditions(), { ...base, sampling: 'sobol' }, 5).state.points),
    )
  })

  it('weights bins of time causally: the first counts fully and later ones less while earlier ones are unsolved', () => {
    const run = train(problem, problem.conditions(), { ...base, causal: 5 }, 30)
    const weights = toFlat(run.state.causalWeights)
    expect(weights).toHaveLength(16)
    expect(weights[0]).toBe(1)
    expect(weights.every((w, i) => i === 0 || w <= (weights[i - 1] as number))).toBe(true)
    expect(weights[15]).toBeLessThan(1)
  })

  it('finishes with L-BFGS on the points and weights as they are, and lowers the loss', () => {
    const adam = train(problem, problem.conditions(), { ...small, steps: 150 }, 150)
    const finished = train(problem, problem.conditions(), { ...small, steps: 150, polish: 100 }, 250)
    const total = (s: typeof adam.state): number => s.residualLoss + s.dataLoss
    expect(finished.state.lbfgs).not.toBeNull()
    expect(total(finished.state)).toBeLessThan(total(adam.state))
  }, 30_000)

  it('reports the residual and data losses on the tape as it goes', () => {
    const run = train(problem, problem.conditions(), { ...base, steps: 5 }, 5)
    expect(run.state.gradNorm).toBeGreaterThan(0)
    expect(Number.isFinite(run.state.residualLoss)).toBe(true)
  })
})

describe('physics-informed training, inverse', () => {
  it('finds the diffusivity from measurements, with the equation as the only model', () => {
    const problem = heatProblem({ nu: 0.3 })
    const x = uniform(key(5), [100, 2])
    const run = train(problem, { x, y: problem.solution(x) }, { ...small, steps: 500, polish: 300, learn: ['nu'] }, 800)
    expect(run.state.net.coefficients).toHaveLength(1)
    const found = toFlat(run.state.net.coefficients[0] as Tensor)[0] as number
    expect(Math.abs(found - 0.3)).toBeLessThan(0.03)
  }, 30_000)
})

describe('the physicsInformedNetwork estimator', () => {
  const problem = poissonProblem()
  const model = physicsInformedNetwork({ problem, ...small, steps: 200, constraint: 'hard' })

  it('predicts the solution anywhere, reports the residual, and revives from its parameters', () => {
    const fitted = model.fit(problem.conditions())
    const at = [[0.25], [0.5], [0.8]]
    expect(Math.abs((toFlat(fitted.predict(at))[1] ?? 0) - 1)).toBeLessThan(0.05)
    expect(toFlat(fitted.residual(at))).toHaveLength(3)
    const revived = model.revive(fitted.params)
    expect(toFlat(revived.predict(at))).toEqual(toFlat(fitted.predict(at)))
    expect(fitted.score({ x: at, y: toFlat(problem.solution(at)) })).toBeGreaterThan(0.95)
  }, 30_000)

  it('gives back the coefficients of the equation, the learned ones at their fitted values', () => {
    const heat = heatProblem({ nu: 0.2 })
    const x = uniform(key(1), [60, 2])
    const fitted = physicsInformedNetwork({ problem: heat, ...small, steps: 100, learn: ['nu'] }).fit({
      x,
      y: heat.solution(x),
    })
    expect(Object.keys(fitted.coefficients)).toEqual(['nu'])
    expect(fitted.coefficients['nu']).not.toBe(0.2)
  })
})

describe('refusals', () => {
  it('names a coefficient the equation does not have', () => {
    const problem = heatProblem()
    expect(() => physicsInformedAlgorithm(problem, problem.conditions(), { learn: ['beta'] })).toThrow(
      /no coefficient beta/,
    )
  })

  it('refuses causal weighting where nothing marches in time, and data of the wrong width', () => {
    const problem = poissonProblem()
    expect(() => physicsInformedAlgorithm(problem, problem.conditions(), { causal: 1 })).toThrow(/marches in time/)
    expect(() => physicsInformedAlgorithm(problem, { x: [[0, 1]], y: [0] }, {})).toThrow()
  })

  it('ends diverged when the steps are too large for the network', () => {
    const problem = convectionProblem()
    const run = train(problem, problem.conditions(), { ...small, steps: 5, learningRate: 1e300 }, 5)
    expect(run.status).toBe('diverged')
  })
})

describe('physics-informed training of an ordinary equation: the damped oscillator', () => {
  const problem = oscillatorProblem()
  const grid = reshape(linspace(0, 5, 101), [101, 1]) as Tensor
  const truth = problem.solution(grid)
  const apart = (a: TensorLike, b: TensorLike): number => item(sqrt(mean(square(sub(a, b))))) as number
  const start = problem.conditions()
  const settings = { hidden: [20, 20], points: 64, steps: 1500, polish: 1000, learningRate: 0.01, dataWeight: 0.1 }
  const fit = (data: { readonly x: TensorLike; readonly y: TensorLike }, options: PhysicsInformedOptions = {}) =>
    physicsInformedNetwork({ problem, ...settings, ...options }).fit(data, { key: key(0) })

  it('finds the whole motion from the start and the equation alone, the velocity soft or built in', () => {
    const soft = fit(start)
    expect(apart(soft.predict(grid), truth)).toBeLessThan(0.02)
    // Built in, the network is scaled by an envelope t^2 that reaches 25 at the end, which trains less evenly.
    const hard = fit(start, { constraint: 'hard' })
    expect(apart(hard.predict(grid), truth)).toBeLessThan(0.05)
    // The residual is the equation's over frequency^2, checked here by differences of what the network predicts.
    const h = 1e-4
    const at = [0.7, 2.1, 4]
    const u = (shift: number): number[] => toFlat(soft.predict(at.map((t) => [t + shift])))
    const [before, now, after] = [u(-h), u(0), u(h)]
    const reported = toFlat(soft.residual(at.map((t) => [t])))
    for (const [i, r] of reported.entries()) {
      const velocity = ((after[i] as number) - (before[i] as number)) / (2 * h)
      const acceleration = ((after[i] as number) - 2 * (now[i] as number) + (before[i] as number)) / (h * h)
      expect((acceleration + velocity + 16 * (now[i] as number)) / 16).toBeCloseTo(r, 5)
    }
  }, 60_000)

  it('drifts from the solution when the equation weighs too little against the conditions, or too much', () => {
    expect(apart(fit(start, { dataWeight: 1000 }).predict(grid), truth)).toBeGreaterThan(0.1)
    expect(apart(fit(start, { dataWeight: 1e-6 }).predict(grid), truth)).toBeGreaterThan(0.1)
  }, 60_000)

  it('carries measurements of the early part to the rest, and holds noisy ones to the equation', () => {
    const early = reshape(linspace(0, 1.4, 8), [8, 1]) as Tensor
    const measured = dampedOscillation(reshape(early, [-1]), {
      frequency: 4,
      damping: 0.5,
      initialValue: 1,
      initialVelocity: 0,
    })
    expect(apart(fit({ x: early, y: measured }).predict(grid), truth)).toBeLessThan(0.05)
    const noisy = { x: early, y: add(measured, mul(0.1, normal(key(3), [8]))) }
    const held = apart(fit(noisy, { dataWeight: 0.1 }).predict(grid), truth)
    const loose = apart(fit(noisy, { dataWeight: 100 }).predict(grid), truth)
    expect(held).toBeLessThan(0.5 * loose)
  }, 60_000)

  it('takes the optimiser as a slot', () => {
    const run = train(problem, start, { hidden: [6], points: 16, steps: 5, optimiser: { kind: 'sgd' } }, 5)
    expect(run.status).toBe('completed')
    expect(() => physicsInformedNetwork({ problem, optimiser: { kind: 'adam' }, steps: 2 }).fit(start)).not.toThrow()
  })
})
