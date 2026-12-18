import { describe, expect, it } from 'vitest'
import {
  burgersProblem,
  convectionProblem,
  heatProblem,
  layerProblem,
  type PdeProblem,
  poissonProblem,
} from '../dynamics/pde/index.ts'
import { key, uniform } from '../random/index.ts'
import { type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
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
  const model = physicsInformedNetwork.with({ problem, ...small, steps: 200, constraint: 'hard' })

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
    const fitted = physicsInformedNetwork
      .with({ problem: heat, ...small, steps: 100, learn: ['nu'] })
      .fit({ x, y: heat.solution(x) })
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
