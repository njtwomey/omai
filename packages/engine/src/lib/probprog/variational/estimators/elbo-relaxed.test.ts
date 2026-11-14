// The relaxed estimators against references that do not use them. The Concrete ELBO of one binary site is a one-dimensional
// integral over the logistic noise, evaluated here by quadrature from the closed-form densities; its optimum is found by a search,
// and the fit of the estimator must reach it. As the temperature falls the optimum approaches the exact posterior (a ladder of
// temperatures, on a single site by quadrature and on the reference mixture by fits). The reparameterised gradient is checked
// against finite differences of the same objective at a fixed key; the straight-through draws are exactly hard and its value is
// the exact ELBO in expectation. The estimator that chooses between summing over the cells and the score function is compared
// with the exact ELBO on both of its paths.
import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../../../autodiff/index.ts'
import { bernoulli, categorical, normal, oneHotCategorical } from '../../../dists/index.ts'
import { adam } from '../../../optim/index.ts'
import { foldIn, key } from '../../../random/index.ts'
import { mul, primalOf, softmax, tensor, toFlat, type Value } from '../../../tensor/index.ts'
import { type SampleSite, seed, traceOf } from '../../handlers.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { svi } from '../engines/svi.ts'
import { autoDiscrete } from '../guides/guides-discrete.ts'
import { exactElbo, exactMarginals, mixtureProgram, REFERENCE, REFERENCE_LOGITS } from './_discrete-reference.ts'
import { annealedTemperature, discreteElbo, relaxedElbo, straightThroughElbo } from './elbo-relaxed.ts'
import { relaxedDistribution, relaxSites } from './relaxation.ts'

const flat = (v: Value): number[] => Array.from(toFlat(primalOf(v)))
const max = (xs: readonly number[]): number => xs.reduce((a, b) => Math.max(a, b), Number.NEGATIVE_INFINITY)
const mean = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length
const sd = (xs: readonly number[]): number =>
  Math.sqrt(xs.reduce((a, b) => a + (b - mean(xs)) ** 2, 0) / (xs.length - 1))

describe('the temperature schedule', () => {
  it('stays at its start without an end, and moves to the end over its steps', () => {
    expect(annealedTemperature({ temperature: 0.7 }, 500)).toBe(0.7)
    const schedule = { temperature: 1, temperatureEnd: 0.1, annealSteps: 10 }
    expect(annealedTemperature(schedule, 0)).toBe(1)
    expect(annealedTemperature(schedule, 5)).toBeCloseTo(Math.sqrt(0.1), 14)
    expect(annealedTemperature(schedule, 10)).toBeCloseTo(0.1, 14)
    expect(annealedTemperature(schedule, 1000)).toBeCloseTo(0.1, 14)
    expect(annealedTemperature({ ...schedule, anneal: 'linear' }, 5)).toBeCloseTo(0.55, 14)
  })

  it('refuses a temperature that is not positive', () => {
    expect(() => relaxedElbo({ temperature: 0 })).toThrow(/positive/)
    expect(() => straightThroughElbo({ temperature: 1, temperatureEnd: -1 })).toThrow(/positive/)
  })

  it('rides the estimator state, so a run resumes at its temperature', () => {
    const model: Model = () => {
      const c = sample('c', bernoulli({ probs: 0.4 }))
      observe('y', normal(mul(c, 2), 1), 1.3)
    }
    const est = relaxedElbo({ temperature: 1, temperatureEnd: 0.1, annealSteps: 4, numParticles: 1 })
    const guide = autoDiscrete(model)
    const params = { c_auto_logits: tensor(0.2) }
    let state = est.init()
    const temperatures: number[] = []
    for (let i = 0; i < 3; i++) {
      const r = est.estimate(key(i), model, guide, undefined, params, state)
      temperatures.push(r.diagnostics?.['temperature'] as number)
      state = r.state
    }
    expect(state.step).toBe(3)
    expect(temperatures[0]).toBe(1)
    expect(temperatures[2]).toBeCloseTo(0.1 ** 0.5, 12)
  })
})

describe('the Concrete relaxation of one binary site, against quadrature', () => {
  // c ~ Bernoulli(0.4), y = 1.3 ~ N(2c, 1). The relaxed ELBO is the integral over u in (0, 1) of
  // log p(z) + log N(y; 2z, 1) - log q(z) at z = sigmoid((logit + logit(u)) / temperature), with the Concrete density
  // lambda alpha (z (1 - z))^(-lambda - 1) / (alpha z^(-lambda) + (1 - z)^(-lambda))^2 of odds alpha, written here from the formula.
  const logN = (x: number, m: number): number => -0.5 * Math.log(2 * Math.PI) - 0.5 * (x - m) ** 2
  const concrete = (x: number, a: number, tau: number): number =>
    Math.log(tau) +
    a -
    (tau + 1) * (Math.log(x) + Math.log(1 - x)) -
    2 * Math.log(Math.exp(a) * x ** -tau + (1 - x) ** -tau)
  const prior = Math.log(0.4 / 0.6)
  const quadrature = (logit: number, tau: number): number => {
    const m = 4000
    let s = 0
    for (let j = 0; j < m; j++) {
      const u = (j + 0.5) / m
      const z = 1 / (1 + Math.exp(-(logit + Math.log(u) - Math.log(1 - u)) / tau))
      s += concrete(z, prior, tau) + logN(1.3, 2 * z) - concrete(z, logit, tau)
    }
    return s / m
  }
  const argmax = (tau: number): number => {
    let best = -4
    for (let l = -4; l <= 4; l += 0.02) if (quadrature(l, tau) > quadrature(best, tau)) best = l
    return best
  }
  const exactLogit = prior + logN(1.3, 2) - logN(1.3, 0)
  const model: Model = () => {
    const c = sample('c', bernoulli({ probs: 0.4 }))
    observe('y', normal(mul(c, 2), 1), 1.3)
  }
  const guide = autoDiscrete(model)

  it('estimates the relaxed ELBO: the mean of its estimates is the integral', () => {
    const est = relaxedElbo({ temperature: 0.5 })
    const draws = Array.from(
      { length: 3000 },
      (_, i) =>
        est.estimate(foldIn(key(0), i), model, guide, undefined, { c_auto_logits: tensor(0.7) }, est.init()).elbo,
    )
    expect(Math.abs(mean(draws) - quadrature(0.7, 0.5))).toBeLessThan((4.5 * sd(draws)) / Math.sqrt(draws.length))
  })

  it('is fitted to the optimum of that integral', () => {
    const r = svi(model, undefined, {
      key: key(1),
      guide,
      elbo: relaxedElbo({ temperature: 0.5, numParticles: 16 }),
      numSteps: 1200,
      optimiser: adam({ learningRate: 0.05 }),
      average: 300,
    })
    expect(Math.abs((flat(r.params['c_auto_logits'] as Value)[0] as number) - argmax(0.5))).toBeLessThan(0.1)
  })

  it('has an optimum that approaches the exact posterior as the temperature goes down', () => {
    const ladder = [2, 1, 0.5, 0.25]
    const errors = ladder.map((tau) => Math.abs(argmax(tau) - exactLogit))
    for (let i = 1; i < errors.length; i++) expect(errors[i] as number).toBeLessThan(errors[i - 1] as number)
    expect(errors[3] as number).toBeLessThan(0.5 * (errors[0] as number))
  })
})

describe('the Concrete relaxation of the reference mixture (one-hot sites, a smooth use)', () => {
  const model = mixtureProgram(REFERENCE, 'oneHot')
  const guide = autoDiscrete(model)

  it('has a reparameterised gradient equal to finite differences of its own objective at a fixed key', () => {
    const est = relaxedElbo({ temperature: 0.7, numParticles: 2 })
    const loss = (logits: Value): Value =>
      est.estimate(key(5), model, guide, undefined, { z_auto_logits: logits }, est.init()).loss
    const { grad } = valueAndGrad((p: { L: Value }) => loss(p.L))({ L: REFERENCE_LOGITS } as { L: Value })
    const g = flat((grad as { L: Value }).L)
    const base = flat(REFERENCE_LOGITS)
    const at = (flatValues: number[]): number =>
      flat(loss(tensor([flatValues.slice(0, 3), flatValues.slice(3, 6), flatValues.slice(6, 9)])))[0] as number
    const h = 1e-6
    const errors = base.map((_, i) => {
      const plus = base.map((x, j) => (j === i ? x + h : x))
      const minus = base.map((x, j) => (j === i ? x - h : x))
      return Math.abs((at(plus) - at(minus)) / (2 * h) - (g[i] as number))
    })
    expect(max(errors)).toBeLessThan(1e-6)
  })

  it('has fits that approach the exact posterior marginals as the temperature goes down, the enumerated fit being the limit', () => {
    const exact = flat(exactMarginals(REFERENCE))
    const error = (tau: number): number => {
      const r = svi(model, undefined, {
        key: key(1),
        guide,
        elbo: relaxedElbo({ temperature: tau, numParticles: 8 }),
        // 400 steps, averaged over the last 100: the errors of the ladder are the same to 0.005 as with 800 and 200 (0.535, 0.473, 0.360
        // against 0.531, 0.470, 0.361), at half the time (3.2 s to 1.5 s).
        numSteps: 400,
        optimiser: adam({ learningRate: 0.05 }),
        average: 100,
      })
      const p = flat(softmax(r.params['z_auto_logits'] as Value, -1))
      return max(p.map((x, i) => Math.abs(x - (exact[i] as number))))
    }
    const ladder = [2, 1, 0.5]
    const errors = ladder.map(error)
    for (let i = 1; i < errors.length; i++) expect(errors[i] as number).toBeLessThan(errors[i - 1] as number)
    // At no finite temperature is it the posterior: the relaxed model is another model.
    expect(errors[2] as number).toBeGreaterThan(0.1)
  })
})

describe('the relaxation of a distribution', () => {
  it('is the Concrete distribution of the same logits at the temperature', () => {
    const fn = bernoulli({ probs: 0.3 })
    const d = relaxedDistribution(fn, 0.5, 'concrete')
    expect(d.name).toBe('relaxedBernoulli')
    expect(d.hasRsample).toBe(true)
    const o = relaxedDistribution(oneHotCategorical({ probs: [0.2, 0.8] }), 0.5, 'concrete')
    expect(o.name).toBe('relaxedOneHotCategorical')
    expect(o.eventShape).toEqual([2])
  })

  it('refuses a family that has none', () => {
    expect(() => relaxedDistribution(categorical({ probs: [0.5, 0.5] }), 1, 'concrete')).toThrow(
      /no relaxed form of a categorical/,
    )
  })

  it('replaces the named sites of a program in the guide and the model alike, and no others', () => {
    const program: Model = () => {
      sample('a', bernoulli({ probs: 0.3 }))
      sample('b', bernoulli({ probs: 0.3 }))
    }
    const t = relaxSites(program, { sites: new Set(['a']), temperature: 0.5, mode: 'concrete' })
    const sites = sampleSites(t).map((s) => s.fn.name)
    expect(sites).toEqual(['relaxedBernoulli', 'bernoulli'])
  })
})

/** The sample sites of a run of a program with a fixed key. */
function sampleSites(program: Model): SampleSite[] {
  return [...traceOf(seed(program, key(0)), undefined).sites.values()].filter(
    (s): s is SampleSite => s.type === 'sample',
  )
}

describe('the straight-through estimator', () => {
  const model = mixtureProgram(REFERENCE, 'oneHot')
  const guide = autoDiscrete(model)

  it('draws values that are exactly hard', () => {
    const bern = relaxedDistribution(bernoulli({ probs: 0.3 }), 0.5, 'straightThrough')
    expect(flat(bern.rsample(key(0), [200])).every((x) => x === 0 || x === 1)).toBe(true)
    const hot = relaxedDistribution(oneHotCategorical({ probs: [0.2, 0.3, 0.5] }), 0.5, 'straightThrough')
    const draws = flat(hot.rsample(key(1), [100]))
    expect(draws.every((x) => x === 0 || x === 1)).toBe(true)
    for (let i = 0; i < 100; i++)
      expect((draws[3 * i] as number) + (draws[3 * i + 1] as number) + (draws[3 * i + 2] as number)).toBe(1)
    // Their frequencies are the probabilities.
    const many = flat(hot.rsample(key(2), [4000]))
    expect(mean(many.filter((_, i) => i % 3 === 2))).toBeCloseTo(0.5, 1)
  })

  it('has a value that is the exact ELBO of the discrete guide in expectation: a lower bound on the evidence', () => {
    const est = straightThroughElbo({ temperature: 0.5 })
    const draws = Array.from(
      { length: 3000 },
      (_, i) =>
        est.estimate(foldIn(key(0), i), model, guide, undefined, { z_auto_logits: REFERENCE_LOGITS }, est.init()).elbo,
    )
    const exact = flat(exactElbo(REFERENCE, REFERENCE_LOGITS))[0] as number
    expect(Math.abs(mean(draws) - exact)).toBeLessThan((4.5 * sd(draws)) / Math.sqrt(draws.length))
  })

  it('points the same way as the exact gradient (a biased estimate, not an unbiased one)', () => {
    const est = straightThroughElbo({ temperature: 0.5, numParticles: 4 })
    let total = new Float64Array(9)
    const n = 400
    for (let i = 0; i < n; i++) {
      const { grad } = valueAndGrad(
        (p: { L: Value }) =>
          est.estimate(foldIn(key(3), i), model, guide, undefined, { z_auto_logits: p.L }, est.init()).loss,
      )({ L: REFERENCE_LOGITS } as { L: Value })
      total = total.map((x, j) => x + (flat((grad as { L: Value }).L)[j] as number) / n)
    }
    const exact = valueAndGrad((p: { L: Value }) => exactElbo(REFERENCE, p.L))({ L: REFERENCE_LOGITS } as { L: Value })
    const target = flat((exact.grad as { L: Value }).L).map((x) => -x)
    const dot = Array.from(total).reduce((a, x, j) => a + x * (target[j] as number), 0)
    const norm = (v: ArrayLike<number>): number => Math.sqrt(Array.from(v).reduce((a, x) => a + x * x, 0))
    expect(dot / (norm(total) * norm(target))).toBeGreaterThan(0.7)
  })

  it('is fitted to marginals near the exact ones, closer than the relaxation at the same temperature', () => {
    const exact = flat(exactMarginals(REFERENCE))
    const error = (elbo: ReturnType<typeof straightThroughElbo>): number => {
      const r = svi(model, undefined, {
        key: key(1),
        guide,
        elbo,
        numSteps: 800,
        optimiser: adam({ learningRate: 0.05 }),
        average: 200,
      })
      const p = flat(softmax(r.params['z_auto_logits'] as Value, -1))
      return max(p.map((x, i) => Math.abs(x - (exact[i] as number))))
    }
    const st = error(straightThroughElbo({ temperature: 0.5, numParticles: 8 }))
    const concrete = error(relaxedElbo({ temperature: 0.5, numParticles: 8 }))
    expect(st).toBeLessThan(0.3)
    expect(st).toBeLessThan(concrete)
  })
})

describe('the refusal of a site with no relaxation', () => {
  it('names the site and what to use instead', () => {
    const program = mixtureProgram(REFERENCE, 'categorical')
    const est = relaxedElbo()
    expect(() =>
      est.estimate(key(0), program, autoDiscrete(program), undefined, { z_auto_logits: REFERENCE_LOGITS }, est.init()),
    ).toThrow(/guide site z is a categorical.*score function, VIMCO or enumeration/)
  })
})

describe('the estimator that chooses between summing over the cells and the score function', () => {
  const model = mixtureProgram(REFERENCE, 'categorical')
  const guide = autoDiscrete(model)
  const params = { z_auto_logits: REFERENCE_LOGITS }
  const exact = flat(exactElbo(REFERENCE, REFERENCE_LOGITS))[0] as number

  it('sums over the 27 joint states when they fit, so the estimate is exact and the same at every key', () => {
    const est = discreteElbo({ maxCells: 256 })
    const a = est.estimate(key(0), model, guide, undefined, params, est.init())
    const b = est.estimate(key(9), model, guide, undefined, params, a.state)
    expect(a.state.mode).toBe('enumerate')
    expect(a.diagnostics?.['enumerated']).toBe(1)
    expect(Math.abs(a.elbo - exact)).toBeLessThan(1e-12)
    expect(b.elbo).toBe(a.elbo)
  })

  it('scores them when they do not, with an estimate whose mean is the same exact ELBO', () => {
    const est = discreteElbo({ maxCells: 5, numParticles: 1 })
    let state = est.init()
    const draws: number[] = []
    for (let i = 0; i < 1500; i++) {
      const r = est.estimate(foldIn(key(0), i), model, guide, undefined, params, state)
      state = r.state
      draws.push(r.elbo)
    }
    expect(state.mode).toBe('score')
    expect(Math.abs(mean(draws) - exact)).toBeLessThan((4.5 * sd(draws)) / Math.sqrt(draws.length))
  })

  it('scores a guide that has only one-hot sites, which are not enumerated', () => {
    const hot = mixtureProgram(REFERENCE, 'oneHot')
    const est = discreteElbo()
    const r = est.estimate(key(0), hot, autoDiscrete(hot), undefined, params, est.init())
    expect(r.state.mode).toBe('score')
  })
})
