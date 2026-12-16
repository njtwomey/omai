// The automatic discrete guide against exact enumeration. Its sites and parameters are checked on small programs; its fit is
// compared with the exact posterior marginals (a mixture whose rows are independent, so the mean-field optimum is the posterior),
// with the fixed point of coordinate ascent on a coupled model (where the optimum is strictly below the evidence) and with the
// exact best Poisson on a site over the unbounded integers. The gradient of the enumerating estimator is exact, the score
// function's is noisy, and both reach the same fit.
import { describe, expect, it } from 'vitest'
import { bernoulli, categorical, discreteUniform, normal, oneHotCategorical, poisson } from '../../../dists/index.ts'
import { adam } from '../../../optim/index.ts'
import { key } from '../../../random/index.ts'
import { add, mul, primalOf, softmax, tensor, toFlat, type Value } from '../../../tensor/index.ts'
import { type ProgramTrace, seed, traceOf } from '../../handlers.ts'
import { factor, type Model, observe, plate, sample } from '../../primitives.ts'
import { svi } from '../engines/svi.ts'
import {
  exactLogEvidence,
  exactMarginals,
  mixtureProgram,
  REFERENCE,
  REFERENCE_LOGITS,
} from '../estimators/_discrete-reference.ts'
import { gradientMoments } from '../estimators/elbo-diagnostics.ts'
import { traceEnumElbo } from '../estimators/elbo-enum.ts'
import { traceGraphElbo } from '../estimators/elbo-graph.ts'
import { autoDiscrete, discreteGuideSites, discreteMarginal, guideFamilyOf } from './guides-discrete.ts'

/** The value a site of a trace took. */
const siteValue = (t: ProgramTrace, name: string): Value => {
  const site = t.sites.get(name)
  return site === undefined || site.type === 'markov' ? tensor(0) : site.value
}
const flat = (v: Value): number[] => Array.from(toFlat(primalOf(v)))
const max = (xs: readonly number[]): number => xs.reduce((a, b) => Math.max(a, b), Number.NEGATIVE_INFINITY)

describe('the discrete sites of a model', () => {
  it('are found with their family, shape, lowest value and number of states, plates at full size', () => {
    const model: Model = () => {
      plate('n', 4, () => {
        sample('a', bernoulli({ probs: 0.3 }))
        sample('b', categorical({ probs: [0.2, 0.3, 0.5] }))
        sample('c', oneHotCategorical({ probs: [0.5, 0.5] }))
      })
      sample('k', poisson(3))
    }
    const sites = discreteGuideSites(model, undefined)
    expect(sites.map((s) => [s.name, s.family, s.shape, s.states])).toEqual([
      ['a', 'bernoulli', [4], 2],
      ['b', 'categorical', [4], 3],
      ['c', 'oneHot', [4, 2], 2],
      ['k', 'counts', [], Number.POSITIVE_INFINITY],
    ])
    expect(sites[2]?.batchShape).toEqual([4])
  })

  it('give the families of their supports, and a reason where there is none', () => {
    expect(guideFamilyOf({ kind: 'integerInterval', low: 2, high: 5 })).toEqual({
      family: 'categorical',
      low: 2,
      states: 4,
    })
    expect(guideFamilyOf({ kind: 'integerInterval', low: 1, high: Number.POSITIVE_INFINITY })).toMatchObject({
      family: 'counts',
      low: 1,
    })
    expect(guideFamilyOf({ kind: 'counts', total: 5 })).toMatch(/multinomial/)
    expect(guideFamilyOf({ kind: 'integerInterval', low: Number.NEGATIVE_INFINITY, high: 3 })).toMatch(
      /unbounded below/,
    )
    expect(guideFamilyOf({ kind: 'real' })).toMatch(/not discrete/)
  })
})

describe('the guide program', () => {
  it('has a parameter per discrete site and a normal per continuous one, in the plates of the model', () => {
    const model: Model = () => {
      sample('m', normal(0, 1))
      plate('n', 4, () => {
        sample('z', categorical({ probs: [0.2, 0.3, 0.5] }))
        sample('b', bernoulli({ probs: 0.3 }))
      })
      sample('k', poisson(3))
    }
    const t = traceOf(seed(autoDiscrete(model), key(0)), undefined)
    const shapes = Object.fromEntries([...t.sites.values()].map((s) => [s.name, siteValue(t, s.name).shape]))
    expect(shapes).toMatchObject({
      m_auto_loc: [],
      m_auto_scale: [],
      m: [],
      z_auto_logits: [4, 3],
      z: [4],
      b_auto_logits: [4],
      b: [4],
      k_auto_rate: [],
      k: [],
    })
    // Every draw is a value of its site's support.
    expect(flat(siteValue(t, 'z')).every((x) => [0, 1, 2].includes(x))).toBe(true)
  })

  it('gives a site on the integers 2 to 5 four states and values that start at two', () => {
    const model: Model = () => {
      sample('v', discreteUniform(2, 5))
    }
    const [site] = discreteGuideSites(model, undefined)
    expect([site?.family, site?.low, site?.states]).toEqual(['categorical', 2, 4])
    const t = traceOf(seed(autoDiscrete(model), key(1)), undefined)
    const v = t.sites.get('v')
    expect(siteValue(t, 'v_auto_logits').shape).toEqual([4])
    expect(v?.type === 'sample' ? [2, 3, 4, 5].includes(flat(v.value)[0] as number) : false).toBe(true)
    // With the logits all at zero the probability of each of the four values is a quarter.
    expect(v?.type === 'sample' ? flat(v.fn.logProb(3))[0] : 0).toBeCloseTo(Math.log(0.25), 12)
  })

  it('subsamples the logits of a subsampled plate with the plate', () => {
    const model: Model = () => {
      plate('n', 6, () => sample('z', categorical({ probs: [0.5, 0.5] })), { subsampleSize: 2 })
    }
    const t = traceOf(seed(autoDiscrete(model), key(2)), undefined)
    const logits = t.sites.get('z_auto_logits')
    expect(logits?.type === 'param' ? logits.value.shape : []).toEqual([2, 2])
    expect(siteValue(t, 'z').shape).toEqual([2])
  })

  it('covers a site on the unbounded integers, which the guides of continuous sites refuse', () => {
    const model: Model = () => {
      const k = sample('k', poisson(4))
      observe('y', poisson(add(mul(k, 2), 0.5)), 9)
    }
    expect(traceOf(seed(autoDiscrete(model), key(0)), undefined).sites.has('k_auto_rate')).toBe(true)
  })

  it('reads its posterior: the categorical marginals of the logits, the mode as the median', () => {
    const model = mixtureProgram(REFERENCE, 'categorical')
    const guide = autoDiscrete(model)
    const params = { z_auto_logits: REFERENCE_LOGITS }
    const post = guide.posterior(params, undefined)
    expect(post.sites).toEqual(['z'])
    const marginal = post.marginal('z')
    expect(marginal.name).toBe('categorical')
    // The mean of the categorical of the logits is sum_k k softmax(l)_k, row by row.
    const p = flat(softmax(REFERENCE_LOGITS, -1))
    expect(flat(post.mean('z'))[1]).toBeCloseTo((p[3 + 1] as number) + 2 * (p[3 + 2] as number), 12)
    expect(flat(guide.median(params, undefined)['z'] as Value)).toEqual([0, 1, 2])
    expect(Object.keys(post.sample(key(0), 5))).toEqual(['z'])
    expect(post.logProb?.({ z: tensor([0, 1, 2]) })).toBeCloseTo(
      Math.log(p[0] as number) + Math.log(p[4] as number) + Math.log(p[8] as number),
      12,
    )
  })

  it('builds the marginal of a Bernoulli, a one-hot and a count site', () => {
    const [a, c, k] = discreteGuideSites(() => {
      sample('a', bernoulli({ probs: 0.3 }))
      sample('c', oneHotCategorical({ probs: [0.5, 0.5] }))
      sample('k', poisson(3))
    }, undefined)
    expect(a === undefined ? '' : discreteMarginal(a, 0).name).toBe('bernoulli')
    expect(c === undefined ? '' : discreteMarginal(c, tensor([0, 0])).name).toBe('oneHotCategorical')
    expect(k === undefined ? 0 : flat(discreteMarginal(k, 2.5).mean())[0]).toBe(2.5)
  })
})

/** Fit the reference mixture with an estimator from the uniform start and read the guide's probabilities. */
function fitReference(
  estimator: ReturnType<typeof traceEnumElbo> | ReturnType<typeof traceGraphElbo>,
  steps: number,
  lr: number,
  average = 200,
) {
  const model = mixtureProgram(REFERENCE, 'categorical')
  const guide = autoDiscrete(model)
  const r = svi(model, undefined, {
    key: key(1),
    guide,
    elbo: estimator,
    numSteps: steps,
    optimiser: adam({ learningRate: lr }),
    average,
  })
  const probabilities = flat(softmax(r.params['z_auto_logits'] as Value, -1))
  return { probabilities, elbo: r.elbos.slice(-50).reduce((a, b) => a + b, 0) / 50, guide, model, params: r.params }
}

describe('the fit of the automatic guide, against the exact posterior', () => {
  const exact = flat(exactMarginals(REFERENCE))
  const logZ = flat(exactLogEvidence(REFERENCE))[0] as number

  it('recovers the exact posterior marginals when the posterior factorises, with a lower bound that reaches the evidence', () => {
    // The gradient is exact, so there is no noise to average away: 300 steps leave the error at a seventh of the bound and
    // the gap at a third of its bound (200 steps: two thirds; 100 steps fail).
    const fit = fitReference(traceEnumElbo(), 300, 0.15, 100)
    expect(max(fit.probabilities.map((p, i) => Math.abs(p - (exact[i] as number))))).toBeLessThan(0.02)
    expect(fit.elbo).toBeLessThanOrEqual(logZ + 1e-9)
    expect(logZ - fit.elbo).toBeLessThan(0.01)
  })

  it('reaches it with the score function too, the enumerated gradient having none of its variance', () => {
    const score = fitReference(traceGraphElbo({ baseline: 'decay' }), 3000, 0.03)
    expect(max(score.probabilities.map((p, i) => Math.abs(p - (exact[i] as number))))).toBeLessThan(0.12)
    expect(score.elbo).toBeLessThanOrEqual(logZ + 0.05)
    const at = { z_auto_logits: REFERENCE_LOGITS }
    const variance = (e: ReturnType<typeof traceEnumElbo> | ReturnType<typeof traceGraphElbo>): number =>
      gradientMoments({
        estimator: e,
        model: score.model,
        guide: score.guide,
        data: undefined,
        params: at,
        key: key(2),
        repeats: 200,
      }).totalVariance
    expect(variance(traceEnumElbo())).toBeLessThan(1e-20)
    expect(variance(traceGraphElbo({ baseline: 'decay' }))).toBeGreaterThan(1)
  })
})

describe('a coupled model, whose posterior does not factorise', () => {
  // Three binary variables, each observed through a normal, with a coupling that rewards neighbours that agree. The exact
  // answer is a sum over the eight states; the mean-field optimum is the fixed point of coordinate ascent, written below with
  // plain numbers and no part of the library, and its ELBO is strictly below the evidence.
  const y = [0.3, 1.1, 1.6]
  const J = 2
  const coupled: Model = () => {
    const z = ['z1', 'z2', 'z3'].map((name) => sample(name, bernoulli({ probs: 0.5 })))
    for (const [i, v] of z.entries()) observe(`y${i + 1}`, normal(mul(v, 2), 1), y[i] as number)
    factor('coupling', mul(add(mul(z[0] as Value, z[1] as Value), mul(z[1] as Value, z[2] as Value)), J))
  }
  const logN = (x: number, m: number): number => -0.5 * Math.log(2 * Math.PI) - 0.5 * (x - m) ** 2
  const joint = (s: readonly number[]): number =>
    s.reduce((a, v, i) => a + Math.log(0.5) + logN(y[i] as number, 2 * v), 0) +
    J * ((s[0] as number) * (s[1] as number) + (s[1] as number) * (s[2] as number))
  const states = [0, 1, 2, 3, 4, 5, 6, 7].map((n) => [(n >> 2) & 1, (n >> 1) & 1, n & 1])
  const logZ = Math.log(states.reduce((a, s) => a + Math.exp(joint(s)), 0))
  const elbo = (q: readonly number[]): number =>
    states.reduce((a, s) => {
      const p = s.reduce((acc, v, i) => acc * (v === 1 ? (q[i] as number) : 1 - (q[i] as number)), 1)
      return p === 0 ? a : a + p * (joint(s) - Math.log(p))
    }, 0)
  // Coordinate ascent: q_i = sigmoid(log-odds of its observation + J times the neighbours' q).
  const neighbours = [[1], [0, 2], [1]]
  let q = [0.5, 0.5, 0.5]
  for (let sweep = 0; sweep < 200; sweep++)
    for (let i = 0; i < 3; i++) {
      const logit =
        logN(y[i] as number, 2) -
        logN(y[i] as number, 0) +
        J * (neighbours[i] ?? []).reduce((a, j) => a + (q[j] as number), 0)
      q = q.map((x, j) => (j === i ? 1 / (1 + Math.exp(-logit)) : x))
    }

  it('has a mean-field optimum, the fixed point of coordinate ascent, with an ELBO strictly below the evidence', () => {
    expect(logZ - elbo(q)).toBeGreaterThan(0.01)
    const r = svi(coupled, undefined, {
      key: key(3),
      guide: autoDiscrete(coupled),
      elbo: traceEnumElbo(),
      numSteps: 600,
      optimiser: adam({ learningRate: 0.1 }),
    })
    const fitted = ['z1', 'z2', 'z3'].map(
      (n) => 1 / (1 + Math.exp(-(flat(r.params[`${n}_auto_logits`] as Value)[0] as number))),
    )
    expect(max(fitted.map((p, i) => Math.abs(p - (q[i] as number))))).toBeLessThan(0.01)
    const last = r.elbos[r.elbos.length - 1] as number
    expect(Math.abs(last - elbo(q))).toBeLessThan(1e-3)
    expect(last).toBeLessThan(logZ)
  })
})

describe('a site on the unbounded integers', () => {
  // k ~ Poisson(4) observed through y ~ Poisson(2k + 0.5) at y = 9. The exact posterior is a sum over k (truncated far out), and
  // the best Poisson minimises the KL to it: found by a search over the rate with the exact table, no part of the guide.
  const model: Model = () => {
    const k = sample('k', poisson(4))
    observe('y', poisson(add(mul(k, 2), 0.5)), 9)
  }
  const logPmf = (k: number, rate: number): number => k * Math.log(rate) - rate - lgammaPlusOne(k)
  const lgammaPlusOne = (k: number): number =>
    Array.from({ length: k }, (_, i) => Math.log(i + 1)).reduce((a, b) => a + b, 0)
  const support = Array.from({ length: 60 }, (_, k) => k)
  const logJoint = support.map((k) => logPmf(k, 4) + logPmf(9, 2 * k + 0.5))
  const lse = Math.log(logJoint.reduce((a, b) => a + Math.exp(b), 0))
  const elboOf = (rate: number): number =>
    support.reduce((a, k) => a + Math.exp(logPmf(k, rate)) * ((logJoint[k] as number) - logPmf(k, rate)), 0)
  let best = 0.1
  for (let r = 0.1; r < 8; r += 0.001) if (elboOf(r) > elboOf(best)) best = r

  it('is fitted with the score function to the best Poisson, and its ELBO is below the evidence', () => {
    const r = svi(model, undefined, {
      key: key(4),
      guide: autoDiscrete(model),
      elbo: traceGraphElbo({ baseline: 'decay', numParticles: 4 }),
      numSteps: 3000,
      optimiser: adam({ learningRate: 0.02 }),
      average: 500,
    })
    const rate = flat(r.params['k_auto_rate'] as Value)[0] as number
    expect(Math.abs(rate - best)).toBeLessThan(0.25)
    expect(elboOf(best)).toBeLessThan(lse)
    expect(Math.abs(elboOf(rate) - elboOf(best))).toBeLessThan(0.02)
  })
})
