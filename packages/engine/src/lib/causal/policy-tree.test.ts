import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { treatmentEffects } from '../datasets/index.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import * as C from './index.ts'

/** A confounded study with a planted effect: covariates, treatment, outcome and each unit's true effect. */
function study(n: number, seed: number, setting: 'linear' | 'nonlinear') {
  const d = generate(treatmentEffects, {
    knobs: { n, covariates: 3, setting, ate: 0, heterogeneity: 2 },
    key: key(seed),
  })
  const rows = toArray(d.data.x as unknown as Tensor) as number[][]
  return {
    x: rows.map((r) => r.slice(0, 3)),
    treatment: rows.map((r) => r[3] as number),
    outcome: toFlat(d.data.y as unknown as Tensor),
    effect: toFlat(d.truth.effects?.ite as Tensor),
  }
}

const mean = (v: readonly number[]): number => v.reduce((a, b) => a + b, 0) / v.length

/** What a rule loses on each unit, against treating exactly those the treatment helps. */
const regret = (actions: readonly number[], effect: readonly number[]): number =>
  mean(effect.map((e, i) => Math.max(e, 0) - e * (actions[i] as number)))

describe('policy trees', () => {
  for (const setting of ['linear', 'nonlinear'] as const)
    it(`lose less on held-out units as the study grows (${setting})`, () => {
      const test = study(3000, 99, setting)
      const losses = [100, 300, 1000].map((n) =>
        mean(
          [1, 2, 3, 4, 5].map((seed) => {
            const rule = C.causalPolicyTree().fit(study(n, seed, setting))
            return regret(toFlat(rule.predict(test.x)), test.effect)
          }),
        ),
      )
      expect(losses[1]).toBeLessThan(losses[0] as number)
      expect(losses[2]).toBeLessThan(losses[1] as number)
      const constant = Math.min(
        regret(
          test.effect.map(() => 0),
          test.effect,
        ),
        regret(
          test.effect.map(() => 1),
          test.effect,
        ),
      )
      expect(losses[2]).toBeLessThan(constant / 10)
    })

  it('are worth on held-out data what their evaluation says', () => {
    const rule = C.causalPolicyTree().fit(study(1000, 1, 'linear'))
    const test = study(3000, 99, 'linear')
    const found = rule.evaluate(test)
    expect(found.gain.value).toBeGreaterThan(3 * (found.gain.standardError ?? 0))
    expect(rule.score(test as never)).toBe(found.value.value)
    // The true gain over the better constant rule: the effects the rule takes, against all or none of them.
    const actions = toFlat(rule.predict(test.x))
    const truth = mean(test.effect.map((e, i) => e * (actions[i] as number))) - Math.max(0, mean(test.effect))
    expect(Math.abs(found.gain.value - truth)).toBeLessThan(3 * (found.gain.standardError ?? 0))
  })

  it('search one root covariate a step and end at the fitted rule', () => {
    const data = study(200, 3, 'linear')
    const session = C.causalPolicyTree().session(data)
    session.advance({ steps: 1 })
    const first = session.fittedAt(session.t).params
    expect([-1, 0]).toContain(first.nodes[0]?.feature)
    session.advance()
    const whole = C.causalPolicyTree().fit(data)
    expect(session.t).toBe(3)
    expect(session.fittedAt(session.t).params).toEqual(whole.params)
    expect(whole.params.value).toBeGreaterThanOrEqual(first.value)
    const revived = C.causalPolicyTree().revive(JSON.parse(JSON.stringify(whole.params)))
    expect(toFlat(revived.predict(data.x))).toEqual(toFlat(whole.predict(data.x)))
  })

  it('records the scores it learns from and the value of every root split', () => {
    const data = study(200, 3, 'linear')
    const fitted = C.causalPolicyTree().withObservables({ fit: 'all', predict: 'all' }).fit(data)
    const values = toFlat(fitted.observed['search/value'].values as unknown as Tensor)
    expect(values.length).toBe(4)
    expect(values.at(-1)).toBe(fitted.params.value)
    const profiles = (fitted.observed['search/profile'].values as unknown as Tensor[]).map((v) => toFlat(v))
    expect(Math.max(...profiles.flat())).toBeCloseTo(fitted.params.value, 12)
    const scores = (fitted.observed['nuisance/scores'].values as unknown as Tensor[])[0] as Tensor
    expect(scores.shape).toEqual([200, 2])
    const q = fitted.query(data.x.slice(0, 4))
    const leaf = toFlat(q.observed['query/leaf'] as Tensor)
    expect(toFlat(q.observed['query/advantage'] as Tensor)).toEqual(
      leaf.map((at) => (fitted.params.nodes[at]?.values[1] ?? 0) - (fitted.params.nodes[at]?.values[0] ?? 0)),
    )
  })

  it('keep the smallest leaf asked for and lose little with split points at quantiles', () => {
    const data = study(300, 4, 'nonlinear')
    const scores = C.effectScores(data).arms
    const exact = C.policyTree(data.x, scores)
    const coarse = C.policyTree(data.x, scores, { splits: 20 })
    expect(coarse.value).toBeLessThanOrEqual(exact.value + 1e-12)
    expect(coarse.value).toBeGreaterThan(exact.value - 0.1)
    for (const node of C.policyTree(data.x, scores, { minLeaf: 40 }).nodes) expect(node.n).toBeGreaterThanOrEqual(40)
    expect(C.policyTree(data.x, scores, { depth: 0 }).nodes.length).toBe(1)
    expect(() => C.policyTree(data.x, [[1, 0]])).toThrow(/scores are/)
  })
})

describe('checking effect estimates on held-out data', () => {
  const test = study(2000, 99, 'nonlinear')

  it('scores units so that their mean is the AIPW estimate', () => {
    const scores = C.effectScores(test)
    expect(mean(toFlat(scores.effect))).toBeCloseTo(C.aipw(test, { folds: 5 }).estimate.value, 10)
  })

  it('passes a model that finds the effect and fails one that does not', () => {
    const model = C.drLearner(study(2000, 1, 'nonlinear'))
    const good = C.validateEffects(model.predict(test.x), test, { replicates: 50 })
    expect(good.calibration.pValue).toBeLessThan(1e-6)
    expect(Math.abs(good.calibration.slope.value - 1)).toBeLessThan(0.2)
    expect(good.targeting.autoc.value).toBeGreaterThan(5 * (good.targeting.autoc.standardError ?? 0))
    expect(good.grouped.calibrationR2).toBeGreaterThan(0.5)
    const noise = C.validateEffects(toFlat(normal(key(5), [2000])), test, { replicates: 50 })
    expect(noise.calibration.pValue).toBeGreaterThan(0.01)
    expect(Math.abs(noise.targeting.autoc.value)).toBeLessThan(3 * (noise.targeting.autoc.standardError ?? 0))
  })
})
