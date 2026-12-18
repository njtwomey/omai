import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { replyPreferences } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray, toFlat, zeros } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { tilted } from './best-of-n.ts'
import {
  type PreferenceData,
  preferenceData,
  preferenceObjectives,
  preferencePolicy,
  preferencePolicyAlgorithm,
} from './preference-policy.ts'
import { preferenceRewardModel } from './preference-reward.ts'

function made(knobs: Record<string, unknown> = {}) {
  const g = generate(replyPreferences, { knobs: knobs as never })
  const reward = (g.truth as { extra: { reward: number[][] } }).extra.reward
  return { g, reward, data: preferenceData(g.data, reward) }
}

const { data, reward } = made()
const unseen = made({ part: 'test' })
const reference = preferencePolicy({ steps: 0 }).fit(data)
const best = (table: number[][]): number => table.reduce((s, row) => s + Math.max(...row), 0) / table.length

describe('a reply policy tuned from preferences', () => {
  it('starts at the reference, which is far from the best replies', () => {
    expect(reference.params.weights).toEqual([0, 0, 0, 0, 0, 0])
    expect(reference.score(data)).toBeLessThan(0.5)
    expect(best(reward)).toBeGreaterThan(2.5)
  })

  it('earns more with every objective, on the requests it learnt from and on new ones', () => {
    for (const kind of preferenceObjectives.names) {
      const fitted = preferencePolicy({ objective: { kind } }).fit(data)
      // ORPO has no reference in its loss and moves more slowly than the others.
      const gain = kind === 'orpo' ? 0.7 : 2
      expect(fitted.score(data), kind).toBeGreaterThan(reference.score(data) + gain)
      expect(fitted.score(unseen.data), kind).toBeGreaterThan(reference.score(unseen.data) + gain)
    }
  })

  it('with DPO, finds the weights of the Bradley-Terry reward model over beta, and near the rater’s own', () => {
    const many = made({ pairs: 200 })
    const features = (toArray(many.g.data.features) as number[][][]).flat()
    const losers = toFlat(many.data.losers as never)
    const differences = toFlat(many.data.winners as never).map((w, i) =>
      (features[w] as number[]).map((v, j) => v - ((features[losers[i] as number] as number[])[j] as number)),
    )
    // An independent fit by Newton's method: the rater's reward over the noise, with no policy anywhere.
    const rater = preferenceRewardModel({ alpha: 1e-9 }).fit({ x: differences, y: differences.map(() => 1) })
    const algorithm = preferencePolicyAlgorithm(many.data, {
      objective: { kind: 'dpo', beta: 1 },
      learningRate: 0.3,
      steps: 600,
    })
    const { state } = runAlgorithm(algorithm, { key: key(0), maxSteps: 600 })
    const weights = toFlat(state.weights)
    for (const [i, w] of weights.entries()) expect(w).toBeCloseTo(rater.weights[i] as number, 3)
    const { weights: truth, temperature } = (many.g.truth as { extra: { weights: number[]; temperature: number } })
      .extra
    for (const [i, w] of weights.entries()) expect(Math.abs(w - (truth[i] as number) / temperature)).toBeLessThan(0.7)

    // So the tuned policy is near the KL-regularised optimum: the reference tilted by the true reward.
    const probabilities = toArray(state.probabilities) as number[][]
    const prior = toArray(many.g.data.reference) as number[][]
    for (const [p, row] of probabilities.entries()) {
      const optimum = toFlat(tilted(many.reward[p] as number[], temperature, { logBase: prior[p] as number[] }).weights)
      for (const [a, q] of row.entries()) expect(Math.abs(q - (optimum[a] as number))).toBeLessThan(0.12)
    }
  })

  it('shows the policy moving: reward up, distance from the reference up, at every step', () => {
    for (const kind of ['dpo', 'grpo']) {
      const fitted = preferencePolicy({ objective: { kind }, steps: 40 }).withObservables({ fit: 'all' }).fit(data)
      const { observed } = fitted
      const earned = toFlat(observed['policy/reward'].values)
      const distance = toFlat(observed['policy/klFromReference'].values)
      expect(earned).toHaveLength(41)
      expect(earned[0]).toBeCloseTo(reference.score(data), 12)
      expect(earned[40]).toBeGreaterThan((earned[0] as number) + 1.5)
      expect(earned[40]).toBeCloseTo(fitted.score(data), 12)
      expect(distance[0]).toBeCloseTo(0, 12)
      expect(distance[40]).toBeGreaterThan(0.3)
      const policies = observed['policy/probabilities'].values
      expect(policies).toHaveLength(41)
      expect(policies[0]?.shape).toEqual([16, 5])
      for (const row of toArray(policies[20] as never) as number[][])
        expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
      expect(observed['policy/weights'].values[40]?.shape).toEqual([6])
      expect(toFlat(observed['policy/agreement'].values)[40]).toBeGreaterThan(0.75)
    }
  })

  it('can be stepped: the policy at any point of a session', () => {
    const session = preferencePolicy().session(data, { key: key(0), mode: 'eager' })
    const early = session.fittedAt(5).score(data)
    const late = session.fittedAt(60).score(data)
    expect(early).toBeGreaterThan(reference.score(data))
    expect(late).toBeGreaterThan(early)
  })

  it('says what each property adds to a reply, and comes back from its weights', () => {
    const fitted = preferencePolicy().withObservables({ predict: 'all' }).fit(data)
    const answer = fitted.query(unseen.data)
    expect(answer.observed['query/contributions'].shape).toEqual([16, 5, 6])
    expect(answer.observed['query/reference'].shape).toEqual([16, 5])
    expect(answer.predicted).toEqual(fitted.predict(unseen.data))
    // The likeliest reply is a correct and polite one for nearly every request.
    const earned = answer.predicted.reduce((s, a, p) => s + (unseen.reward[p]?.[a] ?? 0), 0) / 16
    expect(earned).toBeGreaterThan(best(unseen.reward) - 0.5)
    const again = preferencePolicy().revive(JSON.parse(JSON.stringify(fitted.serialise().params)))
    expect(toFlat(again.probabilities(unseen.data))).toEqual(toFlat(answer.proba))
  })

  it('takes the knobs of its objective, and refuses what it cannot learn from', () => {
    expect(preferencePolicy({ objective: { kind: 'grpo' } }).hyper.objective).toEqual({
      kind: 'grpo',
      groupSize: 8,
      epochs: 1,
      clipRange: 0.2,
      klCoefficient: 0,
    })
    expect(preferencePolicy().with({ objective: { kind: 'ipo' } }).hyper.objective).toEqual({ kind: 'ipo', tau: 0.1 })
    // A penalty on leaving the reference keeps GRPO nearer to it.
    const kl = (klCoefficient: number): number =>
      toFlat(
        preferencePolicy({ objective: { kind: 'grpo', klCoefficient } })
          .withObservables({ fit: { 'policy/klFromReference': true } })
          .fit(data).observed['policy/klFromReference'].values,
      ).at(-1) as number
    expect(kl(1)).toBeLessThan(0.6 * kl(0))
    const { reward: _reward, ...unscored } = data
    expect(
      preferencePolicy()
        .fit(unscored as PreferenceData)
        .predict(unscored),
    ).toHaveLength(16)
    expect(() => preferencePolicy({ objective: { kind: 'grpo' } }).fit(unscored as PreferenceData)).toThrow(/reward/)
    expect(() =>
      preferencePolicy()
        .fit(unscored as PreferenceData)
        .score(unscored),
    ).toThrow(/reward/)
    expect(() => preferencePolicy().fit({ ...data, winners: [], losers: [] })).toThrow(/no comparisons/)
    expect(() => preferencePolicy().fit({ ...data, losers: [0] })).toThrow(/one loser/)
    expect(() => preferencePolicy().fit({ ...data, reference: [[0]] })).toThrow(/reference/)
    expect(() =>
      preferencePolicy()
        .fit(data)
        .predict({ features: [[[1], [0]]], reference: [[0, 0]] }),
    ).toThrow(/properties/)
    const drawn = zeros(unseen.g.data.ranks.shape, { dtype: 'int32' }) as Tensor<'int32'>
    expect(() => preferenceData({ ...unseen.g.data, ranks: drawn })).toThrow(/tie/)
  })
})
