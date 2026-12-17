import { describe, expect, it } from 'vitest'
import { accuracyScore } from '../metrics/index.ts'
import { type Key, key, normal, split } from '../random/index.ts'
import { add, arange, equal, mod, mul, stack, toFlat, where } from '../tensor/index.ts'
import { mixtureDiscriminant } from './discriminant.ts'
import { semiSupervisedMixture } from './semi-supervised.ts'

const [first, second] = split(key(8), 2) as [Key, Key]
const n = 200
const group = mod(arange(n), 2)
const classes = toFlat(group)
const points = () => stack([mul(group, 2.5), mul(group, 2.5)], 1)
const x = add(points(), normal(first, [n, 2]))
const test = add(points(), normal(second, [n, 2]))
// Three labelled rows of each class.
const few = where(equal(mod(arange(n), 33), 0), group, -1)

const accuracy = (predicted: unknown): number => accuracyScore(classes, toFlat(predicted as never)).estimate.value

describe('semi-supervised Gaussian mixture', () => {
  it('is linear discriminant analysis when every row is labelled and the covariance is tied', () => {
    const f = semiSupervisedMixture.with({ covarianceType: 'tied' }).fit({ x, y: group })
    const lda = mixtureDiscriminant.with({ subclasses: 1 }).fit({ x, y: group })
    const [a, b] = [toFlat(f.predictProba(test)), toFlat(lda.predictProba(test))]
    for (const [i, v] of a.entries()) expect(v).toBeCloseTo(b[i] as number, 8)
  })

  it('gains from the unlabelled rows when the classes are Gaussian, and never lowers its objective', () => {
    const tied = semiSupervisedMixture.with({ covarianceType: 'tied' })
    const f = tied.withObservables({ fit: { 'solver/logLikelihood': true, 'solver/means': true } }).fit({ x, y: few })
    const alone = tied.with({ unlabelledWeight: 0 }).fit({ x, y: few })
    expect(accuracy(f.predict(test))).toBeGreaterThan(0.9)
    // The class means come closer to the truth than the six labelled rows place them.
    const error = (means: readonly (readonly number[])[]): number =>
      means.reduce((a, mu, k) => a + Math.hypot((mu[0] as number) - 2.5 * k, (mu[1] as number) - 2.5 * k), 0)
    expect(error(f.params.means)).toBeLessThan(error(alone.params.means) / 2)
    const objective = toFlat(f.observed['solver/logLikelihood'].values)
    expect(objective.every((v, t) => t === 0 || v >= (objective[t - 1] as number) - 1e-8)).toBe(true)
    expect(f.observed['solver/means'].values.at(-1)?.shape).toEqual([2, 2])
    expect(f.transduction).toHaveLength(n)
  })

  it('refuses data with one labelled class', () => {
    expect(() => semiSupervisedMixture.fit({ x, y: where(equal(arange(n), 0), 0, -1) })).toThrow(/two classes/)
  })
})
