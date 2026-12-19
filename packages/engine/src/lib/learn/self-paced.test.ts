import { describe, expect, it } from 'vitest'
import { linearModel } from '../linear/index.ts'
import { accuracyScore } from '../metrics/index.ts'
import { type Key, key, normal, split, uniform } from '../random/index.ts'
import { add, arange, greater, mod, mul, reshape, stack, sub, toFlat, where } from '../tensor/index.ts'
import { gaussianNaiveBayes } from './naive-bayes.ts'
import { selfPacedLearning, selfPacedWeights } from './self-paced.ts'

const [first, second, third] = split(key(5), 3) as [Key, Key, Key]
const n = 200
const classes = toFlat(mod(arange(n), 2))
// Two overlapping blobs, with a fifth of one class's labels flipped to the other.
const x = add(stack([mul(mod(arange(n), 2), 3), mul(mod(arange(n), 2), 3)], 1), normal(first, [n, 2]))
const flips = toFlat(uniform(second, [n]))
const y = classes.map((c, i) => (c === 0 && (flips[i] as number) < 0.3 ? 1 : c))
const clean = add(stack([mul(mod(arange(n), 2), 3), mul(mod(arange(n), 2), 3)], 1), normal(third, [n, 2]))

describe('self-paced learning', () => {
  it('weights rows by the three forms', () => {
    expect(selfPacedWeights([0, 0.2, 0.4, 0.6], 0.5, 'linear')).toEqual([1, 0.6, 0.19999999999999996, 0])
    const log = selfPacedWeights([0, 0.2, 0.6], 0.5, 'log')
    expect(log[0]).toBeCloseTo(1, 12)
    expect(log[1]).toBeCloseTo(Math.log(0.7) / Math.log(0.5), 12)
    expect(log[2]).toBe(0)
    expect(() => selfPacedWeights([0], 2, 'log')).toThrow(/below 1/)
  })

  it('is the plain fit when every row is under the threshold', () => {
    const f = selfPacedLearning({ estimator: gaussianNaiveBayes(), lambda0: 1e9, rounds: 2 }).fit({ x, y })
    const plain = gaussianNaiveBayes().fit({ x, y })
    expect(toFlat(f.predictProba?.(clean) as never)).toEqual(toFlat(plain.predictProba(clean)))
  })

  it('leaves the flipped labels out and does better on clean rows', () => {
    const f = selfPacedLearning({ estimator: gaussianNaiveBayes(), startFraction: 0.6, growth: 1.2, rounds: 5 }).fit({
      x,
      y,
    })
    const plain = gaussianNaiveBayes().fit({ x, y })
    const accuracy = (predicted: ReturnType<typeof plain.predict>): number =>
      accuracyScore(classes, toFlat(predicted)).estimate.value
    expect(accuracy(f.predict(clean))).toBeGreaterThanOrEqual(accuracy(plain.predict(clean)))
    const flipped = y.flatMap((v, i) => (v !== classes[i] ? [i] : []))
    const kept = flipped.filter((i) => (f.sampleWeights[i] as number) > 0).length
    expect(kept / flipped.length).toBeLessThan(0.3)
  })

  it('records the threshold rising and more rows joining', () => {
    const f = selfPacedLearning({ estimator: gaussianNaiveBayes(), rounds: 4, weighting: 'linear' })
      .withObservables({ fit: { 'solver/lambda': true, 'solver/selected': true, 'solver/weights': true } })
      .fit({ x, y })
    const lambda = toFlat(f.observed['solver/lambda'].values)
    expect(lambda).toHaveLength(5)
    expect(lambda.at(-1) as number).toBeGreaterThan(lambda[1] as number)
    const selected = toFlat(f.observed['solver/selected'].values)
    expect(selected.at(-1) as number).toBeGreaterThan(selected[1] as number)
    expect(f.observed['solver/weights'].values.at(-1)?.shape).toEqual([n])
  })

  it('wraps a regressor, keeping outliers out', () => {
    const t = reshape(arange(30), [30, 1])
    const clean = sub(mul(arange(30), 2), 5)
    const spoiled = add(clean, where(greater(mod(arange(30), 10), 8), 200, 0))
    const f = selfPacedLearning({ estimator: linearModel(), startFraction: 0.7, growth: 1.1, rounds: 4 }).fit({
      x: t,
      y: spoiled,
    })
    expect(toFlat(f.predict([[40]]))[0]).toBeCloseTo(75, 6)
  })
})
