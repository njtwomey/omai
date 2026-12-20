import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { moons } from '../datasets/index.ts'
import { key, permutation } from '../random/index.ts'
import { type Tensor, tensor, toFlat } from '../tensor/index.ts'
import { Log, type Stepped } from '../trace/index.ts'
import { semiSupervisedClassifier, semiSupervisedMethods } from './semi-supervised-network.ts'

/** Two moons with three labels of each class among 500 rows, and 1000 fresh rows to test on. */
function problem(seed: number) {
  const train = generate(moons, { knobs: { n: 500, noise: 0.1 }, key: key(seed) }).data
  const held = generate(moons, { knobs: { n: 1000, noise: 0.1 }, key: key(seed + 100) }).data
  const y = Array.from(toFlat(train.y as Tensor))
  const count = [0, 0]
  const kept = new Set<number>()
  for (const i of permutation(key(seed + 7), 500).data) {
    const c = y[i] as number
    if ((count[c] as number) < 3) {
      count[c] = (count[c] as number) + 1
      kept.add(i)
    }
  }
  const labels = y.map((c, i) => (kept.has(i) ? c : -1))
  return { x: train.x as Tensor, y: tensor(labels), truth: y, held: held.x as Tensor, heldY: toFlat(held.y as Tensor) }
}

const problems = [1, 2, 3].map(problem)

/** The mean accuracy over the three problems on rows the fit never saw. */
function accuracy(kind: string): number[] {
  return problems.map((p, i) => {
    const fitted = semiSupervisedClassifier({ method: { kind } }).fit({ x: p.x, y: p.y }, { key: key(i + 1) })
    const found = toFlat(fitted.predict(p.held))
    return p.heldY.reduce((right, c, j) => right + (found[j] === c ? 1 : 0), 0) / p.heldY.length
  })
}

const average = (v: readonly number[]): number => v.reduce((a, b) => a + b, 0) / v.length

const last = (series: unknown): number => toFlat((series as { values: Tensor }).values).at(-1) as number

describe('semiSupervisedClassifier on two moons with six labels', () => {
  const baseline = accuracy('supervised')

  it('does better with a mean teacher than the same network on the labels alone, on every seed', () => {
    const taught = accuracy('meanTeacher')
    for (const [i, v] of taught.entries()) expect(v).toBeGreaterThan(baseline[i] as number)
    expect(average(taught)).toBeGreaterThan(average(baseline) + 0.03)
  })

  it('follows the moons with virtual adversarial training', () => {
    expect(average(accuracy('vat'))).toBeGreaterThan(0.93)
  })

  it('gains from its own confident answers, the pseudo-labels', () => {
    expect(average(accuracy('pseudoLabel'))).toBeGreaterThan(average(baseline) + 0.05)
  })

  it('does better with FixMatch than on the labels alone, its strong view keeping the class of a row', () => {
    expect(average(accuracy('fixMatch'))).toBeGreaterThan(average(baseline) + 0.05)
  })
})

describe('semiSupervisedClassifier', () => {
  const p = problems[0] as ReturnType<typeof problem>
  const data = { x: p.x, y: p.y }
  const short = { steps: 30, hidden: [8] }

  it('runs every method, and every method but the baseline reads the unlabelled rows', () => {
    const baseline = semiSupervisedClassifier({ ...short, method: { kind: 'supervised' } }).fit(data, { key: key(0) })
    const before = toFlat(baseline.predictProba(p.held))
    for (const kind of semiSupervisedMethods.names) {
      // A low threshold, so that the methods that have one count some rows this early.
      const method = kind === 'pseudoLabel' || kind === 'fixMatch' ? { kind, threshold: 0.5 } : { kind }
      const fitted = semiSupervisedClassifier({ ...short, method }).fit(data, { key: key(0) })
      expect(fitted.predictProba(p.held).shape).toEqual([1000, 2])
      const same = toFlat(fitted.predictProba(p.held)).every((v, i) => v === before[i])
      expect(same, kind).toBe(kind === 'supervised')
    }
  })

  it('records the losses, the rising weight, what counted and how the unlabelled rows are answered', () => {
    const fitted = semiSupervisedClassifier({ ...short, method: { kind: 'meanTeacher' }, weight: 2, rampUp: 0.5 })
      .withObservables({
        fit: {
          'semi/supervisedLoss': true,
          'semi/unlabelledLoss': true,
          'semi/weight': true,
          'semi/used': true,
          'semi/confidence': true,
          'semi/agreement': true,
          'semi/classShare': true,
          'semi/probabilities': Log({ every: 10 }),
        },
        predict: 'all',
      })
      .fit(data, { key: key(0) })
    const weight = toFlat((fitted.observed['semi/weight'] as { values: Tensor }).values)
    expect(weight[0]).toBeCloseTo(2 * Math.exp(-5), 12)
    expect(weight.at(-1)).toBe(2)
    expect(last(fitted.observed['semi/used'])).toBe(1)
    const supervised = toFlat((fitted.observed['semi/supervisedLoss'] as { values: Tensor }).values)
    expect(supervised.at(-1)).toBeLessThan(supervised[0] as number)
    expect(last(fitted.observed['semi/confidence'])).toBeGreaterThan(0.5)
    expect(last(fitted.observed['semi/agreement'])).toBeGreaterThan(0.8)
    const share = fitted.observed['semi/classShare'] as Stepped<readonly Tensor[]>
    expect(toFlat(share.values.at(-1) as Tensor).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
    const probabilities = fitted.observed['semi/probabilities'] as Stepped<readonly Tensor[]>
    expect(probabilities.values.at(-1)?.shape).toEqual([256, 2])
    const q = fitted.query(p.held)
    expect(q.observed['query/logits'].shape).toEqual([1000, 2])
  })

  it('counts only the rows it is confident of, under a threshold', () => {
    const fitted = semiSupervisedClassifier({ ...short, method: { kind: 'fixMatch', threshold: 0.99 } })
      .withObservables({ fit: { 'semi/used': true } })
      .fit(data, { key: key(0) })
    const used = toFlat((fitted.observed['semi/used'] as { values: Tensor }).values)
    // At the start the network is sure of nothing.
    expect(used[0]).toBe(0)
  })

  it('keeps the given labels, steps, and comes back from its parameters', () => {
    const estimator = semiSupervisedClassifier({ ...short, steps: 10 })
    const fitted = estimator.fit(data, { key: key(0) })
    expect(fitted.classes).toEqual([0, 1])
    for (const [i, c] of Array.from(toFlat(p.y)).entries()) if (c >= 0) expect(fitted.transduction[i]).toBe(c)
    const found = toFlat(fitted.predict(p.x))
    const given = Array.from(toFlat(p.y))
    expect(fitted.score(data)).toBeCloseTo(given.filter((c, i) => c >= 0 && found[i] === c).length / 6, 12)
    const again = estimator.revive(fitted.params)
    expect(toFlat(again.predictProba(p.held))).toEqual(toFlat(fitted.predictProba(p.held)))
    const session = estimator.session(data, { key: key(0) })
    session.advance()
    expect(session.fittedAt(session.t).predict?.(p.held).shape).toEqual([1000])
  })

  it('refuses targets it cannot read', () => {
    const model = semiSupervisedClassifier(short)
    const x = [[0], [1], [2], [3]]
    expect(() => model.fit({ x, y: [0, -2, 1, -1] })).toThrow(/-1/)
    expect(() => model.fit({ x, y: [0, -1, 0, -1] })).toThrow(/two classes/)
    expect(() => model.fit({ x: [0, 1, 2, 3], y: [0, -1, 1, -1] })).toThrow(/matrix/)
    const fitted = model.fit({ x, y: [0, -1, 1, -1] })
    expect(() => fitted.predict([[0, 1]])).toThrow(/rows must be/)
  })
})
