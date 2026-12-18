import { describe, expect, it } from 'vitest'
import { linearModel } from '../linear/index.ts'
import { toArray, toFlat, type Value } from '../tensor/index.ts'
import { policies } from '../trace/index.ts'
import { attributeClassifier, calibratedStacking, generalisedZeroShot } from './zero-shot.ts'

const flat = (v: unknown): number[] => Array.from(toFlat(v as Value))
const close = (actual: readonly number[], expected: readonly number[], digits = 8): void => {
  expect(actual).toHaveLength(expected.length)
  for (const [i, v] of actual.entries()) expect(v).toBeCloseTo(expected[i] ?? Number.NaN, digits)
}

// Four classes described by two binary attributes; class 3 = (1, 1) is never seen. Attribute 0 grows with the first
// coordinate, attribute 1 with the second.
const attributes = [
  [0, 0],
  [1, 0],
  [0, 1],
  [1, 1],
]
const x = [
  [0, 0],
  [0.2, 0.1],
  [3, 0],
  [3.2, 0.2],
  [0, 3],
  [0.2, 3.1],
]
const y = [0, 0, 1, 1, 2, 2]
const estimator = linearModel({ family: 'binomial', alpha: 0.01 })

describe('attributeClassifier', () => {
  const fitted = attributeClassifier({ attributes, estimator }).fit({ x, y })

  it('records each attribute classifier as a run of its own', () => {
    const rec = attributeClassifier({ attributes, estimator }).fit({ x, y }, { inner: policies.debug }).run
    const runs = rec.events.flatMap((e) => (e.type === 'run' ? [e.runId] : []))
    expect(runs).toEqual([
      'attribute-classifier/fit:none',
      'attribute-classifier/fit:none/linear-model/fit#1',
      'attribute-classifier/fit:none/linear-model/fit#1/irls#1',
      'attribute-classifier/fit:none/linear-model/fit#2',
      'attribute-classifier/fit:none/linear-model/fit#2/irls#1',
    ])
    const metrics = rec.events.flatMap((e) => (e.type === 'metric' ? [`${e.runId} ${e.name} ${e.step}`] : []))
    expect(new Set(metrics).size).toBe(metrics.length)
  })

  it('learns one model per attribute and records the seen classes', () => {
    expect(fitted.seen).toEqual([0, 1, 2])
    expect(fitted.params.models).toHaveLength(2)
    expect(fitted.attributeProbabilities([[3, 0]]).shape).toEqual([1, 2])
  })

  it('scores an unseen class by the attributes it combines', () => {
    expect(flat(fitted.predict([[3, 3]]))).toEqual([3])
    expect(
      flat(
        fitted.predict([
          [3, 0],
          [0, 3],
          [0, 0],
        ]),
      ),
    ).toEqual([1, 2, 0])
  })

  it('has class scores equal to the sum of the log-probabilities of its attribute values', () => {
    const p = flat(fitted.attributeProbabilities([[2, 1]]))
    const [p0, p1] = [p[0] ?? 0, p[1] ?? 0]
    const expected = [
      Math.log(1 - p0) + Math.log(1 - p1),
      Math.log(p0) + Math.log(1 - p1),
      Math.log(1 - p0) + Math.log(p1),
      Math.log(p0) + Math.log(p1),
    ]
    close(flat(fitted.scores([[2, 1]])), expected, 10)
  })

  it('restricts the prediction to the given classes, and its probabilities sum to one', () => {
    expect(flat(fitted.predict([[3, 3]], [0, 1, 2]))).toHaveLength(1)
    expect([0, 1, 2]).toContain(flat(fitted.predict([[3, 3]], [0, 1, 2]))[0])
    expect(flat(fitted.predictProba([[3, 3]])).reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12)
  })

  it('takes an attribute that is constant on the seen classes as constant', () => {
    // Attribute 1 is 0 for every seen class here.
    const f = attributeClassifier({
      attributes: [
        [0, 0],
        [1, 0],
        [0, 1],
      ],
      estimator,
    }).fit({ x: x.slice(0, 4), y: [0, 0, 1, 1] })
    expect(f.params.models[1]).toBeNull()
    expect(f.params.constants[1]).toBe(0)
    expect(flat(f.predict([[3, 0]]))).toEqual([1])
  })

  it('is refused for attributes outside [0, 1], ragged descriptions and labels beyond the classes', () => {
    expect(() => attributeClassifier({ attributes: [[2]], estimator })).toThrow(/\[0, 1\]/)
    expect(() => attributeClassifier({ attributes: [[0], [0, 1]], estimator })).toThrow(/same number/)
    expect(() => attributeClassifier({ attributes, estimator }).fit({ x, y: [0, 0, 1, 1, 2, 7] })).toThrow(
      /class indices/,
    )
  })
})

describe('calibratedStacking', () => {
  it('subtracts gamma from the seen classes only', () => {
    expect(
      toArray(
        calibratedStacking(
          [
            [-1, -2, -1.5],
            [0, 0, 0],
          ],
          [0, 1],
          0.75,
        ),
      ),
    ).toEqual([
      [-1.75, -2.75, -1.5],
      [-0.75, -0.75, 0],
    ])
  })

  it('moves predictions from seen to unseen classes as gamma grows', () => {
    const scores = [
      [-1, -3],
      [-1, -2.5],
      [-2, -1],
    ]
    const pick = (gamma: number): number[] =>
      calibratedStacking(scores, [0], gamma).shape[0] === 3
        ? (toArray(calibratedStacking(scores, [0], gamma)) as number[][]).map((r) =>
            (r[1] ?? 0) > (r[0] ?? 0) ? 1 : 0,
          )
        : []
    expect(pick(0)).toEqual([0, 0, 1])
    expect(pick(1.6)).toEqual([0, 1, 1])
    expect(pick(3)).toEqual([1, 1, 1])
  })
})

describe('generalisedZeroShot', () => {
  it('averages per-class accuracy over seen and unseen classes and takes the harmonic mean', () => {
    // Class 0: 2 of 2; class 1: 1 of 2 (seen: mean 0.75). Class 2: 1 of 4; class 3: 0 of 1 (unseen: mean 0.125).
    const truth = [0, 0, 1, 1, 2, 2, 2, 2, 3]
    const predicted = [0, 0, 1, 0, 2, 0, 1, 3, 0]
    const r = generalisedZeroShot(predicted, truth, [0, 1])
    expect(r.seen).toBeCloseTo(0.75, 12)
    expect(r.unseen).toBeCloseTo(0.125, 12)
    expect(r.harmonic).toBeCloseTo((2 * 0.75 * 0.125) / 0.875, 12)
    close(flat(r.perClass), [1, 0.5, 0.25, 0])
  })

  it('is zero when either side is zero, and ignores classes absent from the truth', () => {
    expect(generalisedZeroShot([0, 0], [0, 1], [0], 3).harmonic).toBe(0)
    const r = generalisedZeroShot([0, 1], [0, 1], [0, 1, 2], 3)
    expect(r.seen).toBe(1)
    expect(Number.isNaN(r.unseen)).toBe(true)
  })

  it('shows the seen bias that calibrated stacking removes', () => {
    // Unseen-class examples (class 2) score 0.4 below the seen classes: a plain argmax never finds them.
    const scores = [
      [-1, -2, -1.4],
      [-2, -1, -1.4],
      [-1.1, -2, -1.5],
      [-1.4, -1, -1.9],
    ]
    const truth = [2, 2, 0, 1]
    const argmaxOf = (s: number[][]): number[] => s.map((r) => r.indexOf(Math.max(...r)))
    const plain = generalisedZeroShot(argmaxOf(scores), truth, [0, 1], 3)
    const calibrated = generalisedZeroShot(
      argmaxOf(toArray(calibratedStacking(scores, [0, 1], 0.5)) as number[][]),
      truth,
      [0, 1],
      3,
    )
    expect(plain.unseen).toBe(0)
    expect(calibrated.unseen).toBe(1)
    expect(calibrated.harmonic).toBeGreaterThan(plain.harmonic)
  })

  it('refuses predictions and truth of different lengths', () => {
    expect(() => generalisedZeroShot([0], [0, 1], [0])).toThrow(/differ in length/)
  })
})
