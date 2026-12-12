import { describe, expect, it } from 'vitest'
import { fewShotEpisode } from '../datasets/episodes.ts'
import { key } from '../random/index.ts'
import {
  add,
  arange,
  div,
  floor,
  mod,
  mul,
  stack,
  toArray,
  toFlat,
  type Value,
  zeros,
  zerosLike,
} from '../tensor/index.ts'
import { prototypeClassifier, scoreEpisode } from './prototype-classifier.ts'

const flat = (v: unknown): number[] => Array.from(toFlat(v as Value))
const close = (actual: readonly number[], expected: readonly number[], digits = 10): void => {
  expect(actual).toHaveLength(expected.length)
  for (const [i, v] of actual.entries()) expect(v).toBeCloseTo(expected[i] ?? Number.NaN, digits)
}
const data = {
  x: [
    [0, 0],
    [2, 0],
    [10, 0],
    [12, 0],
    [0, 10],
    [0, 12],
  ],
  y: [0, 0, 1, 1, 2, 2],
}

describe('prototypeClassifier', () => {
  const fitted = prototypeClassifier().fit(data)

  it('stores the class means as its parameters', () => {
    expect(fitted.params).toEqual({
      classes: [0, 1, 2],
      prototypes: [
        [1, 0],
        [11, 0],
        [0, 11],
      ],
    })
  })

  it('predicts the nearest prototype', () => {
    expect(
      flat(
        fitted.predict([
          [3, 0],
          [9, 1],
          [1, 8],
        ]),
      ),
    ).toEqual([0, 1, 2])
  })

  it('gives the softmax of minus the squared distances, scaled', () => {
    // The point (3, 0): squared distances 4, 64, 9 + 121 = 130.
    const logits = [-4, -64, -130]
    const z = Math.max(...logits)
    const e = logits.map((l) => Math.exp(l - z))
    const total = e.reduce((s, v) => s + v, 0)
    close(
      flat(fitted.predictProba([[3, 0]])),
      e.map((v) => v / total),
    )
    const sharper = prototypeClassifier({ scale: 0.1 }).fit(data)
    const slow = [-0.4, -6.4, -13].map((l) => Math.exp(l))
    const s = slow.reduce((a, v) => a + v, 0)
    close(
      flat(sharper.predictProba([[3, 0]])),
      slow.map((v) => v / s),
    )
  })

  it('has log-probabilities that match, and a vector decision function for two classes', () => {
    const p = flat(fitted.predictProba([[3, 0]]))
    close(flat(fitted.predictLogProba([[3, 0]])), p.map(Math.log))
    const two = prototypeClassifier().fit({ x: [[0], [2], [10], [12]], y: [0, 0, 1, 1] })
    // Prototypes 1 and 11; the point 4: logits -9 and -49; the decision value is the difference of class 1 over class 0.
    close(flat(two.decisionFunction([[4]])), [-40])
    expect(toArray(two.decisionFunction([[4], [9]]))).toHaveLength(2)
  })

  it('uses sample weights in the class means', () => {
    const weighted = prototypeClassifier().fit({ x: [[0], [4], [10]], y: [0, 0, 1], weights: [3, 1, 1] })
    expect(weighted.params.prototypes).toEqual([[1], [10]])
  })

  it('under cosine distance ignores the length of the points', () => {
    const cosine = prototypeClassifier({ metric: 'cosine', scale: 10 }).fit({
      x: [
        [1, 0],
        [2, 0.1],
        [0, 1],
        [0.1, 3],
      ],
      y: [0, 0, 1, 1],
    })
    expect(
      flat(
        cosine.predict([
          [100, 5],
          [0.01, 0.02],
        ]),
      ),
    ).toEqual([0, 1])
  })

  it('round-trips through revive, and refuses missing labels and a wrong width', () => {
    const again = prototypeClassifier().revive(fitted.params)
    close(flat(again.predictProba([[3, 0]])), flat(fitted.predictProba([[3, 0]])), 12)
    expect(() => prototypeClassifier().fit({ x: [[0]] })).toThrow(/class labels/)
    expect(() => fitted.predict([[1, 2, 3]])).toThrow(/features/)
  })

  it('scores accuracy by default', () => {
    expect(
      fitted.score?.({
        x: [
          [3, 0],
          [9, 1],
          [1, 8],
          [9, 0],
        ],
        y: [0, 1, 2, 0],
      }),
    ).toBeCloseTo(0.75, 12)
  })
})

describe('scoreEpisode', () => {
  const episode = {
    support: {
      x: [
        [0, 0],
        [10, 0],
      ],
      y: [0, 1],
    },
    query: {
      x: [
        [1, 1],
        [9, -1],
        [8, 0],
      ],
      y: [0, 1, 0],
    },
  }

  it('classifies the queries by the support prototypes', () => {
    const score = scoreEpisode(episode)
    expect(score.accuracy).toBeCloseTo(2 / 3, 12)
    expect(flat(score.predictions)).toEqual([0, 1, 1])
    expect(score.probabilities.shape).toEqual([3, 2])
  })

  it('embeds both sets first, and a perfect embedding makes an episode of separable classes easy', () => {
    // Four classes of six rows: class c sits near (10 c, 0), spread by 0.1 along the first axis.
    const i = arange(24)
    const cls = floor(div(i, 6))
    const x = stack([add(mul(cls, 10), mul(mod(i, 6), 0.1)), zerosLike(i)], 1)
    const e = fewShotEpisode({ x, y: cls }, { ways: 3, shots: 2, queries: 3, key: key(0) })
    expect(scoreEpisode(e).accuracy).toBe(1)
    // An embedding that collapses everything to one point gives the first class always: the accuracy is the chance level.
    const collapsed = scoreEpisode(e, {
      embed: (x) => zeros([x.shape[0] ?? 0, 2]),
    })
    expect(collapsed.accuracy).toBeCloseTo(1 / 3, 12)
  })
})
