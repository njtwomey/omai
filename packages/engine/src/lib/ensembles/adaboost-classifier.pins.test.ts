// The AdaBoost classifier fitted before its members were given one shared feature matrix (and so one shared split
// index) per boosting run, pinned bit for bit: a hash of every state of a session, of its tape, and of the fitted
// parameters and predictions. The pins were taken from the code before the change.
import { describe, expect, it } from 'vitest'
import { gaussianNB } from '../../testing/learn.ts'
import { bitExact, hashOf } from '../../testing/pins.ts'
import type { Fitted, LearnData } from '../learn/estimator.ts'
import { key, uniform } from '../random/index.ts'
import { tensor, toFlat } from '../tensor/index.ts'
import { stateToJson } from '../trace/index.ts'
import { decisionTreeClassifier } from '../trees/decision-tree.ts'
import { adaBoostClassifier } from './adaboost.ts'
import { rusBoostClassifier } from './balanced.ts'

/**
 * Features with ties (half-rounded columns) and, at the given rate, missing values, three classes labelled 2, 5 and 9
 * (not 0, 1, 2), and weights.
 */
function dataset(seed: number, n: number, d: number, missing: number) {
  const u = toFlat(uniform(key(seed), [n, d]))
  const m = toFlat(uniform(key(seed + 1), [n, d]))
  const e = toFlat(uniform(key(seed + 2), [n]))
  const x = Array.from({ length: n }, (_, i) =>
    Array.from({ length: d }, (_, j) => {
      if ((m[i * d + j] ?? 0) < missing) return Number.NaN
      const v = 4 * (u[i * d + j] ?? 0) - 2
      return j % 2 === 0 ? Math.round(2 * v) / 2 : v
    }),
  )
  const z = x.map(([a = 0, b = 0], i) => (Number.isNaN(a) ? 0 : a * a) - (Number.isNaN(b) ? 0 : b) + (e[i] ?? 0) - 0.5)
  return {
    x,
    label: z.map((v) => (v > 0.5 ? 9 : v > -0.5 ? 5 : 2)),
    binary: z.map((v) => (v > 0 ? 1 : 0)),
    weights: Array.from(e, (v) => 0.5 + v),
  }
}

const A = dataset(31, 140, 4, 0)
const M = dataset(51, 120, 4, 0.1)
const T = dataset(41, 50, 4, 0)

/** The hashes of the parameters and of the probabilities and the staged predictions on `x`. */
function fitPin(f: Fitted, x: number[][]): string {
  const proba = Array.from(toFlat(f.predictProba?.(x) ?? (f.predict?.(x) as never)))
  const staged = (f as unknown as { stagedPredict: (x: number[][]) => unknown[] }).stagedPredict(x)
  return [f.params, proba, staged.map((t) => Array.from(toFlat(t as never)))]
    .map((v) => hashOf(JSON.stringify(stateToJson(v as never))))
    .join(' ')
}

/** The hash of every state of a session run for `steps` steps, and the hash of its tape. */
function sessionPin(
  s: { advance(b: { steps: number }): unknown; stateAt(t: number): unknown; t: number; run(): { events: unknown } },
  steps: number,
): string {
  s.advance({ steps })
  const states = Array.from({ length: s.t + 1 }, (_, t) => stateToJson(s.stateAt(t)))
  return `${s.t} ${hashOf(JSON.stringify(states))} ${hashOf(JSON.stringify(stateToJson(s.run().events)))}`
}

const k = key(5)

describe.skipIf(!bitExact)('the AdaBoost classifier, pinned', () => {
  it('stumps by SAMME on nested arrays: weights, then none, then a binary label', () => {
    const est = adaBoostClassifier({ nEstimators: 25 })
    const w = { x: A.x, y: A.label, weights: A.weights }
    const two = { x: A.x, y: A.binary }
    expect({
      weighted: fitPin(est.fit(w, { key: k }), T.x),
      session: sessionPin(est.session(w, { key: k, steps: 25 }), 25),
      plain: fitPin(est.fit({ x: A.x, y: A.label }, { key: k }), T.x),
      binary: fitPin(est.fit(two, { key: k }), T.x),
    }).toEqual(PINS.stumps)
  })

  it('SAMME.R on trees of depth 2, with missing values', () => {
    const est = adaBoostClassifier({
      nEstimators: 15,
      algorithm: 'SAMME.R',
      estimator: decisionTreeClassifier({ maxDepth: 2, record: 0 }),
    })
    const data = { x: M.x, y: M.label, weights: M.weights }
    expect({
      fit: fitPin(est.fit(data, { key: k }), T.x),
      session: sessionPin(est.session(data, { key: k, steps: 15 }), 15),
    }).toEqual(PINS.real)
  })

  it('the features as nested arrays and as a tensor give the same ensemble, a float32 tensor its own', () => {
    const est = adaBoostClassifier({ nEstimators: 12, learningRate: 0.7 })
    const as = (x: LearnData['x']): LearnData => ({ x, y: A.label, weights: A.weights })
    const nested = fitPin(est.fit(as(A.x), { key: k }), T.x)
    const t = fitPin(est.fit(as(tensor(A.x)), { key: k }), T.x)
    const f32 = fitPin(est.fit(as(tensor(A.x, { dtype: 'float32' })), { key: k }), T.x)
    expect({ nested, tensor: t, float32: f32 }).toEqual(PINS.inputs)
  })

  it('a base that is not a tree, and RUSBoost, which fits each member on its own sample', () => {
    const bayes = adaBoostClassifier({ nEstimators: 8, estimator: gaussianNB() })
    const rus = rusBoostClassifier({ nEstimators: 8 })
    const data = { x: A.x, y: A.binary }
    expect({
      bayes: fitPin(bayes.fit(data, { key: k }), T.x),
      rus: fitPin(rus.fit(data, { key: k }), T.x),
      rusSession: sessionPin(rus.session(data, { key: k, steps: 8 }), 8),
    }).toEqual(PINS.others)
  })

  it('a session read back and then continued', () => {
    const est = adaBoostClassifier({ nEstimators: 14, algorithm: 'SAMME.R' })
    const s = est.session({ x: A.x, y: A.label }, { key: k, steps: 14 })
    s.advance({ steps: 6 })
    const early = stateToJson(s.stateAt(3))
    s.advance({ steps: 6 })
    const middle = stateToJson(s.stateAt(8))
    s.advance({ steps: 2 })
    const last = stateToJson(s.stateAt(14))
    expect({
      states: hashOf(JSON.stringify([early, middle, last, stateToJson(s.run().events)])),
      fitted: fitPin(s.fittedAt(14), T.x),
    }).toEqual(PINS.interleaved)
  })
})

/** The pins, taken from the code before the change. */
const PINS: Record<'stumps' | 'real' | 'inputs' | 'others' | 'interleaved', Record<string, unknown>> = {
  stumps: {
    binary: 'fc101c5fbf5af8a1 4b0cda30a6ec0d86 28a7917789cb623d',
    plain: '27c5c27a2e313ea0 615c6c6ff800aff9 078a10e398b1d995',
    session: '25 9b4f265c392fdf46 1b07fdfbda842e0f',
    weighted: '1c822be99edf637b 8bf23c92612f3746 f5781eb7d99f225d',
  },
  real: {
    fit: '07d46871209e7b03 ce6b9b56815fa3dc b63e6cdc23e910de',
    session: '15 8e25d8ba540c899c a7cd2d6087067af6',
  },
  inputs: {
    float32: 'fa53042523e3288f 03d5a81b9d636969 ff8184452ef6611f',
    nested: 'b8b16111e21bbe47 03d5a81b9d636969 ff8184452ef6611f',
    tensor: 'b8b16111e21bbe47 03d5a81b9d636969 ff8184452ef6611f',
  },
  others: {
    bayes: '43e9f2094c8be38f 9e04e0853071482b cec04d37df96d80d',
    rus: 'da8b3e0b487e1479 eeb6047280939ef4 df677f6a84de3864',
    rusSession: '6 51dc57f10f3c91bb cfe5f77f7dc83363',
  },
  interleaved: {
    fitted: 'f022910d00bb57af 66a6f18a2afef08e 7ba73aea6d34ebd4',
    states: 'b7f86eceffb9d1de',
  },
}
