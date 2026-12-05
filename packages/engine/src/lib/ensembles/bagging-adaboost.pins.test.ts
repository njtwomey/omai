// Bagging and the AdaBoost regressor fitted before the label encoding was hoisted out of the per-row loop and the members'
// training-row outputs were kept between stages, pinned bit for bit: a hash of every state of a session, of its tape, and
// of the fitted parameters and predictions. The pins were taken from the code before the change.
import { describe, expect, it } from 'vitest'
import { bitExact, hashOf } from '../../testing/pins.ts'
import type { Fitted } from '../learn/estimator.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { stateToJson } from '../trace/index.ts'
import { decisionTreeRegressor } from '../trees/decision-tree.ts'
import { adaBoostRegressor } from './adaboost.ts'
import { baggingClassifier, baggingRegressor } from './bagging.ts'
import { balancedBaggingClassifier } from './balanced.ts'

const PINS: Record<string, string> = {
  'bagging/classifier/fit': '761b97bee3a217d6 760c74556e16b383',
  'bagging/classifier/session': '5 74ea941a8f583a52 3842bd2f803980a3',
  'bagging/subspace/fit': '1cd5389bd49d6f77 91732b2cda7e0a8a',
  'bagging/balanced/fit': 'e70d783983d703a3 1c53ab9945c52ab1',
  'bagging/balanced/session': '4 14763710b7566a54 97bbe6e26ae8ef3e',
  'bagging/regressor/fit': '5f8adeca3994b60a 076741b92141d6b9',
  'bagging/regressor/session': '5 5fa275688cc559c2 7b9570c82fb19fe8',
  'adaboost/linear/fit': '5026a8d0aa85bb14 56ccdaddbb502e85',
  'adaboost/linear/staged': 'ca763ad2a02c462e',
  'adaboost/linear/session': '14 1d8748a401d12142 56c050af58e332b1',
  'adaboost/square/fit': '23f7ef7172caec51 5847b1071edd4ff3',
  'adaboost/square/staged': '71ef594535321dcb',
  'adaboost/square/session': '14 6b49e61ebf3b93ea 346eef0b9caf6f25',
  'adaboost/exponential/fit': '8ae648e5cd030871 451ea31c06060fce',
  'adaboost/exponential/staged': '842bca83ec5202ad',
  'adaboost/exponential/session': '14 8ca2c244de86cdb8 72ca640f66ef6d9f',
  'adaboost/stumps/session': '17 8ffcf279def95583 51ee68e677f7af04',
  'adaboost/stumps/fit': '2f35329cf4c6a4fe 92e69c7b11197545',
  'adaboost/perfect/session': '1 6f68f0cf1560c105 df7305fcbc16559c',
  'adaboost/perfect/fit': '842ac1d9a9d35a35 a59503eaef6d8022',
  'adaboost/interleaved': 'dbbf6f990f7b0979',
  'adaboost/interleaved/fitted': 'c4503750f946bd76 57438726d73c8bce',
}

/** Compare a pin with the value taken from the code before the speed fix (an unset pin fails and prints its value). */
function expectPin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) throw new Error(`PIN ${name} ${actual}`)
  expect(actual, name).toBe(want)
}

/** Features with ties (half-rounded columns), three classes labelled 2, 5 and 9 (not 0, 1, 2), a target and weights. */
function dataset(seed: number, n: number, d: number) {
  const u = toFlat(uniform(key(seed), [n, d]))
  const e = toFlat(uniform(key(seed + 1), [n]))
  const x = Array.from({ length: n }, (_, i) =>
    Array.from({ length: d }, (_, j) => {
      const v = 4 * (u[i * d + j] ?? 0) - 2
      return j % 2 === 0 ? Math.round(2 * v) / 2 : v
    }),
  )
  const z = x.map(([a = 0, b = 0], i) => a * a - b + (e[i] ?? 0) - 0.5)
  return {
    x,
    label: z.map((v) => (v > 0.5 ? 9 : v > -0.5 ? 5 : 2)),
    target: z.map((v, i) => v + Math.sin(3 * (x[i]?.[0] ?? 0))),
    weights: Array.from(e, (v) => 0.5 + v),
  }
}

const A = dataset(31, 90, 4)
const B = dataset(41, 40, 4)

/** The hashes of the parameters and of the predictions (probabilities for a classifier) on `x`. */
function fitPin(f: Fitted, x: number[][]): string {
  const out = Array.from(toFlat(f.predictProba?.(x) ?? (f.predict?.(x) as never)))
  return `${hashOf(JSON.stringify(stateToJson(f.params)))} ${hashOf(JSON.stringify(stateToJson(out)))}`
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

describe('bagging, pinned', () => {
  it('a classifier on labels that are not 0, 1, 2, its states and its tape', () => {
    const est = baggingClassifier({ nEstimators: 5, maxDepth: 3 } as never)
    expectPin('bagging/classifier/fit', fitPin(est.fit({ x: A.x, y: A.label }, { key: k }), B.x))
    expectPin('bagging/classifier/session', sessionPin(est.session({ x: A.x, y: A.label }, { key: k, steps: 5 }), 5))
  })

  it('a classifier with weights, features subsampled and no bootstrap', () => {
    const est = baggingClassifier({ nEstimators: 4, maxFeatures: 0.5, bootstrap: false, maxSamples: 0.7 })
    expectPin('bagging/subspace/fit', fitPin(est.fit({ x: A.x, y: A.label, weights: A.weights }, { key: k }), B.x))
  })

  it('balanced bagging, which reads the labels of every row', () => {
    const est = balancedBaggingClassifier({ nEstimators: 4 })
    expectPin('bagging/balanced/fit', fitPin(est.fit({ x: A.x, y: A.label }, { key: k }), B.x))
    expectPin('bagging/balanced/session', sessionPin(est.session({ x: A.x, y: A.label }, { key: k, steps: 4 }), 4))
  })

  it('a regressor', () => {
    const est = baggingRegressor({ nEstimators: 5 })
    expectPin('bagging/regressor/fit', fitPin(est.fit({ x: A.x, y: A.target }, { key: k }), B.x))
    expectPin('bagging/regressor/session', sessionPin(est.session({ x: A.x, y: A.target }, { key: k, steps: 5 }), 5))
  })
})

describe.skipIf(!bitExact)('the AdaBoost regressor, pinned', () => {
  it.each(['linear', 'square', 'exponential'] as const)(
    'loss %s: states, tape, parameters and staged predictions',
    (loss) => {
      const est = adaBoostRegressor({ nEstimators: 14, loss })
      const data = { x: A.x, y: A.target, weights: A.weights }
      const f = est.fit(data, { key: k })
      expectPin(`adaboost/${loss}/fit`, fitPin(f, B.x))
      const staged = (f as unknown as { stagedPredict: (x: number[][]) => unknown[] }).stagedPredict(B.x)
      expectPin(
        `adaboost/${loss}/staged`,
        hashOf(JSON.stringify(stateToJson(staged.map((t) => Array.from(toFlat(t as never)))))),
      )
      expectPin(`adaboost/${loss}/session`, sessionPin(est.session(data, { key: k, steps: 14 }), 14))
    },
  )

  it('a session read back and then continued: the combination of members is rebuilt for another list of members', () => {
    const est = adaBoostRegressor({ nEstimators: 14, loss: 'square' })
    const s = est.session({ x: A.x, y: A.target }, { key: k, steps: 14 })
    s.advance({ steps: 6 })
    const early = stateToJson(s.stateAt(3))
    s.advance({ steps: 6 })
    const middle = stateToJson(s.stateAt(8))
    s.advance({ steps: 2 })
    const last = stateToJson(s.stateAt(14))
    expectPin('adaboost/interleaved', hashOf(JSON.stringify([early, middle, last, stateToJson(s.run().events)])))
    expectPin('adaboost/interleaved/fitted', fitPin(s.fittedAt(14), B.x))
  })

  it('stumps as members: many tied predictions in the weighted median', () => {
    const est = adaBoostRegressor({
      nEstimators: 20,
      estimator: decisionTreeRegressor({ maxDepth: 1, record: 0 }),
    })
    const data = { x: A.x, y: A.target }
    expectPin('adaboost/stumps/session', sessionPin(est.session(data, { key: k, steps: 20 }), 20))
    expectPin('adaboost/stumps/fit', fitPin(est.fit(data, { key: k }), B.x))
  })

  it('stops at a perfect member', () => {
    const est = adaBoostRegressor({ nEstimators: 10, learningRate: 0.5 })
    const data = { x: B.x, y: B.x.map(([a = 0]) => (a > 0 ? 1 : -1)) }
    expectPin('adaboost/perfect/session', sessionPin(est.session(data, { key: k, steps: 10 }), 10))
    expectPin('adaboost/perfect/fit', fitPin(est.fit(data, { key: k }), A.x))
  })
})
