import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { Log, metricSeries, tensorSeries } from '../trace/index.ts'
import { decisionTreeClassifier } from '../trees/decision-tree.ts'
import { trAdaBoostClassifier, transferData } from './tradaboost.ts'

const stump = decisionTreeClassifier({ maxDepth: 1, record: 0 })

// Source rows 0..5 follow a threshold near 2.75; the target rows are all class 0, which the source contradicts above 2.75.
const small = transferData(
  [[0], [1], [2], [3], [4], [5], [1.5], [2.5], [4.5], [0.2]],
  [0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
)
const domain = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
const labels = [0, 0, 0, 1, 1, 1, 0, 0, 0, 0]

/** The updates written out from the definition, from the weights a member was fitted to and its predictions. */
function reference(
  fittedTo: readonly number[],
  predicted: ArrayLike<number>,
  options: { rounds: number; dynamic: boolean; minError: number },
): { eps: number; beta: number; next: number[] } {
  const n = fittedTo.length
  const nSource = domain.filter((d) => d === 0).length
  const betaSource = 1 / (1 + Math.sqrt((2 * Math.log(nSource)) / options.rounds))
  let targetWeight = 0
  let targetMiss = 0
  fittedTo.forEach((w, i) => {
    if (domain[i] === 1) {
      targetWeight += w
      if (predicted[i] !== labels[i]) targetMiss += w
    }
  })
  const eps = Math.min(0.5 - options.minError, Math.max(options.minError, targetMiss / targetWeight))
  const beta = eps / (1 - eps)
  const next = Array.from({ length: n }, (_, i) => {
    const miss = predicted[i] === labels[i] ? 0 : 1
    return domain[i] === 1
      ? (fittedTo[i] ?? 0) / beta ** miss
      : (fittedTo[i] ?? 0) * betaSource ** miss * (options.dynamic ? 2 * (1 - eps) : 1)
  })
  const total = next.reduce((a, b) => a + b, 0)
  return { eps, beta, next: next.map((v) => v / total) }
}

describe('trAdaBoostClassifier', () => {
  for (const dynamic of [false, true]) {
    it(`follows the weight updates of the definition round by round (dynamic ${dynamic})`, () => {
      const rounds = 4
      const fitted = trAdaBoostClassifier({ estimator: stump, rounds, dynamic }).fit(small)
      const p = fitted.params
      expect(p.members).toHaveLength(rounds)
      // The start: the target rows hold their share of the rows (4 of 10), each source row an equal part of the rest.
      expect(p.weights[0]?.[0]).toBeCloseTo(0.6 / 6, 12)
      expect(p.weights[0]?.[9]).toBeCloseTo(0.4 / 4, 12)
      for (let t = 0; t < rounds - 1; t++) {
        const member = stump.revive(p.members[t] as never)
        const expected = reference(p.weights[t] ?? [], toFlat(member.predict(small.x)), {
          rounds,
          dynamic,
          minError: 1e-3,
        })
        expect(p.betas[t]).toBeCloseTo(expected.beta, 12)
        p.weights[t + 1]?.forEach((w, i) => {
          expect(w).toBeCloseTo(expected.next[i] ?? 0, 12)
        })
      }
    })
  }

  it('multiplies a missed target row by 1 / beta, with the error and factor of the definition', () => {
    const p = trAdaBoostClassifier({ estimator: stump, rounds: 3 }).fit(small).params
    // All rows start at 0.1. The stump splits at 2.75 and misses only the target row 4.5 (index 8): a quarter of the
    // target weight, beta = (1/4) / (3/4). Its weight triples, and the rows are normalised by 1.2.
    expect(p.targetErrors[0]).toBeCloseTo(0.25, 12)
    expect(p.betas[0]).toBeCloseTo(1 / 3, 12)
    expect(p.sourceShares[0]).toBeCloseTo(0.6, 12)
    expect(p.weights[1]?.[8]).toBeCloseTo(0.3 / 1.2, 12)
    expect(p.weights[1]?.[0]).toBeCloseTo(0.1 / 1.2, 12)
  })

  it('takes the vote of the second half of the rounds, weighted by ln(1 / beta)', () => {
    const rounds = 5
    const fitted = trAdaBoostClassifier({ estimator: stump, rounds }).fit(small)
    const p = fitted.params
    const x = [[0.1], [2.6], [2.9], [4.9]]
    const preds = p.members.map((m) => toFlat(stump.revive(m).predict(x)))
    // Rounds 3 to 5 (1-based) vote: ceil(5 / 2) = 3.
    const alphas = p.betas.map((b) => Math.log(1 / b))
    const want = x.map((_, i) => {
      let ones = 0
      let total = 0
      for (let t = 2; t < rounds; t++) {
        total += alphas[t] ?? 0
        if (preds[t]?.[i] === 1) ones += alphas[t] ?? 0
      }
      return ones >= total / 2 ? 1 : 0
    })
    expect(Array.from(toFlat(fitted.predict(x)))).toEqual(want)
    const proba = toFlat(fitted.predictProba(x))
    expect((proba[0] ?? 0) + (proba[1] ?? 0)).toBeCloseTo(1, 12)
  })

  it('gives the vote of every shorter run in stagedPredict, the last of them being predict', () => {
    const fitted = trAdaBoostClassifier({ estimator: stump, rounds: 6 }).fit(small)
    const x = [[0.1], [2.6], [2.9], [4.9]]
    const staged = fitted.stagedPredict(x)
    expect(staged).toHaveLength(6)
    expect(Array.from(toFlat(staged[5] as never))).toEqual(Array.from(toFlat(fitted.predict(x))))
    // After one round the vote is that member alone.
    expect(Array.from(toFlat(staged[0] as never))).toEqual(
      Array.from(toFlat(stump.revive(fitted.params.members[0] as never).predict(x))),
    )
  })

  it('moves weight off source rows that contradict the target, and beats the pooled tree', () => {
    const xs = Array.from({ length: 40 }, (_, i) => [-2 + (4 * i) / 39])
    const rule = (v: number): number => (v > 0 ? 1 : 0)
    // The source labels are wrong for x above 1; six target rows follow the true rule.
    const ys = xs.map(([v = 0]) => (v > 1 ? 0 : rule(v)))
    const xt = [[-1.5], [-0.5], [0.4], [1.2], [1.6], [1.9]]
    const yt = xt.map(([v = 0]) => rule(v))
    const x = [...xs, ...xt]
    const y = [...ys, ...yt]
    const data = transferData(x, y, [...xs.map(() => 0), ...xt.map(() => 1)])
    const tree = decisionTreeClassifier({ maxDepth: 2, record: 0 })
    const grid = Array.from({ length: 41 }, (_, i) => [-2 + i / 10])
    const accuracy = (pred: ArrayLike<number>): number =>
      grid.reduce((s, [v = 0], i) => s + (pred[i] === rule(v) ? 1 : 0), 0) / grid.length
    const fitted = trAdaBoostClassifier({ estimator: tree, rounds: 10, targetShare: 0.5 }).fit(data)
    const pooled = tree.fit({ x, y }, { explain: false })
    const tr = accuracy(toFlat(fitted.predict(grid)))
    expect(tr).toBeGreaterThan(0.9)
    expect(tr).toBeGreaterThan(accuracy(toFlat(pooled.predict(grid))) + 0.1)
    const contradicting = xs.map(([v = 0], i) => (v > 1 ? i : -1)).filter((i) => i >= 0)
    const mass = (round: number): number =>
      contradicting.reduce((s, i) => s + (fitted.params.weights[round]?.[i] ?? 0), 0)
    expect(mass(9)).toBeLessThan(0.1 * mass(0))
  })

  it('logs the target error, factor, source share and weights of every round on the tape', () => {
    const s = trAdaBoostClassifier({ estimator: stump, rounds: 4 }).session(small, {
      key: key(0),
      logs: {
        'transfer/targetError': Log(),
        'transfer/beta': Log(),
        'transfer/sourceShare': Log(),
        'transfer/weights': Log({ detail: 'full' }),
      },
    })
    s.advance()
    expect(metricSeries(s.run(), 'transfer/beta').values).toHaveLength(4)
    expect(metricSeries(s.run(), 'transfer/sourceShare').values[0]).toBeCloseTo(0.6, 12)
    expect(tensorSeries(s.run(), 'transfer/weights')).toHaveLength(4)
  })

  it('refuses data with no domain, a bad domain, a missing domain of rows, and sample weights', () => {
    const est = trAdaBoostClassifier({ estimator: stump, rounds: 2 })
    expect(() => est.fit({ x: small.x, y: small.y ?? [] })).toThrow(/needs a domain/)
    expect(() => est.fit(transferData(small.x, small.y ?? [], [0, 0, 0, 0, 0, 0, 2, 1, 1, 1]))).toThrow(/not 0 or 1/)
    expect(() => est.fit(transferData(small.x, small.y ?? [], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))).toThrow(
      /source rows and target rows/,
    )
    expect(() => est.fit({ ...small, weights: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1] })).toThrow(/sample weights/)
    expect(() => trAdaBoostClassifier({ estimator: stump, rounds: 2, targetShare: 1 }).fit(small)).toThrow(
      /targetShare/,
    )
  })
})
