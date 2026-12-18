import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { key } from '../random/index.ts'
import { item, mean, softmax, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { decodeState, encodeState, runAlgorithm } from '../trace/index.ts'
import * as D from './index.ts'

describe('maskingSchedule', () => {
  it("runs from 0 to 1 with a derivative that matches finite differences and weight m' / m", () => {
    for (const kind of ['linear', 'cosine'] as const) {
      const m = D.maskingSchedule(kind)
      expect(m.rate(0)).toBe(0)
      expect(m.rate(1)).toBeCloseTo(1, 15)
      for (const t of [0.1, 0.4, 0.9]) {
        const h = 1e-6
        expect(m.derivative(t)).toBeCloseTo((m.rate(t + h) - m.rate(t - h)) / (2 * h), 7)
        expect(m.weight(t) * m.rate(t)).toBeCloseTo(m.derivative(t), 12)
      }
    }
    expect(D.maskingSchedule('linear').weight(0.25)).toBe(4)
  })

  it("has a weighted mass m(t) w(t) = m'(t) that integrates to one: the ELBO weights sum the whole sequence once", () => {
    const m = D.maskingSchedule('cosine')
    const n = 2000
    let total = 0
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) / n
      total += (m.rate(t) * m.weight(t)) / n
    }
    expect(total).toBeCloseTo(1, 6)
  })

  it('takes a custom schedule and refuses an unknown name', () => {
    const square = D.maskingSchedule({ rate: (t) => t * t, derivative: (t) => 2 * t })
    expect(square.weight(0.5)).toBe(4)
    expect(() => D.maskingSchedule('quartic' as never)).toThrow(/unknown/)
  })
})

describe('absorbingForward', () => {
  it('masks each token with probability m(t) and writes the mask id exactly there', () => {
    const tokens = tensor(Array.from({ length: 40 }, () => Array.from({ length: 100 }, (_, i) => i % 7)))
    for (const [kind, t] of [
      ['linear', 0.3],
      ['cosine', 0.5],
    ] as const) {
      const out = D.absorbingForward(tokens, t, key(1), { maskId: 99, schedule: kind })
      const share = item(mean(out.masked as never)) as number
      const p = D.maskingSchedule(kind).rate(t)
      expect(Math.abs(share - p)).toBeLessThan(4 * Math.sqrt((p * (1 - p)) / 4000))
      const kept = toFlat(out.tokens)
      const was = toFlat(tokens)
      const hidden = toFlat(out.masked)
      for (const [i, v] of kept.entries()) expect(v).toBe(hidden[i] === 1 ? 99 : was[i])
    }
  })

  it('takes one time per sequence: a row at t = 0 is untouched and a row at t = 1 is all mask', () => {
    const out = D.absorbingForward(
      [
        [1, 2, 3],
        [4, 5, 6],
      ],
      [0, 1],
      key(2),
      { maskId: 0 },
    )
    expect(toArray(out.tokens)).toEqual([
      [1, 2, 3],
      [0, 0, 0],
    ])
  })

  it('refuses a number of times that is not the number of sequences', () => {
    expect(() => D.absorbingForward([[1, 2]], [0.1, 0.2], key(0), { maskId: 0 })).toThrow(/one time per sequence/)
  })
})

describe('uniformForward', () => {
  it('keeps a token with probability 1 - m + m / V', () => {
    const tokens = tensor(Array.from({ length: 50 }, () => Array.from({ length: 100 }, () => 2)))
    const out = D.uniformForward(tokens, 0.6, key(3), { vocabulary: 4 })
    const same = toFlat(out.tokens).filter((v) => v === 2).length / 5000
    const p = 1 - 0.6 + 0.6 / 4
    expect(Math.abs(same - p)).toBeLessThan(4 * Math.sqrt((p * (1 - p)) / 5000))
  })
})

describe('maskedDiffusionLoss', () => {
  const rows: number[][] = [
    [0.5, -1, 2, 0],
    [1, 1, -2, 0.3],
    [0, 0, 0, 0],
  ]
  const logits = [rows]
  const sequence = [2, 0, 3]
  const tokens = [sequence]

  /** The cross-entropy of one position, written out. */
  const ce = (row: number[], target: number): number => {
    const z = Math.log(row.reduce((a, v) => a + Math.exp(v), 0))
    return z - (row[target] as number)
  }

  it("sums the cross-entropy of the masked positions only, times m' / m", () => {
    const loss = item(D.maskedDiffusionLoss(logits, tokens, [[true, false, true]], 0.25, 'linear')) as number
    expect(loss).toBeCloseTo(4 * (ce(rows[0] as number[], 2) + ce(rows[2] as number[], 3)), 12)
    expect(item(D.maskedDiffusionLoss(logits, tokens, [[false, false, false]], 0.25, 'linear'))).toBe(0)
  })

  it('has the gradient weight times (softmax - one-hot) on masked positions and none elsewhere', () => {
    const g = grad((z: Value) => D.maskedDiffusionLoss(z, tokens, [[true, false, true]], 0.5, 'linear'))(tensor(logits))
    const p = toArray(softmax(tensor(logits), -1)) as number[][][]
    const got = toArray(g) as number[][][]
    for (const l of [0, 2]) {
      for (let v = 0; v < 4; v++)
        expect(got[0]?.[l]?.[v]).toBeCloseTo(2 * ((p[0]?.[l]?.[v] as number) - (v === tokens[0]?.[l] ? 1 : 0)), 12)
    }
    expect(got[0]?.[1]).toEqual([0, 0, 0, 0])
  })

  it('reduces over sequences by mean, sum or not at all', () => {
    const two = [rows, rows]
    const each = toFlat(
      D.maskedDiffusionLoss(
        two,
        [sequence, sequence],
        [
          [true, true, true],
          [true, false, false],
        ],
        [0.5, 0.5],
        'cosine',
        { reduction: 'none' },
      ),
    )
    expect(each.length).toBe(2)
    expect(
      item(
        D.maskedDiffusionLoss(
          two,
          [sequence, sequence],
          [
            [true, true, true],
            [true, false, false],
          ],
          [0.5, 0.5],
          'cosine',
        ),
      ),
    ).toBeCloseTo(((each[0] ?? 0) + (each[1] ?? 0)) / 2, 12)
    expect(() =>
      D.maskedDiffusionLoss(
        two,
        [sequence, sequence],
        [
          [true, true, true],
          [true, false, false],
        ],
        [0.5],
        'cosine',
      ),
    ).toThrow(/times/)
  })

  it("has the negative log-likelihood of the model as its expectation over masks: m(t) w(t) = m'(t) integrates to 1", () => {
    // A model that ignores its context predicts each token from a fixed distribution: the loss at time t has expectation
    // m'(t) times the summed cross-entropy, so with the masks drawn it averages to that at a fixed t.
    const total = rows.reduce((a, r, l) => a + ce(r, sequence[l] as number), 0)
    const t = 0.4
    const draws = 3000
    const tiled = tensor(Array.from({ length: draws }, () => sequence))
    const { masked } = D.absorbingForward(tiled, t, key(5), { maskId: -1 })
    const batch = tensor(Array.from({ length: draws }, () => rows))
    const estimate = item(D.maskedDiffusionLoss(batch, tiled, masked, t, 'linear')) as number
    const exact = D.maskingSchedule('linear').derivative(t) * total
    expect(Math.abs(estimate - exact) / exact).toBeLessThan(0.06)
  })
})

describe('unmaskSampler', () => {
  const length = 6
  const truth = [3, 1, 4, 1, 5, 2]
  /** A model that is sure of the true token at every position: probabilities one-hot on the truth. */
  const oracle = () => tensor(truth.map((v) => Array.from({ length: 6 }, (_, k) => (k === v ? 1 : 0))))

  it('reveals the scheduled number of positions each round and ends with every position revealed once', () => {
    const sampler = D.unmaskSampler({ length, steps: 3, schedule: 'linear', predict: oracle })
    let state = sampler.init(key(0))
    const seen: number[] = []
    const run = runAlgorithm(sampler, { maxSteps: 10, seed: 1 })
    state = run.state
    for (let s = 1; s <= 3; s++) seen.push(toFlat(state.revealedAt).filter((v) => v === s).length)
    // The linear schedule leaves 4, 2 and 0 positions masked after three rounds of six.
    expect(seen).toEqual([2, 2, 2])
    expect(toFlat(state.masked).every((v) => v === 0)).toBe(true)
    expect(state.t).toBe(0)
  })

  it('returns the truth when the model is sure of it, in either order', () => {
    for (const order of ['random', 'confidence'] as const) {
      const run = runAlgorithm(D.unmaskSampler({ length, steps: 4, schedule: 'cosine', predict: oracle, order }), {
        maxSteps: 10,
        seed: 2,
      })
      expect(Array.from(toFlat(run.state.tokens))).toEqual(truth)
    }
  })

  it('reveals the most confident positions first in confidence order', () => {
    // Position i is predicted with probability 0.9 + 0.02 i on token i (the rest spread evenly): later positions are surer.
    const predict = () =>
      tensor(
        Array.from({ length: 5 }, (_, i) =>
          Array.from({ length: 5 }, (_, k) => (k === i ? 0.9 + 0.02 * i : (0.1 - 0.02 * i) / 4)),
        ),
      )
    const run = runAlgorithm(
      D.unmaskSampler({ length: 5, steps: 5, schedule: 'linear', predict, order: 'confidence' }),
      { maxSteps: 10, seed: 3 },
    )
    expect(Array.from(toFlat(run.state.revealedAt))).toEqual([5, 4, 3, 2, 1])
  })

  it('reveals positions uniformly at random in random order', () => {
    const counts = [0, 0, 0, 0]
    for (let seed = 0; seed < 300; seed++) {
      const sampler = D.unmaskSampler({
        length: 4,
        steps: 4,
        schedule: 'linear',
        predict: () => tensor(Array.from({ length: 4 }, () => [1, 0])),
      })
      const first = runAlgorithm(sampler, { maxSteps: 1, seed }).state
      const at = toFlat(first.revealedAt).indexOf(1)
      counts[at] = (counts[at] ?? 0) + 1
    }
    for (const c of counts) expect(c / 300).toBeGreaterThan(0.15)
    for (const c of counts) expect(c / 300).toBeLessThan(0.35)
  })

  it('serialises its state and logs the masked count on the tape', () => {
    const sampler = D.unmaskSampler({ length, steps: 3, schedule: 'linear', predict: oracle })
    const run = runAlgorithm(sampler, { maxSteps: 1, seed: 0 })
    const again = decodeState(sampler, encodeState(sampler, run.state) as never)
    expect(Array.from(toFlat(again?.tokens as Value))).toEqual(Array.from(toFlat(run.state.tokens)))
    expect(again?.step).toBe(1)
  })

  it('refuses a model whose output is not [length, V]', () => {
    const sampler = D.unmaskSampler({ length, steps: 2, schedule: 'linear', predict: () => tensor([[1, 0]]) })
    expect(() => runAlgorithm(sampler, { maxSteps: 1, seed: 0 })).toThrow(/predict must give/)
  })
})

describe('unmaskSampler with its own confidence and rounding', () => {
  const predict = () => tensor(Array.from({ length: 12 }, () => [0.5, 0.5]))

  it('reveals the positions scored highest, as many as the rounded schedule says', () => {
    const sampler = D.unmaskSampler({
      length: 12,
      steps: 6,
      schedule: 'cosine',
      predict,
      rounding: 'nearest',
      confidence: (_, position) => position,
    })
    const run = runAlgorithm(sampler, { maxSteps: 6, key: key(0) })
    // 1 1 2 2 3 3 positions a step, from the highest score down.
    expect(toFlat(run.state.revealedAt)).toEqual([6, 6, 6, 5, 5, 5, 4, 4, 3, 3, 2, 1])
    expect(sampler.config).toMatchObject({ order: 'confidence', rounding: 'nearest' })
  })

  it('refuses a confidence with the random order', () => {
    const bad = { length: 12, steps: 2, schedule: 'linear', predict, order: 'random', confidence: () => 0 } as const
    expect(() => D.unmaskSampler(bad)).toThrow(/confidence/)
  })
})
