import { describe, expect, it } from 'vitest'
import { key } from '../../random/index.ts'
import { add, arange, concat, div, exp, mul, reshape, sub, type Tensor, toFlat, zeros } from '../../tensor/index.ts'
import { type MaskFraction, maskedDecode, maskSchedule } from './masked.ts'

describe('maskSchedule', () => {
  it('rounds up the share still masked, as MaskGIT does', () => {
    expect(Array.from(toFlat(maskSchedule('linear', 10, 5)))).toEqual([8, 6, 4, 2, 0])
    // ceil(16 cos(pi t / 8)) for t = 1..3 is 14.78, 11.31 and 6.12.
    expect(Array.from(toFlat(maskSchedule('cosine', 16, 4)))).toEqual([15, 12, 7, 0])
    // 1 - r^2 gives 7.5 for the first round, which would not fall from 8 by one.
    expect(Array.from(toFlat(maskSchedule('square', 8, 4)))).toEqual([7, 6, 4, 0])
    expect(Array.from(toFlat(maskSchedule('cube', 8, 2)))).toEqual([7, 0])
  })

  it('takes a function of the decoded share', () => {
    expect(Array.from(toFlat(maskSchedule((r) => 1 - r, 10, 5)))).toEqual([8, 6, 4, 2, 0])
  })

  it('falls by at least one each round and ends at zero, whatever the schedule, length and number of rounds', () => {
    for (const schedule of ['cosine', 'linear', 'square', 'cube'] as MaskFraction[])
      for (const n of [1, 2, 5, 17])
        for (const rounds of [1, 2, 3, 6, 20]) {
          const m = Array.from(toFlat(maskSchedule(schedule, n, rounds)))
          const all = [n, ...m]
          expect(m.at(-1), `${String(schedule)} ${n} ${rounds}`).toBe(0)
          for (let i = 1; i < all.length; i++) {
            const drop = (all[i - 1] as number) - (all[i] as number)
            expect(drop, `${String(schedule)} ${n} ${rounds} round ${i}`).toBeGreaterThanOrEqual(rounds <= n ? 1 : 0)
          }
        }
  })

  it('with more rounds than positions, reveals nothing in some rounds but never rises', () => {
    expect(Array.from(toFlat(maskSchedule('linear', 3, 6)))).toEqual([3, 2, 2, 1, 1, 0])
  })

  it('refuses a non-positive length or number of rounds', () => {
    expect(() => maskSchedule('linear', 0, 3)).toThrow(/positive/)
    expect(() => maskSchedule('linear', 3, 0)).toThrow(/positive/)
  })
})

describe('maskedDecode', () => {
  const n = 8
  // Position i gives token 0 the unnormalised probability c_i = 0.1 (i + 1) and token 1 nothing: token 0 is drawn
  // with certainty and its confidence is c_i, rising with the position.
  const sure = (): Tensor => concat([reshape(mul(add(arange(n), 1), 0.1), [n, 1]), zeros([n, 1])], 1) as Tensor
  const ints = (t: Tensor): number[] => Array.from(toFlat(t))

  it('fixes the most confident masked positions first, as many as the schedule leaves', () => {
    // linear schedule, 3 rounds on 8 positions: 6, 3, 0 stay masked, so 2, 3 and 3 positions are fixed.
    expect(ints(maskSchedule('linear', n, 3) as Tensor)).toEqual([6, 3, 0])
    const out = maskedDecode(sure, { length: n, rounds: 3, schedule: 'linear', key: key(0) })
    expect(out.rounds).toHaveLength(4)
    expect(out.rounds.slice(1).map((r) => ints(r.fixed))).toEqual([
      [6, 7],
      [3, 4, 5],
      [0, 1, 2],
    ])
    expect(ints(out.tokens)).toEqual([0, 0, 0, 0, 0, 0, 0, 0])
  })

  it('reports the probability of each fixed token as its confidence', () => {
    const out = maskedDecode(sure, { length: n, rounds: 3, schedule: 'linear', key: key(0) })
    const [first] = out.rounds.slice(1)
    const c = ints(first?.confidence as Tensor)
    expect(c[0]).toBeCloseTo(0.7, 12)
    expect(c[1]).toBeCloseTo(0.8, 12)
    expect(c).toHaveLength(2)
    const all = out.rounds.slice(1).flatMap((r) => ints(r.confidence))
    expect(all.reduce((a, b) => a + b, 0)).toBeCloseTo(0.1 * 36, 12)
  })

  it('starts with every position masked, keeps fixed tokens and ends with none masked', () => {
    const out = maskedDecode(sure, { length: n, rounds: 3, schedule: 'linear', key: key(0), maskToken: 99 })
    expect(ints(out.rounds[0]?.tokens as Tensor)).toEqual([99, 99, 99, 99, 99, 99, 99, 99])
    const stillMasked = out.rounds.map((r) => ints(r.tokens).filter((v) => v === 99).length)
    expect(stillMasked).toEqual([8, 6, 3, 0])
  })

  it('gives the predictor the tokens so far and the mask of positions still to decide', () => {
    const seen: { masked: number[]; tokens: number[] }[] = []
    maskedDecode(
      (tokens, masked) => {
        seen.push({ masked: ints(masked as unknown as Tensor), tokens: ints(tokens as unknown as Tensor) })
        return sure()
      },
      { length: n, rounds: 3, schedule: 'linear', key: key(0) },
    )
    expect(seen.map((s) => s.masked.reduce((a, b) => a + b, 0))).toEqual([8, 6, 3])
    // After round 1 positions 6 and 7 are fixed to token 0 and the rest carry the mask token.
    expect(seen[1]?.tokens).toEqual([-1, -1, -1, -1, -1, -1, 0, 0])
    expect(seen[1]?.masked).toEqual([1, 1, 1, 1, 1, 1, 0, 0])
  })

  it('takes logits as well: the same draws and selection as the probabilities they come from', () => {
    // Rows (L_i, 0) as logits, and the softmax of the rows as probabilities: (p_i, 1 - p_i), p_i = sigmoid(L_i).
    const L = add(arange(n), 1)
    const logits = (): Tensor => concat([reshape(L, [n, 1]), zeros([n, 1])], 1) as Tensor
    const p = (): Tensor => div(exp(L), add(exp(L), 1)) as Tensor
    const probabilities = (): Tensor => concat([reshape(p(), [n, 1]), reshape(sub(1, p()), [n, 1])], 1) as Tensor
    const a = maskedDecode(logits, { length: n, rounds: 3, key: key(4), output: 'logits' })
    const b = maskedDecode(probabilities, { length: n, rounds: 3, key: key(4) })
    for (const [i, r] of a.rounds.entries()) {
      expect(ints(r.fixed)).toEqual(ints(b.rounds[i]?.fixed as Tensor))
      expect(ints(r.tokens)).toEqual(ints(b.rounds[i]?.tokens as Tensor))
    }
  })

  it('with random selection fixes disjoint random sets that cover the sequence, whatever the model says', () => {
    const sets = [0, 1, 2, 3, 4].map((s) =>
      maskedDecode(sure, { length: n, rounds: 3, schedule: 'linear', selection: 'random', key: key(s) }),
    )
    for (const out of sets) {
      const sizes = out.rounds.slice(1).map((r) => ints(r.fixed).length)
      expect(sizes).toEqual([2, 3, 3])
      expect(out.rounds.flatMap((r) => ints(r.fixed)).sort((x, y) => x - y)).toEqual([0, 1, 2, 3, 4, 5, 6, 7])
    }
    const firsts = new Set(sets.map((o) => ints(o.rounds[1]?.fixed as Tensor).join(',')))
    expect(firsts.size).toBeGreaterThan(1)
  })

  it('ranks by confidence alone at temperature 0, and with noise when the temperature is high', () => {
    const first = (s: number, temperature: number): string =>
      ints(
        maskedDecode(sure, { length: n, rounds: 3, schedule: 'linear', temperature, key: key(s) }).rounds[1]
          ?.fixed as Tensor,
      ).join(',')
    expect(new Set([0, 1, 2, 3].map((s) => first(s, 0)))).toEqual(new Set(['6,7']))
    expect(new Set([0, 1, 2, 3, 4, 5].map((s) => first(s, 50))).size).toBeGreaterThan(1)
  })

  it('the last round is exact whatever the temperature: it fixes everything that is left', () => {
    const out = maskedDecode(sure, { length: n, rounds: 4, temperature: 100, key: key(7) })
    expect(ints(out.tokens).every((v) => v === 0)).toBe(true)
    expect(ints(out.rounds.at(-1)?.fixed as Tensor).length + 0).toBeGreaterThan(0)
  })

  it('is deterministic in its key', () => {
    const a = maskedDecode(sure, { length: n, rounds: 3, selection: 'random', key: key(3) })
    const b = maskedDecode(sure, { length: n, rounds: 3, selection: 'random', key: key(3) })
    expect(a.rounds.map((r) => ints(r.fixed))).toEqual(b.rounds.map((r) => ints(r.fixed)))
  })

  it('one round fixes every position', () => {
    const out = maskedDecode(sure, { length: n, rounds: 1, key: key(0) })
    expect(ints(out.rounds[1]?.fixed as Tensor)).toEqual([0, 1, 2, 3, 4, 5, 6, 7])
  })

  it('refuses a length or a number of rounds that is not a count, and a prediction of the wrong shape', () => {
    expect(() => maskedDecode(sure, { length: 0, rounds: 2, key: key(0) })).toThrow(/positive integers/)
    expect(() => maskedDecode(sure, { length: n, rounds: 0, key: key(0) })).toThrow(/positive integers/)
    expect(() => maskedDecode(() => zeros([3, 2]), { length: n, rounds: 2, key: key(0) })).toThrow(
      /predict must return/,
    )
  })
})
