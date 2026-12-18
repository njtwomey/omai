import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad } from '../autodiff/index.ts'
import { key, normal, randint } from '../random/index.ts'
import { item, type Tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import {
  classBalancedBatch,
  type MiningStrategy,
  minedTripletLoss,
  mineTriplets,
  proxyAnchor,
  proxyNca,
} from './metric-learning.ts'

const z = normal(key(0), [12, 3]) as Tensor
const rows = toArray(z) as number[][]
const labels = Array.from(toFlat(randint(key(1), [12], 0, 3)))
const unit = (v: readonly number[]): number[] => v.map((x) => x / Math.hypot(...v))
const dist = (a: number, b: number): number =>
  Math.hypot(...(rows[a] as number[]).map((x, j) => x - ((rows[b] as number[])[j] as number)))

/** The triplets as (anchor, positive, negative) rows, mined the slow way. */
function byHand(strategy: MiningStrategy): number[][] {
  const out: number[][] = []
  for (let a = 0; a < 12; a++) {
    const positives = labels.map((_, i) => i).filter((i) => i !== a && labels[i] === labels[a])
    const negatives = labels.map((_, i) => i).filter((i) => labels[i] !== labels[a])
    const nearest = (among: number[]) => among.reduce((b, i) => (dist(a, i) < dist(a, b) ? i : b))
    const farthest = (among: number[]) => among.reduce((b, i) => (dist(a, i) > dist(a, b) ? i : b))
    if (strategy === 'hard') {
      if (positives.length === 0 || negatives.length === 0) continue
      out.push([a, farthest(positives), nearest(negatives)])
      continue
    }
    for (const p of positives) {
      if (strategy === 'all') for (const n of negatives) out.push([a, p, n])
      else if (negatives.length > 0) {
        const beyond = negatives.filter((n) => dist(a, n) > dist(a, p))
        out.push([a, p, beyond.length > 0 ? nearest(beyond) : farthest(negatives)])
      }
    }
  }
  return out
}

describe('mineTriplets', () => {
  it.each(['all', 'hard', 'semiHard'] as const)('mines what a double loop mines: %s', (strategy) => {
    const mined = mineTriplets(z, labels, { strategy })
    const [a, p, n] = [toFlat(mined.anchor), toFlat(mined.positive), toFlat(mined.negative)]
    const found = Array.from(a, (v, i) => [v, p[i] as number, n[i] as number])
    expect(found).toEqual(byHand(strategy))
    expect(found.length).toBeGreaterThan(5)
  })

  it('finds nothing in a batch with one class', () => {
    expect(
      mineTriplets(
        z,
        labels.map(() => 0),
      ).anchor.shape,
    ).toEqual([0])
    expect(
      item(
        minedTripletLoss(
          z,
          labels.map(() => 0),
        ) as Tensor,
      ),
    ).toBe(0)
  })
})

describe('the proxy losses', () => {
  const proxies = normal(key(2), [3, 3]) as Tensor
  const units = rows.map(unit)
  const centres = (toArray(proxies) as number[][]).map(unit)
  const cosine = units.map((u) => centres.map((c) => u.reduce((s, x, j) => s + x * (c[j] as number), 0)))

  it('ProxyNCA is the cross-entropy of minus the scaled squared distances', () => {
    const expected =
      cosine.reduce((total, row, i) => {
        const logits = row.map((s) => -4 * (2 - 2 * s))
        return total + Math.log(logits.reduce((t, v) => t + Math.exp(v), 0)) - (logits[labels[i] as number] as number)
      }, 0) / 12
    expect(item(proxyNca(z, proxies, labels, { scale: 4 }) as Tensor)).toBeCloseTo(expected, 12)
  })

  it('Proxy-Anchor is the two sums of the paper', () => {
    const present = [0, 1, 2].filter((c) => labels.includes(c))
    let pull = 0
    let push = 0
    for (const c of [0, 1, 2]) {
      const inside = cosine.reduce((t, r, i) => t + (labels[i] === c ? Math.exp(-8 * ((r[c] as number) - 0.1)) : 0), 0)
      const outside = cosine.reduce((t, r, i) => t + (labels[i] !== c ? Math.exp(8 * ((r[c] as number) + 0.1)) : 0), 0)
      pull += Math.log1p(inside) / present.length
      push += Math.log1p(outside) / 3
    }
    expect(item(proxyAnchor(z, proxies, labels, { scale: 8 }) as Tensor)).toBeCloseTo(pull + push, 12)
  })

  it('have the gradients finite differences give, in the embeddings and the proxies', () => {
    const passes = (f: (...xs: Value[]) => Value, at: Tensor[]) => expect(checkPrimitive(f, at).failures).toEqual([])
    passes((a, b) => proxyNca(a, b as Value, labels), [z, proxies])
    passes((a, b) => proxyAnchor(a, b as Value, labels, { scale: 4 }), [z, proxies])
    passes((a) => minedTripletLoss(a, labels, { strategy: 'all', margin: 0.5 }), [z])
    expect(toFlat(grad((a: Value) => proxyAnchor(a, proxies, labels))(z) as Tensor).every(Number.isFinite)).toBe(true)
  })
})

describe('classBalancedBatch', () => {
  const many = Array.from({ length: 60 }, (_, i) => i % 6)

  it('draws the rows asked of each class, different ones, a new choice for a new key', () => {
    const batch = Array.from(toFlat(classBalancedBatch(many, { classes: 3, perClass: 5, key: key(3) })))
    expect(batch).toHaveLength(15)
    expect(new Set(batch).size).toBe(15)
    const chosen = batch.map((i) => many[i] as number)
    expect(new Set(chosen).size).toBe(3)
    for (let c = 0; c < 3; c++) expect(new Set(chosen.slice(5 * c, 5 * c + 5)).size).toBe(1)
    expect(Array.from(toFlat(classBalancedBatch(many, { classes: 3, perClass: 5, key: key(4) })))).not.toEqual(batch)
  })

  it('gives every class when asked for more, and repeats rows of a small one', () => {
    const batch = Array.from(toFlat(classBalancedBatch([0, 0, 0, 1], { classes: 9, perClass: 3, key: key(0) })))
    expect(batch.sort()).toEqual([0, 1, 2, 3, 3, 3])
  })
})
