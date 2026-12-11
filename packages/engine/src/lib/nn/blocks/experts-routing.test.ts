import { describe, expect, it } from 'vitest'
import { checkPrimitive } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  concat,
  item,
  matmul,
  sliceAxis,
  softmax,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../../tensor/index.ts'
import type { ModuleList } from '../module/containers.ts'
import type { Params } from '../module/module.ts'
import { hashRouting, hashTable, MixtureOfExperts, softMixtureRouting, switchRouting, topKRouting } from './experts.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const close = (a: Value, b: Value, digits = 10): void => {
  const [x, y] = [toFlat(a), toFlat(b)]
  expect(x.length).toBe(y.length)
  x.forEach((v, i) => {
    expect(v).toBeCloseTo(y[i] as number, digits)
  })
}

/** The definition of a capacity written out on plain arrays: each expert keeps the first (or best) `capacity` requesters. */
function reference(logits: number[][], k: number, capacity: number, priority: 'order' | 'score'): number[][] {
  const probs = logits.map((row) => {
    const m = Math.max(...row)
    const e = row.map((v) => Math.exp(v - m))
    const s = e.reduce((a, b) => a + b, 0)
    return e.map((v) => v / s)
  })
  const kept = logits.map((row) => row.map(() => 0))
  const experts = logits[0]?.length ?? 0
  const asked = probs.map((p) =>
    p
      .map((v, j) => [v, j] as const)
      .sort((a, b) => b[0] - a[0] || a[1] - b[1])
      .slice(0, k)
      .map(([, j]) => j),
  )
  for (let j = 0; j < experts; j++) {
    const tokens = asked.flatMap((js, i) => (js.includes(j) ? [i] : []))
    if (priority === 'score') tokens.sort((a, b) => (probs[b]?.[j] ?? 0) - (probs[a]?.[j] ?? 0) || a - b)
    for (const i of tokens.slice(0, capacity)) (kept[i] as number[])[j] = 1
  }
  return kept
}

describe('top-k routing with a capacity', () => {
  it('keeps the first requesters in token order, or the highest router probabilities', () => {
    const logits = [
      [1, 0],
      [3, 0],
      [2, 0],
      [0, 1],
    ]
    expect(toArray(topKRouting(logits, 1, { capacity: 2 }).dispatch)).toEqual([
      [1, 0],
      [1, 0],
      [0, 0],
      [0, 1],
    ])
    expect(toArray(topKRouting(logits, 1, { capacity: 2, priority: 'score' }).dispatch)).toEqual([
      [0, 0],
      [1, 0],
      [1, 0],
      [0, 1],
    ])
    // The requests are the same either way: token 3 asked for expert 1, the other three for expert 0.
    const r = topKRouting(logits, 1, { capacity: 2 })
    expect(toArray(r.requested)).toEqual([
      [1, 0],
      [1, 0],
      [1, 0],
      [0, 1],
    ])
  })

  it('equals the definition on random logits for both priorities and several capacities', () => {
    const logits = toArray(n(0, [12, 4])) as number[][]
    for (const priority of ['order', 'score'] as const)
      for (const [k, capacity] of [
        [1, 2],
        [2, 3],
        [2, 6],
        [3, 1],
        [2, 0],
      ] as const) {
        const got = topKRouting(logits, k, { capacity, priority })
        expect(toArray(got.dispatch)).toEqual(reference(logits, k, capacity, priority))
        // No expert is over capacity, and what was asked for does not depend on the cap.
        for (const load of toFlat(sum(got.dispatch, 0))) expect(load).toBeLessThanOrEqual(capacity)
        expect(toArray(got.requested)).toEqual(toArray(topKRouting(logits, k).dispatch))
      }
  })

  it('zeroes a dropped pair and leaves the others their weights, so a row can sum to less than one', () => {
    const logits = [
      [3, 2, 0],
      [3, 2, 0],
      [0, 1, 3],
    ]
    const open = topKRouting(logits, 2)
    const full = topKRouting(logits, 2, { capacity: 1 })
    const w = toArray(full.weights) as number[][]
    const w0 = toArray(open.weights) as number[][]
    // Token 0 keeps experts 0 and 1; token 1 is dropped from both (they are full); token 2 asked for 1 and 2.
    expect(w[0]).toEqual(w0[0])
    expect(w[1]).toEqual([0, 0, 0])
    expect((w[2] as number[])[1]).toBe(0)
    expect((w[2] as number[])[2]).toBeCloseTo((w0[2] as number[])[2] as number, 12)
    expect(w[2]?.reduce((a, b) => a + b, 0)).toBeLessThan(1)
    // A capacity that is never reached changes nothing.
    const roomy = topKRouting(logits, 2, { capacity: 3 })
    close(roomy.weights, open.weights, 14)
    expect(toArray(roomy.dispatch)).toEqual(toArray(open.dispatch))
  })

  it('agrees with switch routing at k = 1 on which tokens are kept, and refuses a bad capacity', () => {
    const logits = n(1, [10, 3])
    const cap = 4
    const a = topKRouting(logits, 1, { capacity: cap })
    expect(toArray(a.dispatch)).toEqual(toArray(switchRouting(logits, (cap * 3) / 10).dispatch))
    expect(() => topKRouting(logits, 1, { capacity: -1 })).toThrow(/capacity/)
    expect(() => topKRouting(logits, 1, { capacity: 1.5 })).toThrow(/capacity/)
  })
})

describe('soft mixture routing', () => {
  it('has dispatch weights that sum to one over the tokens of each slot and combine weights that sum to one over the slots of each token', () => {
    const soft = softMixtureRouting(n(2, [5, 6]), 2)
    expect(soft.numExperts).toBe(3)
    for (const s of toFlat(sum(soft.dispatch, 0))) expect(s).toBeCloseTo(1, 12)
    for (const s of toFlat(sum(soft.combine, -1))) expect(s).toBeCloseTo(1, 12)
    close(soft.dispatch, softmax(n(2, [5, 6]), 0), 14)
    expect(() => softMixtureRouting(n(2, [5, 6]), 4)).toThrow(/do not divide/)
  })

  it('has the output C f(D^T X) with slot j run by expert floor(j / p)', () => {
    const moe = new MixtureOfExperts(4, 3, { routing: 'soft', slotsPerExpert: 2, hidden: 6, gated: false, key: key(1) })
    const x = n(3, [5, 4])
    const r = moe.forward(x)
    const gate = (moe.params['gate'] as Params)['weight'] as Value
    const logits = matmul(x, transpose(gate))
    const slots = matmul(transpose(softmax(logits, 0)), x)
    const experts = moe.part<ModuleList>('experts').modules
    const processed = experts.map((e, j) => e.forward(sliceAxis(slots, 0, 2 * j, 2 * j + 2)))
    close(r.output, matmul(softmax(logits, -1), concat(processed, 0)), 12)
    expect(r.load).toEqual([2, 2, 2])
    // The weight a token puts on an expert's slots sums to one over the experts.
    for (const s of toFlat(sum(r.routing.weights, -1))) expect(s).toBeCloseTo(1, 12)
    expect(r.soft?.slotsPerExpert).toBe(2)
  })

  it('gives every token the same output with one expert and one slot, and passes the gradient check', () => {
    const one = new MixtureOfExperts(4, 1, { routing: 'soft', hidden: 4, gated: false, key: key(2) })
    const out = toArray(one.forward(n(4, [3, 4])).output) as number[][]
    expect(out[1]).toEqual(out[0])
    const moe = new MixtureOfExperts(2, 2, { routing: 'soft', slotsPerExpert: 2, hidden: 3, key: key(5) })
    expect(checkPrimitive((x) => moe.apply(moe.params, x).output, [n(6, [3, 2])], { rtol: 1e-5 }).failures).toEqual([])
  })
})

describe('hash routing', () => {
  it('sends each token id to the expert its table row names, with probability one', () => {
    const r = hashRouting([1, 0, 1, 3], [1, 0, 1, 0], 2)
    expect(toArray(r.dispatch)).toEqual([
      [1, 0],
      [0, 1],
      [1, 0],
      [1, 0],
    ])
    expect(toArray(r.weights)).toEqual(toArray(r.dispatch))
    expect(toArray(r.probs)).toEqual(toArray(r.dispatch))
    expect(() => hashRouting([9], [0, 1], 2)).toThrow(/outside the table/)
    expect(() => hashRouting([0], [5, 1], 2)).toThrow(/not an expert/)
  })

  it('keeps the first tokens that hash to an expert when it has a capacity', () => {
    const r = hashRouting([0, 0, 0, 1], [0, 1], 2, { capacity: 2 })
    expect(toArray(r.dispatch)).toEqual([
      [1, 0],
      [1, 0],
      [0, 0],
      [0, 1],
    ])
    expect(toArray(r.requested)).toEqual([
      [1, 0],
      [1, 0],
      [1, 0],
      [0, 1],
    ])
  })

  it('builds a balanced table by decreasing frequency into the lightest expert', () => {
    // Order 0 (10), 2 (7), 3 (7), 4 (3), 5 (2), 1 (1): loads 10|0, 10|7, 10|14, 13|14, 15|14, 15|15.
    expect(toFlat(hashTable(6, 2, { kind: 'balanced', counts: [10, 1, 7, 7, 3, 2] }))).toEqual([0, 1, 1, 1, 0, 0])
    expect(() => hashTable(3, 2, { kind: 'balanced', counts: [1, 2] })).toThrow(/counts/)
  })

  it('builds a random table from a key: in range, repeatable, covering every expert', () => {
    const a = toFlat(hashTable(200, 4, { kind: 'random', key: key(1) }))
    expect(a).toEqual(toFlat(hashTable(200, 4, { kind: 'random', key: key(1) })))
    expect(a).not.toEqual(toFlat(hashTable(200, 4, { kind: 'random', key: key(2) })))
    expect(new Set(a)).toEqual(new Set([0, 1, 2, 3]))
  })

  it('runs as a layer: row t is the output of the expert the table gives its id, and no router exists', () => {
    const table = hashTable(6, 2, { kind: 'balanced', counts: [10, 1, 7, 7, 3, 2] })
    const moe = new MixtureOfExperts(4, 2, { routing: 'hash', hashTable: table, hidden: 6, gated: false, key: key(1) })
    const x = n(7, [5, 4])
    const ids = [0, 3, 5, 1, 2]
    const r = moe.forward({ x, ids })
    const experts = moe.part<ModuleList>('experts').modules
    const owner = toFlat(table)
    const rows = ids.map((id, t) => toFlat(experts[owner[id] as number]?.forward(sliceAxis(x, 0, t, t + 1)) as Value))
    close(r.output, tensor(rows), 12)
    expect(Object.keys(moe.stateDict()).some((name) => name.startsWith('gate'))).toBe(false)
    expect(item(r.zLoss)).toBe(0)
    expect(() => moe.forward(x)).toThrow(/needs the token ids/)
    expect(() => new MixtureOfExperts(4, 2, { routing: 'hash' })).toThrow(/hashTable/)
  })
})

describe('the layer with capacity and shared experts', () => {
  it('passes dropped tokens by: their rows are zero and the load respects the capacity', () => {
    const moe = new MixtureOfExperts(4, 2, { k: 1, capacity: 1, hidden: 6, gated: false, key: key(1) })
    moe.setParams({
      ...moe.params,
      gate: {
        weight: tensor([
          [5, 5, 5, 5],
          [0, 0, 0, 0],
        ]),
      },
    })
    const x = tensor([
      [1, 1, 1, 1],
      [2, 1, 1, 1],
      [1, 2, 1, 1],
      [1, 1, 2, 1],
    ])
    const r = moe.forward(x)
    expect(r.load).toEqual([1, 0])
    expect(toFlat(sum(r.routing.requested, 0))).toEqual([4, 0])
    const rows = toArray(r.output) as number[][]
    expect(rows[0]?.some((v) => v !== 0)).toBe(true)
    for (const row of rows.slice(1)) expect(row).toEqual([0, 0, 0, 0])
  })

  it('adds the always-on experts to the routed output and leaves the routed experts as they were', () => {
    const base = new MixtureOfExperts(4, 3, { k: 2, hidden: 6, gated: false, key: key(1) })
    const shared = new MixtureOfExperts(4, 3, { k: 2, hidden: 6, gated: false, sharedExperts: 2, key: key(1) })
    const [a, b] = [base.stateDict(), shared.stateDict()]
    for (const name of Object.keys(a).filter((s) => s.startsWith('experts.')))
      close(a[name] as Value, b[name] as Value, 14)
    const perExpert = base.part<ModuleList>('experts').modules[0]?.parameterCount() ?? 0
    expect(shared.parameterCount() - base.parameterCount()).toBe(2 * perExpert)
    const x = n(8, [5, 4])
    const extra = shared.part<ModuleList>('shared').modules.map((e) => e.forward(x))
    close(sub(shared.forward(x).output, base.forward(x).output), add(extra[0] as Value, extra[1] as Value), 12)
  })
})
