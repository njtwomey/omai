import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { arange, reshape, type Tensor, tensor, toFlat } from '../tensor/index.ts'
import { mergeModels, slerp, taskVector } from './merging.ts'

const vec = (values: readonly number[]): Tensor => tensor([...values])
const near = (got: readonly number[], want: readonly number[], digits = 12): void => {
  expect(got.length).toBe(want.length)
  for (const [i, g] of got.entries()) expect(g, `entry ${i}`).toBeCloseTo(want[i] as number, digits)
}
/** A deterministic vector with repeated magnitudes (rounded to halves) so that the trim has ties to break. */
const pseudo = (n: number, seed: number, scale = 1): number[] =>
  toFlat(arange(n)).map((i) => (Math.round(Math.sin(1.3 * i + 2.1 * seed) * 6) / 2) * scale)

describe('taskVector', () => {
  it('subtracts leaf by leaf', () => {
    near(toFlat(taskVector(vec([1, 2, 3]), vec([2, 2, 5]))), [1, 0, 2])
    const tree = taskVector({ w: vec([1, 1]), b: vec([0]) }, { w: vec([3, 0]), b: vec([5]) })
    near(toFlat(tree.w), [2, -1])
    near(toFlat(tree.b), [5])
  })
})

describe('average', () => {
  const [a, b, c] = [vec([1, 2, 3]), vec([3, 4, 7]), vec([5, 0, 2])]

  it('is the mean, with or without a base, and the weighted mean with weights', () => {
    near(toFlat(mergeModels(null, [a, b, c], { method: 'average' }).merged), [3, 2, 4])
    near(toFlat(mergeModels(vec([9, 9, 9]), [a, b, c], { method: 'average' }).merged), [3, 2, 4])
    near(toFlat(mergeModels(null, [a, b, c], { method: 'average', weights: [1, 1, 2] }).merged), [3.5, 1.5, 3.5])
  })

  it('keeps the structure and shapes of a parameter tree', () => {
    const one = { w: reshape(vec([1, 2, 3, 4]), [2, 2]), b: vec([1]) }
    const two = { w: reshape(vec([3, 2, 1, 0]), [2, 2]), b: vec([5]) }
    const merged = mergeModels(null, [one, two], { method: 'average' }).merged
    expect(merged.w.shape).toEqual([2, 2])
    near(toFlat(merged.w), [2, 2, 2, 2])
    near(toFlat(merged.b), [3])
  })
})

describe('task arithmetic', () => {
  const base = vec([0, 1, 2, 3])
  const a = vec([1, 3, 2, 3])
  const b = vec([0, 2, 6, 1])

  it('adds lambda times the summed task vectors to the base', () => {
    // tau_a = [1, 2, 0, 0], tau_b = [0, 1, 4, -2]
    near(toFlat(mergeModels(base, [a, b], { method: 'task-arithmetic' }).merged), [1, 4, 6, 1])
    near(toFlat(mergeModels(base, [a, b], { method: 'task-arithmetic', lambda: 0.5 }).merged), [0.5, 2.5, 4, 2])
    near(toFlat(mergeModels(base, [a, b], { method: 'task-arithmetic', weights: [2, 0] }).merged), [2, 5, 2, 3])
  })

  it('is the average of two models at lambda 1/2, and negates a task at lambda -1', () => {
    const average = toFlat(mergeModels(null, [a, b], { method: 'average' }).merged)
    near(toFlat(mergeModels(base, [a, b], { method: 'task-arithmetic', lambda: 0.5 }).merged), average)
    near(toFlat(mergeModels(base, [a], { method: 'task-arithmetic', lambda: -1 }).merged), [-1, -1, 2, 3])
  })

  it('needs a base', () => {
    expect(() => mergeModels(null, [a, b], { method: 'task-arithmetic' })).toThrow(/base model is required/)
  })
})

/** TIES written out by loops, as the definition reads: trim by magnitude (ties by position), elect, disjoint mean. */
function tiesOracle(base: number[], models: number[][], density: number, lambda: number) {
  const d = base.length
  const kept = Math.max(0, Math.min(d, Math.round(density * d)))
  const taus = models.map((m) => m.map((v, i) => v - (base[i] as number)))
  const trimmed = taus.map((tau) => {
    const order = tau.map((v, i) => ({ v: Math.abs(v), i })).sort((x, y) => y.v - x.v || x.i - y.i)
    const keep = new Set(order.slice(0, kept).map((o) => o.i))
    return tau.map((v, i) => (keep.has(i) ? v : 0))
  })
  const elected: number[] = []
  const agreeing: number[] = []
  const merged: number[] = []
  let conflicts = 0
  for (let i = 0; i < d; i++) {
    const column = trimmed.map((tau) => tau[i] as number).filter((v) => v !== 0)
    const total = column.reduce((s, v) => s + v, 0)
    elected.push(Math.sign(total))
    if (column.some((v) => v > 0) && column.some((v) => v < 0)) conflicts++
    const agree = column.filter((v) => Math.sign(v) === Math.sign(total))
    agreeing.push(agree.length)
    merged.push(agree.length > 0 ? agree.reduce((s, v) => s + v, 0) / agree.length : 0)
  }
  return { trimmed, elected, agreeing, conflicts, model: base.map((b, i) => b + lambda * (merged[i] as number)) }
}

describe('TIES', () => {
  it('trims, elects and averages the agreeing entries (a hand example)', () => {
    const base = vec([0, 0, 0, 0])
    const out = mergeModels(base, [vec([3, -1, 0.5, 0]), vec([-1, 2, 0.5, 0])], { method: 'ties', density: 0.5 })
    near(toFlat(out.merged), [3, 2, 0, 0])
    near(toFlat(out.trace?.elected as Tensor), [1, 1, 0, 0])
    near(toFlat(out.trace?.agreeing as Tensor), [1, 1, 0, 0])
    expect(out.trace?.conflicts).toBe(2)
    near(toFlat(out.trace?.trimmed[0] as Tensor), [3, -1, 0, 0])
    near(toFlat(out.trace?.trimmed[1] as Tensor), [-1, 2, 0, 0])
    near(toFlat(out.trace?.taskVectors[1] as Tensor), [-1, 2, 0.5, 0])
  })

  it('lets the larger total sign win a conflict and ignores the entries against it', () => {
    const out = mergeModels(vec([0]), [vec([3]), vec([-1]), vec([2])], { method: 'ties', density: 1 })
    // Positive 3 and 2 against -1: the sign is +, and the mean of 3 and 2 is 2.5.
    near(toFlat(out.merged), [2.5])
    near(toFlat(out.trace?.agreeing as Tensor), [2])
    // Equal and opposite entries cancel: no sign is elected and nothing is added.
    near(toFlat(mergeModels(vec([5]), [vec([6]), vec([4])], { method: 'ties', density: 1 }).merged), [5])
  })

  it('agrees with the loop definition for several densities and scales, magnitude ties included', () => {
    const base = pseudo(30, 0)
    const models = [1, 2, 3].map((m) => pseudo(30, m, 1 + m * 0.5))
    for (const [density, lambda] of [
      [0.2, 1],
      [0.5, 0.7],
      [0.35, 1.5],
      [1, 1],
    ] as const) {
      const out = mergeModels(vec(base), models.map(vec), { method: 'ties', density, lambda })
      const want = tiesOracle(base, models, density, lambda)
      near(toFlat(out.merged), want.model)
      near(toFlat(out.trace?.elected as Tensor), want.elected)
      near(toFlat(out.trace?.agreeing as Tensor), want.agreeing)
      expect(out.trace?.conflicts).toBe(want.conflicts)
      for (const [m, row] of want.trimmed.entries()) near(toFlat(out.trace?.trimmed[m] as Tensor), row)
    }
  })

  it('is task arithmetic at lambda / M when nothing is trimmed and no signs conflict', () => {
    const base = vec([1, 1, 1])
    const models = [vec([2, 3, 1]), vec([4, 2, 1]), vec([3, 5, 1])]
    const ties = toFlat(mergeModels(base, models, { method: 'ties', density: 1, lambda: 1 }).merged)
    const arithmetic = toFlat(mergeModels(base, models, { method: 'task-arithmetic', lambda: 1 / 3 }).merged)
    near(ties, arithmetic)
  })

  it('trims a tree across all its parameters together: the merge of the tree is the merge of its flat vector', () => {
    const baseFlat = pseudo(12, 0)
    const modelsFlat = [1, 2].map((m) => pseudo(12, m, 1 + m))
    const split = (v: number[]) => ({ w: reshape(vec(v.slice(0, 8)), [2, 4]), b: vec(v.slice(8)) })
    const tree = mergeModels(split(baseFlat), modelsFlat.map(split), { method: 'ties', density: 0.4 }).merged
    const flat = mergeModels(vec(baseFlat), modelsFlat.map(vec), { method: 'ties', density: 0.4 }).merged
    expect(tree.w.shape).toEqual([2, 4])
    near([...toFlat(tree.w), ...toFlat(tree.b)], toFlat(flat))
  })

  it('rejects a density outside (0, 1]', () => {
    for (const density of [0, 1.5, Number.NaN]) {
      expect(() => mergeModels(vec([0]), [vec([1])], { method: 'ties', density })).toThrow(/density/)
    }
  })
})

describe('DARE', () => {
  const base = vec([0, 0, 0, 0, 0, 0])
  const models = [vec([1, 2, 3, 4, 5, 6]), vec([6, 5, 4, 3, 2, 1])]

  it('is task arithmetic at density 1', () => {
    const dare = mergeModels(base, models, { method: 'dare', density: 1, key: key(3) }).merged
    near(toFlat(dare), toFlat(mergeModels(base, models, { method: 'task-arithmetic' }).merged))
  })

  it('keeps entries at tau / density and drops the rest, the same for the same key', () => {
    const run = (k: number) => mergeModels(base, models, { method: 'dare', density: 0.5, key: key(k) })
    const first = run(5)
    for (const m of [0, 1]) {
      const tau = toFlat(first.trace?.taskVectors[m] as Tensor)
      const kept = toFlat(first.trace?.trimmed[m] as Tensor)
      for (const [i, v] of kept.entries()) expect(v === 0 || Math.abs(v - 2 * (tau[i] as number)) < 1e-12).toBe(true)
    }
    near(toFlat(run(5).merged), toFlat(first.merged))
  })

  it('keeps about the density fraction of a large task vector and its sum in expectation', () => {
    const n = 4000
    const big = mergeModels(vec(toFlat(arange(n)).map(() => 0)), [vec(toFlat(arange(n)).map(() => 1))], {
      method: 'dare',
      density: 0.5,
      key: key(11),
    })
    const merged = toFlat(big.merged)
    const keptCount = merged.filter((v) => v !== 0).length
    expect(Math.abs(keptCount / n - 0.5)).toBeLessThan(0.05)
    const mean = merged.reduce((s, v) => s + v, 0) / n
    expect(Math.abs(mean - 1)).toBeLessThan(0.1)
  })

  it('differs between keys and needs one', () => {
    const wide = vec(toFlat(arange(64)).map((i) => i + 1))
    const zero = vec(toFlat(arange(64)).map(() => 0))
    const one = toFlat(mergeModels(zero, [wide], { method: 'dare', density: 0.5, key: key(1) }).merged)
    const two = toFlat(mergeModels(zero, [wide], { method: 'dare', density: 0.5, key: key(2) }).merged)
    expect(one.some((v, i) => v !== two[i])).toBe(true)
    expect(() => mergeModels(base, models, { method: 'dare' })).toThrow(/key is required/)
  })
})

describe('slerp', () => {
  it('is the point on the arc, with the endpoints at t = 0 and 1', () => {
    const theta = 1.2
    const a = vec([1, 0])
    const b = vec([Math.cos(theta), Math.sin(theta)])
    near(toFlat(slerp(0.25, a, b)), [Math.cos(0.25 * theta), Math.sin(0.25 * theta)])
    near(toFlat(slerp(0, a, b)), [1, 0])
    near(toFlat(slerp(1, a, b)), toFlat(b))
    const mid = toFlat(slerp(0.5, vec([1, 0]), vec([0, 1])))
    near(mid, [Math.SQRT1_2, Math.SQRT1_2])
  })

  it('keeps the length of two vectors of equal length', () => {
    const a = vec(pseudo(10, 1))
    const scale = Math.hypot(...toFlat(a))
    const raw = pseudo(10, 4)
    const b = vec(raw.map((v) => (v * scale) / Math.hypot(...raw)))
    for (const t of [0.1, 0.5, 0.9]) expect(Math.hypot(...toFlat(slerp(t, a, b)))).toBeCloseTo(scale, 10)
  })

  it('falls back to linear interpolation for parallel and zero vectors', () => {
    near(toFlat(slerp(0.25, vec([1, 2]), vec([2, 4]))), [1.25, 2.5])
    near(toFlat(slerp(0.5, vec([0, 0]), vec([2, 4]))), [1, 2])
  })

  it('interpolates each tensor of a tree separately, which is not the angle of the joined vector', () => {
    const one = { x: vec([1, 0]), y: vec([1, 0]) }
    const two = { x: vec([0, 1]), y: vec([1, 0]) }
    const merged = mergeModels(null, [one, two], { method: 'slerp', t: 0.5 }).merged
    near(toFlat(merged.x), [Math.SQRT1_2, Math.SQRT1_2])
    near(toFlat(merged.y), [1, 0])
    // Joined, the vectors sit at 60 degrees (cos = 1/2), and the midpoint is (a + b) / (2 cos 30 degrees).
    const joined = toFlat(slerp(0.5, vec([1, 0, 1, 0]), vec([0, 1, 1, 0])))
    near(joined, [1 / Math.sqrt(3), 1 / Math.sqrt(3), 2 / Math.sqrt(3), 0])
  })

  it('merges exactly two models and rejects different shapes', () => {
    expect(() => mergeModels(null, [vec([1]), vec([2]), vec([3])], { method: 'slerp' })).toThrow(/exactly two/)
    expect(() => slerp(0.5, vec([1, 2]), vec([1, 2, 3]))).toThrow(/differ/)
  })
})

describe('Fisher', () => {
  it('is the curvature-weighted mean entry by entry (a hand example)', () => {
    const a = vec([0, 0])
    const b = vec([4, 8])
    const out = mergeModels(null, [a, b], { method: 'fisher', fishers: [vec([1, 3]), vec([3, 1])] })
    near(toFlat(out.merged), [3, 2])
  })

  it('is the minimiser of the quadratic penalties: the curvature-weighted residuals sum to zero', () => {
    const models = [1, 2, 3].map((m) => vec(pseudo(8, m)))
    const fishers = [1, 2, 3].map((m) => vec(pseudo(8, m + 5).map((v) => Math.abs(v) + 0.5)))
    const merged = toFlat(mergeModels(null, models, { method: 'fisher', fishers }).merged)
    for (const i of [0, 1, 2, 3, 4, 5, 6, 7]) {
      const residual = models.reduce(
        (s, m, t) =>
          s + (toFlat(fishers[t] as Tensor)[i] as number) * ((merged[i] as number) - (toFlat(m)[i] as number)),
        0,
      )
      expect(Math.abs(residual)).toBeLessThan(1e-10)
    }
  })

  it('is the average for equal curvatures and where every curvature is zero', () => {
    const models = [vec([1, 2, 3]), vec([3, 6, 9])]
    near(
      toFlat(mergeModels(null, models, { method: 'fisher', fishers: [vec([2, 2, 2]), vec([2, 2, 2])] }).merged),
      [2, 4, 6],
    )
    near(
      toFlat(mergeModels(null, models, { method: 'fisher', fishers: [vec([0, 1, 0]), vec([0, 1, 0])] }).merged),
      [2, 4, 6],
    )
    // The weights scale the curvatures: all on the second model.
    near(
      toFlat(
        mergeModels(null, models, { method: 'fisher', fishers: [vec([1, 1, 1]), vec([1, 1, 1])], weights: [0, 1] })
          .merged,
      ),
      [3, 6, 9],
    )
  })

  it('needs one non-negative curvature per model', () => {
    const models = [vec([1]), vec([2])]
    expect(() => mergeModels(null, models, { method: 'fisher' })).toThrow(/one curvature per model/)
    expect(() => mergeModels(null, models, { method: 'fisher', fishers: [vec([1])] })).toThrow(
      /one curvature per model/,
    )
    expect(() => mergeModels(null, models, { method: 'fisher', fishers: [vec([1]), vec([-1])] })).toThrow(
      /not negative/,
    )
  })
})

describe('argument checks', () => {
  it('rejects an empty list, mismatched models, bad weights and an unknown method', () => {
    expect(() => mergeModels(null, [], { method: 'average' })).toThrow(/no models/)
    expect(() => mergeModels(null, [vec([1, 2]), vec([1])], { method: 'average' })).toThrow(
      /does not have the structure and shapes/,
    )
    expect(() => mergeModels(null, [{ a: vec([1]) }, { b: vec([1]) }], { method: 'average' })).toThrow(
      /structure and shapes/,
    )
    expect(() => mergeModels(null, [vec([1]), vec([2])], { method: 'average', weights: [1] })).toThrow(
      /weights must be 2/,
    )
    expect(() => mergeModels(null, [vec([1]), vec([2])], { method: 'average', weights: [1, -1] })).toThrow(
      /sum to zero/,
    )
    expect(() => mergeModels(vec([0]), [vec([1])], { method: 'soup' as never })).toThrow(/unknown method/)
  })
})
