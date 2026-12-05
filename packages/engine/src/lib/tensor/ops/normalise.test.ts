import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, jvp, taylorCoefficients, vmap } from '../../autodiff/index.ts'
import { key, normal, uniform } from '../../random/index.ts'
import type { NormLayout, NormSpec } from '../backend.ts'
import {
  add,
  cast,
  div,
  mean,
  mul,
  normaliseFixedLanes,
  normaliseLanes,
  reshape,
  sliceAxis,
  sqrt,
  sub,
  sum,
  toFlat,
  type Value,
  variance,
  zeros,
} from '../index.ts'

// The normalisation primitives against the chain of public operations that batch, layer, RMS, group and instance normalisation
// were made of (mean, variance, sub, sqrt, div, then the scale and shift): the forward value is that chain to the bit, the
// gradient of the scale and the shift too, and the gradient of the input is its closed form, within the last bits of the
// chain's (checked below at 1e-14 of the largest entry; measured 3e-16). The derivative rules are checked at the second
// order and under vmap. The chain is the reference: the layers' values against PyTorch are in the golden tests of nn.

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const bits = (v: Value): number[] => Array.from(toFlat(v))
const example = (v: Value, i: number): Value => reshape(sliceAxis(v, 0, i, i + 1), v.shape.slice(1))

/** The four-axis view of a layout. */
function chainView(layout: NormLayout): { shape: number[]; axes: number[]; affine: number[] } {
  if (layout.kind === 'rows') {
    const blocks = layout.n / layout.chunk
    return {
      shape: [layout.rows / layout.rps, layout.rps, blocks, layout.chunk],
      axes: [2, 3],
      affine: [1, layout.rps, blocks, 1],
    }
  }
  return {
    shape: [layout.groups, layout.outer, layout.channels, layout.inner],
    axes: [1, 3],
    affine: [1, 1, layout.channels, 1],
  }
}

/** The chain of operations that `normaliseLanes` replaces. */
function chain(
  x: Value,
  spec: NormSpec,
  weight?: Value,
  bias?: Value,
): { y: Value; mean: Value | null; variance: Value } {
  const view = chainView(spec.layout)
  const x4 = reshape(x, view.shape)
  const m = spec.center ? mean(x4, view.axes, true) : null
  const v = spec.center ? variance(x4, view.axes, { keepDims: true }) : mean(mul(x4, x4), view.axes, true)
  let y = div(m === null ? x4 : sub(x4, m), sqrt(add(v, spec.eps)))
  if (weight !== undefined) y = mul(y, reshape(weight, view.affine))
  if (bias !== undefined) y = add(y, reshape(bias, view.affine))
  return { y: reshape(y, x.shape), mean: m, variance: v }
}

const rows = (r: number, len: number, rps = 1, chunk = 1): NormLayout => ({ kind: 'rows', rows: r, n: len, rps, chunk })
const channels = (groups: number, outer: number, c: number, inner: number): NormLayout => ({
  kind: 'channels',
  groups,
  outer,
  channels: c,
  inner,
})

// One layout of each kind the layers use: layer and RMS normalisation (a lane is a row), group normalisation (the rows of a group
// of channels, a parameter for every chunk of the spatial size), instance normalisation (a lane is a channel of an example),
// batch normalisation (a lane is a channel over the batch and the spatial axes) and its form under vmap (groups).
const LAYOUTS: Record<string, { layout: NormLayout; shape: number[]; params: number }> = {
  layer: { layout: rows(6, 8), shape: [3, 2, 8], params: 8 },
  group: { layout: rows(2 * 2, 3 * 5, 2, 5), shape: [2, 6, 5], params: 6 },
  instance: { layout: rows(2 * 3, 7, 3, 7), shape: [2, 3, 7], params: 3 },
  batch: { layout: channels(1, 4, 3, 5), shape: [4, 3, 5], params: 3 },
  batchFlat: { layout: channels(1, 5, 4, 1), shape: [5, 4], params: 4 },
  batchGroups: { layout: channels(2, 3, 3, 2), shape: [2, 3, 3, 2], params: 3 },
}

const loss =
  (spec: NormSpec, cotangent: Value) =>
  (p: Value[]): Value =>
    sum(mul(normaliseLanes(p[0] as Value, spec, { weight: p[1] as Value, bias: p[2] as Value })[0] as Value, cotangent))

// Rows longer than a block of the blocked pairwise sum (128 terms: eight running sums, then halves split at a multiple of 8): the
// statistics of a row are the chain's `mean` and `variance` to the bit, and so is the gradient's two row sums.
describe('normaliseLanes over rows longer than a block of the pairwise sum', () => {
  for (const length of [9, 100, 129, 300, 1000]) {
    it(`rows of ${length}: the forward value and the gradient follow the chain`, () => {
      const layout = rows(4, length)
      const shape = [4, length]
      for (const center of [true, false]) {
        const spec: NormSpec = { layout, center, eps: 1e-5 }
        const x = n(60 + length, shape)
        const w = n(61, [length])
        const b = n(62, [length])
        const [y] = normaliseLanes(x, spec, { weight: w, bias: b })
        expect(bits(y as Value)).toEqual(bits(chain(x, spec, w, b).y))
        if (!center) continue
        const point = [x, w, b]
        const cotangent = n(63, shape)
        const fused = grad(loss(spec, cotangent))(point) as Value[]
        const chained = grad((p: Value[]) =>
          sum(mul(chain(p[0] as Value, spec, p[1] as Value, p[2] as Value).y, cotangent)),
        )(point) as Value[]
        expect(bits(fused[1] as Value)).toEqual(bits(chained[1] as Value))
        expect(bits(fused[2] as Value)).toEqual(bits(chained[2] as Value))
        const dx = bits(fused[0] as Value)
        const dxChain = bits(chained[0] as Value)
        const worst = Math.max(...dx.map((v, i) => Math.abs(v - (dxChain[i] as number))))
        expect(worst / Math.max(...dxChain.map(Math.abs))).toBeLessThan(1e-14)
        // The rule from operations (inside `jvp`) and the fused kernel take their row sums in the same order: the same bits.
        const traced = jvp(
          (p: Value[]) => grad(loss(spec, cotangent))(p) as Value[],
          point,
          point.map((v) => zeros(v.shape) as Value),
        ).out as Value[]
        for (let i = 0; i < point.length; i++) expect(bits(traced[i] as Value)).toEqual(bits(fused[i] as Value))
      }
    })
  }
})

describe('normaliseLanes: the forward value is the chain of operations, bit for bit', () => {
  for (const [name, { layout, shape, params }] of Object.entries(LAYOUTS)) {
    for (const center of layout.kind === 'rows' ? [true, false] : [true]) {
      it(`${name}${center ? '' : ' without centring'}, with and without a scale and a shift`, () => {
        const x = n(1, shape)
        const w = n(2, [params])
        const b = n(3, [params])
        const spec: NormSpec = { layout, center, eps: 1e-5 }
        for (const [weight, bias] of [
          [undefined, undefined],
          [w, undefined],
          [undefined, b],
          [w, b],
        ] as const) {
          const [y] = normaliseLanes(x, spec, { ...(weight ? { weight } : {}), ...(bias ? { bias } : {}) })
          expect(bits(y as Value)).toEqual(bits(chain(x, spec, weight, bias).y))
        }
      })
    }
  }

  it('returns the mean and the variance of each lane, equal to the chain', () => {
    for (const { layout, shape } of Object.values(LAYOUTS)) {
      const x = n(4, shape)
      const spec: NormSpec = { layout, center: true, eps: 1e-5 }
      const [, m, v] = normaliseLanes(x, spec, { stats: true }) as [Value, Value, Value]
      const reference = chain(x, spec)
      expect(bits(m)).toEqual(bits(reference.mean as Value))
      expect(bits(v)).toEqual(bits(reference.variance))
    }
  })

  it('keeps the special values of the chain: NaN and Infinity stay in their lane, a constant lane gives zeros', () => {
    const x = reshape(
      [
        [1, 2, 3, 4],
        [5, Number.NaN, 7, 8],
        [Number.POSITIVE_INFINITY, 1, 2, 3],
        [2, 2, 2, 2],
        [-0, 0, -0, 0],
      ],
      [5, 4],
    ) as Value
    const spec: NormSpec = { layout: rows(5, 4), center: true, eps: 1e-5 }
    const [y] = normaliseLanes(x, spec) as [Value]
    expect(bits(y)).toEqual(bits(chain(x, spec).y))
    expect(bits(y).slice(4, 8).every(Number.isNaN)).toBe(true)
    expect(bits(y).slice(12, 16)).toEqual([0, 0, 0, 0])
  })

  it('takes the chain for float32 and gives its values exactly', () => {
    const x32 = cast(n(5, [2, 4]), 'float32')
    const spec: NormSpec = { layout: rows(2, 4), center: true, eps: 1e-5 }
    const [y] = normaliseLanes(x32, spec) as [Value]
    expect(y.dtype).toBe('float32')
    expect(bits(y)).toEqual(bits(chain(x32, spec).y))
  })

  it('has no lanes to normalise in an empty batch, and says so for a layout that does not fit', () => {
    const spec: NormSpec = { layout: channels(1, 0, 3, 2), center: true, eps: 1e-5 }
    expect(normaliseLanes(zeros([0, 3, 2]) as Value, spec)[0]?.shape).toEqual([0, 3, 2])
    const flat: NormSpec = { layout: rows(2, 4), center: true, eps: 0 }
    expect(() => normaliseLanes(n(1, [3, 4]), flat)).toThrow()
    expect(() => normaliseLanes(n(1, [2, 4]), flat, { weight: n(2, [3]) })).toThrow()
    expect(() => normaliseLanes(n(1, [2, 4]), { ...flat, center: false }, { stats: true })).toThrow()
    expect(() => normaliseLanes(n(1, [2, 4]), { layout: rows(2, 4, 3), center: true, eps: 0 })).toThrow()
  })
})

describe('normaliseLanes: the derivatives', () => {
  for (const [name, { layout, shape, params }] of Object.entries(LAYOUTS)) {
    it(`${name}: checkPrimitive to the second order, under vmap, with a scale and a shift`, () => {
      for (const center of layout.kind === 'rows' ? [true, false] : [true]) {
        const spec: NormSpec = { layout, center, eps: 1e-3 }
        const f = (x: Value, w: Value, b: Value): Value => normaliseLanes(x, spec, { weight: w, bias: b })[0] as Value
        const inputs = [n(10, shape), n(11, [params]), n(12, [params])]
        expect(checkPrimitive(f, inputs, { order: 2, rtol: 1e-5, atol: 1e-7 }).failures).toEqual([])
      }
    })
  }

  it('a scale alone, a shift alone and neither', () => {
    const { layout, shape, params } = LAYOUTS['group'] as (typeof LAYOUTS)[string]
    const spec: NormSpec = { layout, center: true, eps: 1e-3 }
    const onlyWeight = (x: Value, w: Value): Value => normaliseLanes(x, spec, { weight: w })[0] as Value
    const onlyBias = (x: Value, b: Value): Value => normaliseLanes(x, spec, { bias: b })[0] as Value
    const bare = (x: Value): Value => normaliseLanes(x, spec)[0] as Value
    expect(checkPrimitive(onlyWeight, [n(1, shape), n(2, [params])], { order: 2 }).failures).toEqual([])
    expect(checkPrimitive(onlyBias, [n(1, shape), n(3, [params])], { order: 2 }).failures).toEqual([])
    expect(checkPrimitive(bare, [n(1, shape)], { order: 2 }).failures).toEqual([])
  })

  it('the gradient equals the chain of operations: the scale and shift to the bit, the input to the last bits', () => {
    for (const { layout, shape, params } of Object.values(LAYOUTS)) {
      const spec: NormSpec = { layout, center: true, eps: 1e-5 }
      const cotangent = n(20, shape)
      const point = [n(21, shape), n(22, [params]), n(23, [params])]
      const reference = (p: Value[]): Value =>
        sum(mul(chain(p[0] as Value, spec, p[1] as Value, p[2] as Value).y, cotangent))
      const fused = grad(loss(spec, cotangent))(point) as Value[]
      const chained = grad(reference)(point) as Value[]
      expect(bits(fused[1] as Value)).toEqual(bits(chained[1] as Value))
      expect(bits(fused[2] as Value)).toEqual(bits(chained[2] as Value))
      const dx = bits(fused[0] as Value)
      const dxChain = bits(chained[0] as Value)
      const scale = Math.max(...dxChain.map(Math.abs))
      const worst = Math.max(...dx.map((v, i) => Math.abs(v - (dxChain[i] as number))))
      expect(worst / scale).toBeLessThan(1e-14)
    }
  })

  it('a gradient taken under another transformation (from operations) equals the fused one to the bit', () => {
    for (const { layout, shape, params } of Object.values(LAYOUTS)) {
      const spec: NormSpec = { layout, center: true, eps: 1e-5 }
      const point = [n(31, shape), n(32, [params]), n(33, [params])]
      const f = loss(spec, n(30, shape))
      const fused = grad(f)(point) as Value[]
      // Inside `jvp` the values are traced, so the rule takes its closed form from operations.
      const traced = jvp(
        (p: Value[]) => grad(f)(p) as Value[],
        point,
        point.map((v) => zeros(v.shape) as Value),
      ).out as Value[]
      for (let i = 0; i < point.length; i++) expect(bits(traced[i] as Value)).toEqual(bits(fused[i] as Value))
    }
  })

  it('a gradient that does not need the input leaves it out', () => {
    const { layout, shape, params } = LAYOUTS['layer'] as (typeof LAYOUTS)[string]
    const spec: NormSpec = { layout, center: true, eps: 1e-5 }
    const x = n(40, shape)
    const cotangent = n(41, shape)
    const f = (p: { w: Value; b: Value }): Value =>
      sum(mul(normaliseLanes(x, spec, { weight: p.w, bias: p.b })[0] as Value, cotangent))
    const g = grad(f)({ w: n(42, [params]), b: n(43, [params]) })
    const full = grad(loss(spec, cotangent))([x, n(42, [params]), n(43, [params])]) as Value[]
    expect(bits(g.w)).toEqual(bits(full[1] as Value))
    expect(bits(g.b)).toEqual(bits(full[2] as Value))
  })

  it('a second derivative through the gradient (the Hessian of a normalised loss)', () => {
    const spec: NormSpec = { layout: channels(1, 4, 3, 2), center: true, eps: 1e-3 }
    const cotangent = n(50, [4, 3, 2])
    const inner = (v: Value): Value =>
      sum(
        mul(grad((u: Value) => sum(mul(normaliseLanes(u, spec)[0] as Value, cotangent)))(v) as Value, n(51, [4, 3, 2])),
      )
    expect(checkPrimitive(inner, [n(52, [4, 3, 2])], { rtol: 1e-5, atol: 1e-7 }).failures).toEqual([])
  })

  it('random layouts: the value is the chain and the gradient of the scale and shift is the chain', () => {
    const layouts = fc
      .record({
        samples: fc.integer({ min: 1, max: 3 }),
        rps: fc.integer({ min: 1, max: 3 }),
        blocks: fc.integer({ min: 1, max: 4 }),
        chunk: fc.integer({ min: 1, max: 5 }),
        seed: fc.integer({ min: 0, max: 1e6 }),
        center: fc.boolean(),
      })
      .map((r) => ({ ...r, layout: rows(r.samples * r.rps, r.blocks * r.chunk, r.rps, r.chunk) }))
    fc.assert(
      fc.property(layouts, (r) => {
        const spec: NormSpec = { layout: r.layout, center: r.center, eps: 1e-5 }
        const shape = [r.layout.kind === 'rows' ? r.layout.rows * r.layout.n : 0]
        const params = (r.rps * r.blocks) | 0
        const point = [n(r.seed, shape), n(r.seed + 1, [params]), n(r.seed + 2, [params])]
        const [y] = normaliseLanes(point[0] as Value, spec, { weight: point[1] as Value, bias: point[2] as Value })
        const reference = chain(point[0] as Value, spec, point[1] as Value, point[2] as Value).y
        expect(bits(y as Value)).toEqual(bits(reference))
        const cotangent = n(r.seed + 3, shape)
        const fused = grad(loss(spec, cotangent))(point) as Value[]
        const viaChain = grad((p: Value[]) =>
          sum(mul(chain(p[0] as Value, spec, p[1] as Value, p[2] as Value).y, cotangent)),
        )(point) as Value[]
        expect(bits(fused[1] as Value)).toEqual(bits(viaChain[1] as Value))
        expect(bits(fused[2] as Value)).toEqual(bits(viaChain[2] as Value))
      }),
      { numRuns: 60 },
    )
  })
})

describe('normaliseLanes in Taylor mode', () => {
  it('the series of the fused primitive equal those of the chain, through its forward-mode rule', () => {
    for (const { layout, shape } of [LAYOUTS['layer'], LAYOUTS['batch'], LAYOUTS['group']] as {
      layout: NormLayout
      shape: number[]
    }[]) {
      const spec: NormSpec = { layout, center: true, eps: 1e-3 }
      const x = n(80, shape)
      const direction = n(81, shape)
      const fused = taylorCoefficients((u: Value) => normaliseLanes(u, spec)[0] as Value, x, direction, 3)
      const chained = taylorCoefficients((u: Value) => chain(u, spec).y, x, direction, 3)
      fused.forEach((term, k) => {
        const a = bits(term)
        const b = bits(chained[k] as Value)
        const scale = Math.max(1, ...b.map(Math.abs))
        expect(Math.max(...a.map((v, i) => Math.abs(v - (b[i] as number)))) / scale).toBeLessThan(1e-12)
      })
    }
  })
})

describe('normaliseLanes under vmap', () => {
  it('each example of a batch is a lane of its own, with shared and with batched parameters', () => {
    const spec: NormSpec = { layout: rows(3, 4, 3, 4), center: true, eps: 1e-5 }
    const xs = n(60, [5, 3, 4])
    const w = n(61, [3])
    const ws = n(62, [5, 3])
    const bs = n(63, [5, 3])
    const one = (x: Value, weight?: Value, bias?: Value): Value =>
      normaliseLanes(x, spec, { ...(weight ? { weight } : {}), ...(bias ? { bias } : {}) })[0] as Value
    const looped = (f: (i: number) => Value): number[] => Array.from({ length: 5 }, (_, i) => bits(f(i))).flat()
    expect(bits(vmap((x: Value) => one(x, w), [0])(xs))).toEqual(looped((i) => one(example(xs, i), w)))
    const batched = vmap((x: Value, wi: Value, bi: Value) => one(x, wi, bi), [0, 0, 0])(xs, ws, bs)
    expect(bits(batched)).toEqual(looped((i) => one(example(xs, i), example(ws, i), example(bs, i))))
  })

  it('the statistics come back for each example', () => {
    const spec: NormSpec = { layout: channels(1, 4, 3, 2), center: true, eps: 1e-5 }
    const xs = n(64, [3, 4, 3, 2])
    const [, m, v] = vmap(
      (x: Value) => normaliseLanes(x, spec, { stats: true }) as Value[],
      [0],
    )(xs) as unknown as Value[]
    expect((m as Value).shape).toEqual([3, 1, 3])
    expect(bits(v as Value).slice(0, 3)).toEqual(bits(chain(example(xs, 0), spec).variance).slice(0, 3))
  })
})

describe('normaliseFixedLanes: normalisation by given statistics', () => {
  const layout = channels(1, 4, 3, 5)
  const spec: NormSpec = { layout, center: true, eps: 1e-5 }
  const stats = (): [Value, Value] => [n(70, [3]), uniform(key(71), [3], { low: 0.5, high: 2 })]
  const reference = (x: Value, m: Value, v: Value, w?: Value, b?: Value): Value => {
    let y = div(sub(x, reshape(m, [1, 3, 1])), sqrt(add(reshape(v, [1, 3, 1]), 1e-5)))
    if (w !== undefined) y = mul(y, reshape(w, [1, 3, 1]))
    if (b !== undefined) y = add(y, reshape(b, [1, 3, 1]))
    return y
  }

  it('is the chain of operations to the bit', () => {
    const x = n(72, [4, 3, 5])
    const [m, v] = stats()
    const w = n(73, [3])
    const b = n(74, [3])
    expect(bits(normaliseFixedLanes(x, spec, m, v))).toEqual(bits(reference(x, m, v)))
    expect(bits(normaliseFixedLanes(x, spec, m, v, { weight: w, bias: b }))).toEqual(bits(reference(x, m, v, w, b)))
    expect(bits(normaliseFixedLanes(x, spec, m, v, { bias: b }))).toEqual(bits(reference(x, m, v, undefined, b)))
  })

  it('checkPrimitive in every input, to the second order and under vmap', () => {
    const [m, v] = stats()
    const f = (x: Value, mm: Value, vv: Value, w: Value, b: Value): Value =>
      normaliseFixedLanes(x, spec, mm, vv, { weight: w, bias: b })
    const inputs = [n(75, [4, 3, 5]), m, v, n(76, [3]), n(77, [3])]
    expect(checkPrimitive(f, inputs, { order: 2, rtol: 1e-5, atol: 1e-7 }).failures).toEqual([])
  })

  it('takes the groups of a vmap, and batched statistics through the chain', () => {
    const xs = n(78, [5, 4, 3, 5])
    const [m, v] = stats()
    const ms = n(79, [5, 3])
    const vs = uniform(key(80), [5, 3], { low: 0.5, high: 2 })
    const looped = (f: (i: number) => Value): number[] => Array.from({ length: 5 }, (_, i) => bits(f(i))).flat()
    expect(bits(vmap((x: Value) => normaliseFixedLanes(x, spec, m, v), [0])(xs))).toEqual(
      looped((i) => normaliseFixedLanes(example(xs, i), spec, m, v)),
    )
    expect(
      bits(vmap((x: Value, mm: Value, vv: Value) => normaliseFixedLanes(x, spec, mm, vv), [0, 0, 0])(xs, ms, vs)),
    ).toEqual(looped((i) => normaliseFixedLanes(example(xs, i), spec, example(ms, i), example(vs, i))))
  })

  it('rejects statistics of the wrong size and a layout that is not channels', () => {
    const [m, v] = stats()
    expect(() => normaliseFixedLanes(n(1, [4, 3, 5]), spec, n(2, [4]), v)).toThrow()
    expect(() => normaliseFixedLanes(n(1, [6, 8]), { layout: rows(6, 8), center: true, eps: 0 }, m, v)).toThrow()
  })
})
