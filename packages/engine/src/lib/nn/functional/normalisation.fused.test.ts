import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, jvp, vmap } from '../../autodiff/index.ts'
import { key, normal, uniform } from '../../random/index.ts'
import {
  add,
  cast,
  concat,
  div,
  mean,
  mul,
  reshape,
  sliceAxis,
  sqrt,
  square,
  stopGradient,
  sub,
  sum,
  toFlat,
  type Value,
  variance,
  zeros,
} from '../../tensor/index.ts'
import type { Params } from '../module/module.ts'
import { BatchNorm2d, GroupNorm, InstanceNorm2d, LayerNorm, RMSNorm } from '../module/normalisation.ts'
import { batchNorm, groupNorm, instanceNorm, layerNorm, rmsNorm } from './normalisation.ts'

// The normalisation layers are fused primitives now (tensor/ops/normalise.ts). Here they are held to the chains of operations they
// were written as: the output and the running statistics to the bit, in training and in evaluation, with the scale and shift
// of the expected shape and with one that broadcasts instead; the gradient of the scale and shift to the bit and that of the input to
// within 1e-14 of its largest entry (the decided change of the last bits; measured 3e-16); and the derivatives at the second order.

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const bits = (v: Value): number[] => Array.from(toFlat(v))
const channelShape = (v: Value, rank: number): Value => reshape(v, [1, -1, ...new Array<number>(rank - 2).fill(1)])
const same = (a: Value, b: Value): void => expect(bits(a)).toEqual(bits(b))

interface Reference {
  readonly output: Value
  readonly runningMean?: Value
  readonly runningVar?: Value
}

function referenceBatchNorm(
  x: Value,
  o: {
    weight?: Value
    bias?: Value
    runningMean?: Value
    runningVar?: Value
    training?: boolean
    momentum?: number | null
    numBatchesTracked?: number
    eps?: number
  },
): Reference {
  const rank = x.shape.length
  const eps = o.eps ?? 1e-5
  const axes = [0, ...x.shape.slice(2).map((_, i) => i + 2)]
  const hasRunning = o.runningMean !== undefined && o.runningVar !== undefined
  const training = o.training ?? true
  let m: Value
  let v: Value
  let runningMean: Value | undefined
  let runningVar: Value | undefined
  if (training || !hasRunning) {
    m = mean(x, axes)
    v = variance(x, axes)
    if (hasRunning && training) {
      const count = axes.reduce((a, ax) => a * (x.shape[ax] ?? 1), 1)
      const f = o.momentum === null ? 1 / ((o.numBatchesTracked ?? 0) + 1) : (o.momentum ?? 0.1)
      const unbiased = mul(stopGradient(v), count / Math.max(count - 1, 1))
      runningMean = add(mul(o.runningMean as Value, 1 - f), mul(stopGradient(m), f))
      runningVar = add(mul(o.runningVar as Value, 1 - f), mul(unbiased, f))
    } else if (hasRunning) {
      runningMean = o.runningMean as Value
      runningVar = o.runningVar as Value
    }
  } else {
    m = o.runningMean as Value
    v = o.runningVar as Value
    runningMean = m
    runningVar = v
  }
  let y = div(sub(x, channelShape(m, rank)), sqrt(add(channelShape(v, rank), eps)))
  if (o.weight !== undefined) y = mul(y, channelShape(o.weight, rank))
  if (o.bias !== undefined) y = add(y, channelShape(o.bias, rank))
  return {
    output: y,
    ...(runningMean === undefined ? {} : { runningMean }),
    ...(runningVar === undefined ? {} : { runningVar }),
  }
}

function referenceLayerNorm(x: Value, shape: number[], o: { weight?: Value; bias?: Value; eps?: number }): Value {
  const axes = shape.map((_, i) => x.shape.length - shape.length + i)
  const m = mean(x, axes, true)
  const v = variance(x, axes, { keepDims: true })
  let y = div(sub(x, m), sqrt(add(v, o.eps ?? 1e-5)))
  if (o.weight !== undefined) y = mul(y, o.weight)
  if (o.bias !== undefined) y = add(y, o.bias)
  return y
}

function referenceRmsNorm(x: Value, shape: number[], o: { weight?: Value; eps?: number }): Value {
  const axes = shape.map((_, i) => x.shape.length - shape.length + i)
  const ms = mean(square(x), axes, true)
  let y = div(x, sqrt(add(ms, o.eps ?? Number.EPSILON)))
  if (o.weight !== undefined) y = mul(y, o.weight)
  return y
}

function referenceGroupNorm(x: Value, groups: number, o: { weight?: Value; bias?: Value; eps?: number }): Value {
  const [b = 0, c = 0, ...spatial] = x.shape
  const g = reshape(x, [b, groups, -1])
  const m = mean(g, 2, true)
  const v = variance(g, 2, { keepDims: true })
  let y = reshape(div(sub(g, m), sqrt(add(v, o.eps ?? 1e-5))), [b, c, ...spatial])
  if (o.weight !== undefined) y = mul(y, channelShape(o.weight, x.shape.length))
  if (o.bias !== undefined) y = add(y, channelShape(o.bias, x.shape.length))
  return y
}

// An instance is a channel of an example: its statistics are those of a lane of contiguous spatial values, a sum along trailing axes
// (which the tensor `sum` adds in numpy's blocked pairwise order, as the fused rows do). The running statistics are those of batch
// normalisation of the batch folded into the channels: each instance moves the running values, then the batch is averaged.
function referenceInstanceNorm(
  x: Value,
  o: { weight?: Value; bias?: Value; runningMean?: Value; runningVar?: Value; momentum?: number; eps?: number },
): Reference {
  const [b = 0, c = 0, ...spatial] = x.shape
  const hasRunning = o.runningMean !== undefined && o.runningVar !== undefined
  const axes = spatial.map((_, i) => i + 2)
  const m = mean(x, axes, true)
  const v = variance(x, axes, { keepDims: true })
  let y = div(sub(x, m), sqrt(add(v, o.eps ?? 1e-5)))
  if (o.weight !== undefined) y = mul(y, channelShape(o.weight, x.shape.length))
  if (o.bias !== undefined) y = add(y, channelShape(o.bias, x.shape.length))
  if (!hasRunning) return { output: y }
  const tile = (t: Value | undefined): Value =>
    reshape(
      concat(
        Array.from({ length: b }, () => t as Value),
        0,
      ),
      [b * c],
    )
  const count = axes.reduce((a, ax) => a * (x.shape[ax] ?? 1), 1)
  const f = o.momentum ?? 0.1
  const unbiased = mul(stopGradient(reshape(v, [b * c])), count / Math.max(count - 1, 1))
  const runningMean = add(mul(tile(o.runningMean), 1 - f), mul(stopGradient(reshape(m, [b * c])), f))
  const runningVar = add(mul(tile(o.runningVar), 1 - f), mul(unbiased, f))
  return {
    output: y,
    runningMean: mean(reshape(runningMean, [b, c]), 0),
    runningVar: mean(reshape(runningVar, [b, c]), 0),
  }
}

/** The gradient of the layer's loss for every input, against the reference chain's: the parameters' to the bit, the input's close. */
function expectGradients(
  layer: (x: Value, w: Value, b: Value) => Value,
  reference: (x: Value, w: Value, b: Value) => Value,
  shape: number[],
  params: number,
): void {
  const point = [n(90, shape), n(91, [params]), n(92, [params])]
  const cotangent = n(93, shape)
  const through = (f: typeof layer) => (p: Value[]) =>
    sum(mul(f(p[0] as Value, p[1] as Value, p[2] as Value), cotangent))
  const fused = grad(through(layer))(point) as Value[]
  const chained = grad(through(reference))(point) as Value[]
  same(fused[1] as Value, chained[1] as Value)
  same(fused[2] as Value, chained[2] as Value)
  const a = bits(fused[0] as Value)
  const b = bits(chained[0] as Value)
  const scale = Math.max(...b.map(Math.abs))
  expect(Math.max(...a.map((v, i) => Math.abs(v - (b[i] as number)))) / scale).toBeLessThan(1e-14)
}

describe('per-example gradients: vmap over grad equals the loop of gradients, to the bit', () => {
  const xs = n(50, [4, 3, 6])
  const w = n(51, [6])
  const b = n(52, [6])
  const example = (v: Value, i: number): Value => reshape(sliceAxis(v, 0, i, i + 1), v.shape.slice(1))
  const layers: Record<string, (x: Value, ww: Value, bb: Value) => Value> = {
    layerNorm: (x, ww, bb) => layerNorm(x, [6], { weight: ww, bias: bb }),
    rmsNorm: (x, ww) => rmsNorm(x, [6], { weight: ww }),
    groupNorm: (x, ww, bb) => groupNorm(reshape(x, [1, 6, 3]), 2, { weight: ww, bias: bb }),
    batchNorm: (x, ww, bb) => batchNorm(reshape(x, [3, 6]), { weight: ww, bias: bb }).output,
    instanceNorm: (x, ww, bb) => instanceNorm(reshape(x, [1, 6, 3]), { weight: ww, bias: bb }).output,
  }
  for (const [name, layer] of Object.entries(layers)) {
    it(name, () => {
      const cotangent = n(53, [...layer(example(xs, 0), w, b).shape])
      const gradient = (x: Value): Value[] =>
        grad((p: Value[]) => sum(mul(layer(p[0] as Value, p[1] as Value, p[2] as Value), cotangent)))([
          x,
          w,
          b,
        ]) as Value[]
      const batched = vmap(gradient, [0])(xs) as unknown as Value[]
      for (let i = 0; i < 4; i++) {
        const looped = gradient(example(xs, i))
        for (let k = 0; k < looped.length; k++) same(example(batched[k] as Value, i), looped[k] as Value)
      }
    })
  }
})

describe('batchNorm', () => {
  const x = n(1, [4, 3, 5, 2])
  const w = n(2, [3])
  const b = n(3, [3])
  const rm = n(4, [3])
  const rv = uniform(key(5), [3], { low: 0.5, high: 2 })

  it('in training: the output and the running statistics are the chain, to the bit', () => {
    const o = { weight: w, bias: b, runningMean: rm, runningVar: rv, momentum: 0.2, eps: 1e-4 }
    const got = batchNorm(x, o)
    const want = referenceBatchNorm(x, o)
    same(got.output, want.output)
    same(got.runningMean as Value, want.runningMean as Value)
    same(got.runningVar as Value, want.runningVar as Value)
  })

  it('without running statistics, scale or shift; and for a flat [B, C] input', () => {
    same(batchNorm(x).output, referenceBatchNorm(x, {}).output)
    same(batchNorm(x, { weight: w }).output, referenceBatchNorm(x, { weight: w }).output)
    same(batchNorm(x, { bias: b }).output, referenceBatchNorm(x, { bias: b }).output)
    const flat = n(6, [7, 3])
    same(batchNorm(flat, { weight: w, bias: b }).output, referenceBatchNorm(flat, { weight: w, bias: b }).output)
  })

  it('a cumulative average and the batches tracked', () => {
    const o = { runningMean: rm, runningVar: rv, momentum: null, numBatchesTracked: 3 }
    const got = batchNorm(x, o)
    const want = referenceBatchNorm(x, o)
    same(got.runningMean as Value, want.runningMean as Value)
    same(got.runningVar as Value, want.runningVar as Value)
  })

  it('in evaluation: the running statistics are used, to the bit, and come back unchanged', () => {
    const o = { weight: w, bias: b, runningMean: rm, runningVar: rv, training: false }
    const got = batchNorm(x, o)
    same(got.output, referenceBatchNorm(x, o).output)
    same(got.runningMean as Value, rm)
    same(got.runningVar as Value, rv)
    same(
      batchNorm(x, { runningMean: rm, runningVar: rv, training: false }).output,
      referenceBatchNorm(x, { runningMean: rm, runningVar: rv, training: false }).output,
    )
  })

  it('takes a scale and shift of another shape as the chain did, by broadcasting', () => {
    const wide = n(7, [1, 3, 1, 1])
    same(batchNorm(x, { weight: wide }).output, referenceBatchNorm(x, { weight: wide }).output)
    const one = n(8, [1])
    const odd = batchNorm(x, { weight: one, bias: one }).output
    expect(odd.shape).toEqual(x.shape)
  })

  it('takes float32', () => {
    const x32 = cast(x, 'float32')
    const got = batchNorm(x32, { runningMean: cast(rm, 'float32'), runningVar: cast(rv, 'float32') })
    const want = referenceBatchNorm(x32, { runningMean: cast(rm, 'float32'), runningVar: cast(rv, 'float32') })
    expect(got.output.dtype).toBe('float32')
    same(got.output, want.output)
    same(got.runningMean as Value, want.runningMean as Value)
  })

  it('has the gradients of the chain, in training and in evaluation', () => {
    expectGradients(
      (xx, ww, bb) => batchNorm(xx, { weight: ww, bias: bb }).output,
      (xx, ww, bb) => referenceBatchNorm(xx, { weight: ww, bias: bb }).output,
      [4, 3, 5, 2],
      3,
    )
    expectGradients(
      (xx, ww, bb) => batchNorm(xx, { weight: ww, bias: bb, runningMean: rm, runningVar: rv, training: false }).output,
      (xx, ww, bb) =>
        referenceBatchNorm(xx, { weight: ww, bias: bb, runningMean: rm, runningVar: rv, training: false }).output,
      [4, 3, 5, 2],
      3,
    )
  })

  it('the running statistics carry no gradient, as before', () => {
    const f = (p: { x: Value }): Value => sum(batchNorm(p.x, { runningMean: rm, runningVar: rv }).runningMean as Value)
    expect(bits(grad(f)({ x }).x).every((v) => v === 0)).toBe(true)
  })

  it('checkPrimitive in training and evaluation, to the second order and under vmap', () => {
    const train = (xx: Value, ww: Value, bb: Value): Value => batchNorm(xx, { weight: ww, bias: bb }).output
    expect(checkPrimitive(train, [n(10, [4, 3, 2]), n(11, [3]), n(12, [3])], { order: 2 }).failures).toEqual([])
    const evaluate = (xx: Value, ww: Value, bb: Value): Value =>
      batchNorm(xx, { weight: ww, bias: bb, runningMean: rm, runningVar: rv, training: false }).output
    expect(checkPrimitive(evaluate, [n(10, [4, 3, 2]), n(11, [3]), n(12, [3])], { order: 2 }).failures).toEqual([])
  })

  it('under vmap each example is a batch of its own', () => {
    const xs = n(13, [3, 4, 3, 2])
    const run = (e: Value): Value => batchNorm(e, { weight: w, bias: b }).output
    const looped = Array.from({ length: 3 }, (_, i) => bits(run(reshape(sliceAxis(xs, 0, i, i + 1), [4, 3, 2])))).flat()
    expect(bits(vmap(run, [0])(xs))).toEqual(looped)
  })

  it('a gradient under another transformation equals the plain gradient to the bit', () => {
    const f = (p: Value): Value => sum(mul(batchNorm(p, { weight: w, bias: b }).output, n(14, [4, 3, 5, 2])))
    const plain = grad(f)(x) as Value
    const traced = jvp((v: Value) => grad(f)(v) as Value, x, zeros(x.shape) as Value).out
    same(traced, plain)
  })

  it('the BatchNorm2d module updates its buffers as the chain did', () => {
    const m = new BatchNorm2d(3)
    let seen: Params = {}
    const out = m.apply(m.params, x, { train: true, buffers: m.buffers, onBuffers: (updated) => (seen = updated) })
    const want = referenceBatchNorm(x, {
      weight: m.params['weight'] as Value,
      bias: m.params['bias'] as Value,
      runningMean: m.buffers['running_mean'] as Value,
      runningVar: m.buffers['running_var'] as Value,
    })
    same(out, want.output)
    same(seen['running_mean'] as Value, want.runningMean as Value)
    same(seen['running_var'] as Value, want.runningVar as Value)
  })
})

describe('layerNorm and rmsNorm', () => {
  const x = n(20, [3, 4, 6])
  const w = n(21, [6])
  const b = n(22, [6])

  it('are the chains, to the bit, over the last axis and over several', () => {
    same(layerNorm(x, [6], { weight: w, bias: b }), referenceLayerNorm(x, [6], { weight: w, bias: b }))
    same(layerNorm(x, 6), referenceLayerNorm(x, [6], {}))
    same(layerNorm(x, [4, 6], { eps: 1e-3 }), referenceLayerNorm(x, [4, 6], { eps: 1e-3 }))
    same(rmsNorm(x, [6], { weight: w }), referenceRmsNorm(x, [6], { weight: w }))
    same(rmsNorm(x, 6, { eps: 1e-6 }), referenceRmsNorm(x, [6], { eps: 1e-6 }))
    same(rmsNorm(x, [4, 6]), referenceRmsNorm(x, [4, 6], {}))
  })

  it('take a scale that broadcasts instead of matching the normalised shape', () => {
    const one = n(23, [1])
    same(layerNorm(x, [6], { weight: one }), referenceLayerNorm(x, [6], { weight: one }))
    same(rmsNorm(x, [6], { weight: one }), referenceRmsNorm(x, [6], { weight: one }))
  })

  it('have the gradients of the chains', () => {
    expectGradients(
      (xx, ww, bb) => layerNorm(xx, [6], { weight: ww, bias: bb }),
      (xx, ww, bb) => referenceLayerNorm(xx, [6], { weight: ww, bias: bb }),
      [3, 4, 6],
      6,
    )
    expectGradients(
      (xx, ww) => rmsNorm(xx, [6], { weight: ww }),
      (xx, ww) => referenceRmsNorm(xx, [6], { weight: ww }),
      [3, 4, 6],
      6,
    )
  })

  it('checkPrimitive to the second order and under vmap', () => {
    const ln = (xx: Value, ww: Value, bb: Value): Value => layerNorm(xx, [6], { weight: ww, bias: bb })
    expect(checkPrimitive(ln, [n(24, [3, 6]), n(25, [6]), n(26, [6])], { order: 2 }).failures).toEqual([])
    const rn = (xx: Value, ww: Value): Value => rmsNorm(xx, [6], { weight: ww })
    expect(checkPrimitive(rn, [n(24, [3, 6]), n(25, [6])], { order: 2 }).failures).toEqual([])
  })

  it('the LayerNorm and RMSNorm modules apply them', () => {
    const l = new LayerNorm(6)
    same(
      l.apply(l.params, x),
      referenceLayerNorm(x, [6], { weight: l.params['weight'] as Value, bias: l.params['bias'] as Value }),
    )
    const r = new RMSNorm(6)
    same(r.apply(r.params, x), referenceRmsNorm(x, [6], { weight: r.params['weight'] as Value }))
  })

  it('an empty batch stays empty', () => {
    expect(layerNorm(zeros([0, 6]) as Value, [6]).shape).toEqual([0, 6])
    expect(rmsNorm(zeros([0, 6]) as Value, [6]).shape).toEqual([0, 6])
  })
})

describe('groupNorm and instanceNorm', () => {
  const x = n(30, [3, 6, 4, 2])
  const w = n(31, [6])
  const b = n(32, [6])

  it('groupNorm is the chain, to the bit, for any number of groups, with and without spatial axes', () => {
    for (const groups of [1, 2, 3, 6]) {
      same(groupNorm(x, groups, { weight: w, bias: b }), referenceGroupNorm(x, groups, { weight: w, bias: b }))
    }
    same(groupNorm(x, 2), referenceGroupNorm(x, 2, {}))
    const flat = n(33, [5, 6])
    same(groupNorm(flat, 3, { weight: w }), referenceGroupNorm(flat, 3, { weight: w }))
  })

  it('groupNorm has the gradients of the chain, and rejects a number of groups that does not divide the channels', () => {
    expectGradients(
      (xx, ww, bb) => groupNorm(xx, 3, { weight: ww, bias: bb }),
      (xx, ww, bb) => referenceGroupNorm(xx, 3, { weight: ww, bias: bb }),
      [3, 6, 4, 2],
      6,
    )
    expect(() => groupNorm(x, 4)).toThrow()
  })

  it('instanceNorm is the chain, to the bit, with and without running statistics', () => {
    same(instanceNorm(x, { weight: w, bias: b }).output, referenceInstanceNorm(x, { weight: w, bias: b }).output)
    same(instanceNorm(x).output, referenceInstanceNorm(x, {}).output)
    const o = {
      runningMean: n(34, [6]),
      runningVar: uniform(key(35), [6], { low: 0.5, high: 2 }),
      momentum: 0.3,
      weight: w,
    }
    const got = instanceNorm(x, o)
    const want = referenceInstanceNorm(x, o)
    same(got.output, want.output)
    same(got.runningMean as Value, want.runningMean as Value)
    same(got.runningVar as Value, want.runningVar as Value)
  })

  it('instanceNorm in evaluation goes through batch normalisation of the running statistics', () => {
    const o = {
      runningMean: n(36, [6]),
      runningVar: uniform(key(37), [6], { low: 0.5, high: 2 }),
      useInputStats: false,
    }
    same(
      instanceNorm(x, o).output,
      referenceBatchNorm(x, { runningMean: o.runningMean, runningVar: o.runningVar, training: false }).output,
    )
  })

  it('instanceNorm has the gradients of the chain', () => {
    expectGradients(
      (xx, ww, bb) => instanceNorm(xx, { weight: ww, bias: bb }).output,
      (xx, ww, bb) => referenceInstanceNorm(xx, { weight: ww, bias: bb }).output,
      [3, 6, 4, 2],
      6,
    )
  })

  it('checkPrimitive to the second order and under vmap', () => {
    const gn = (xx: Value, ww: Value, bb: Value): Value => groupNorm(xx, 2, { weight: ww, bias: bb })
    expect(checkPrimitive(gn, [n(38, [2, 4, 3]), n(39, [4]), n(40, [4])], { order: 2 }).failures).toEqual([])
    const inn = (xx: Value, ww: Value, bb: Value): Value => instanceNorm(xx, { weight: ww, bias: bb }).output
    expect(checkPrimitive(inn, [n(38, [2, 4, 3]), n(39, [4]), n(40, [4])], { order: 2 }).failures).toEqual([])
  })

  it('the GroupNorm and InstanceNorm2d modules apply them', () => {
    const g = new GroupNorm(2, 6)
    same(
      g.apply(g.params, x),
      referenceGroupNorm(x, 2, { weight: g.params['weight'] as Value, bias: g.params['bias'] as Value }),
    )
    const i = new InstanceNorm2d(6)
    same(i.apply(i.params, x), referenceInstanceNorm(x, {}).output)
  })
})
