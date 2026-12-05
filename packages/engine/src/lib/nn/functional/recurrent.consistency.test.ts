// The recurrent cells are fused into single primitives and the networks run them over a scan. What must hold however they are fused: each
// cell is its defining formula, a network is the unrolled loop of cells, padding by lengths is the same as running each sequence alone
// and cutting it, the gradients agree with those of the composed formula and with finite differences, and every transformation
// (vmap, jvp, the second derivative) tells the same story as the gradient.

import { describe, expect, it } from 'vitest'
import { expectClose } from '../../../testing/close.ts'
import { checkPrimitive, grad, hessian, jvp, vmap } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  cast,
  concat,
  flip,
  matmul,
  maximum,
  mul,
  reshape,
  sigmoid,
  sin,
  sliceAxis,
  split,
  stack,
  sub,
  sum,
  swapaxes,
  tanh,
  toFlat,
  transpose,
  treeLeaves,
  type Value,
} from '../../tensor/index.ts'
import { GRU, LSTM } from '../module/recurrent.ts'
import {
  type CellParams,
  gruCell,
  lstmCell,
  packPaddedSequence,
  type RecurrentMode,
  recurrent,
  rnnCell,
  scan,
} from './recurrent.ts'

const n = (seed: number, shape: number[], scale = 0.5): Value => mul(normal(key(seed), shape), scale)
const flat = (v: Value): number[] => Array.from(toFlat(v))

interface CellOptions {
  readonly bih?: boolean
  readonly bhh?: boolean
  readonly proj?: number
}

/** The weights of a cell with `gates` gates of `hidden` units (and a projection of `proj` outputs), from `seed`. */
function cell(seed: number, gates: number, hidden: number, inputs: number, o: CellOptions = {}): CellParams {
  const out = o.proj ?? hidden
  return {
    weightIh: n(seed, [gates * hidden, inputs]),
    weightHh: n(seed + 1, [gates * hidden, out]),
    ...(o.bih === false ? {} : { biasIh: n(seed + 2, [gates * hidden]) }),
    ...(o.bhh === false ? {} : { biasHh: n(seed + 3, [gates * hidden]) }),
    ...(o.proj === undefined ? {} : { weightHr: n(seed + 4, [o.proj, hidden]) }),
  }
}

const GATES: Record<RecurrentMode, number> = { RNN_TANH: 1, RNN_RELU: 1, GRU: 3, LSTM: 4 }

// The defining formulas, written with the library's operations one at a time (the torch gate orders: i f g o, and r z n).
const affine = (x: Value, w: unknown, b: unknown): Value =>
  b === undefined ? matmul(x, transpose(w as Value)) : add(matmul(x, transpose(w as Value)), b as Value)

function preActivation(x: Value, h: Value, p: CellParams): Value {
  return add(affine(x, p.weightIh, p.biasIh), affine(h, p.weightHh, p.biasHh))
}

function refLstm(x: Value, h: Value, c: Value, p: CellParams): [Value, Value] {
  const [i, f, g, o] = split(preActivation(x, h, p), 4, 1) as [Value, Value, Value, Value]
  const c2 = add(mul(sigmoid(f), c), mul(sigmoid(i), tanh(g)))
  const h2 = mul(sigmoid(o), tanh(c2))
  return [p.weightHr === undefined ? h2 : matmul(h2, transpose(p.weightHr as Value)), c2]
}

function refGru(x: Value, h: Value, p: CellParams): Value {
  const gi = split(affine(x, p.weightIh, p.biasIh), 3, 1) as [Value, Value, Value]
  const gh = split(affine(h, p.weightHh, p.biasHh), 3, 1) as [Value, Value, Value]
  const r = sigmoid(add(gi[0], gh[0]))
  const z = sigmoid(add(gi[1], gh[1]))
  const candidate = tanh(add(gi[2], mul(r, gh[2])))
  return add(mul(sub(1, z), candidate), mul(z, h))
}

const refRnn = (x: Value, h: Value, p: CellParams, f: 'tanh' | 'relu'): Value =>
  f === 'tanh' ? tanh(preActivation(x, h, p)) : maximum(preActivation(x, h, p), 0)

interface Step {
  readonly x: Value
  readonly h: Value
  readonly c: Value
  readonly p: CellParams
}
const step = (seed: number, gates: number, o: CellOptions = {}): Step => ({
  x: n(seed, [3, 4], 1),
  h: n(seed + 1, [3, o.proj ?? 5]),
  c: n(seed + 2, [3, 5]),
  p: cell(seed + 10, gates, 5, 4, o),
})

/** The gradient of the sum of the sines of a function's outputs with respect to every leaf of its input. */
function gradientOf<P>(run: (p: P) => Value[], inputs: P): Value[] {
  const loss = (p: P): Value =>
    run(p)
      .map((y) => sum(sin(y)))
      .reduce((a, b) => add(a, b))
  return treeLeaves(grad(loss)(inputs))
}

function sameLeaves(got: Value[], want: Value[], tol: number): void {
  expect(got.length).toBe(want.length)
  for (const [i, g] of got.entries()) expectClose(flat(g), flat(want[i] as Value), tol)
}

describe('a cell is its formula, in value and in gradient', () => {
  it.each([
    ['LSTM', 51, 4, {}],
    ['LSTM without biases', 52, 4, { bih: false, bhh: false }],
    ['LSTM with a projection', 53, 4, { proj: 3 }],
    ['LSTM with the hidden bias only', 59, 4, { bih: false }],
  ] as const)('%s', (_name, seed, gates, o) => {
    const s = step(seed, gates, o)
    const fused = (q: Step): Value[] => lstmCell(q.x, [q.h, q.c], q.p).slice()
    const composed = (q: Step): Value[] => refLstm(q.x, q.h, q.c, q.p)
    for (const [i, v] of fused(s).entries()) expectClose(flat(v), flat(composed(s)[i] as Value), 1e-12)
    sameLeaves(gradientOf(fused, s), gradientOf(composed, s), 1e-10)
  })

  it.each([
    ['GRU', 54, {}],
    ['GRU without biases', 55, { bih: false, bhh: false }],
    ['GRU with the hidden bias only', 56, { bih: false }],
  ] as const)('%s', (_name, seed, o) => {
    const s = step(seed, 3, o)
    const fused = (q: Step): Value[] => [gruCell(q.x, q.h, q.p)]
    const composed = (q: Step): Value[] => [refGru(q.x, q.h, q.p)]
    expectClose(flat(fused(s)[0] as Value), flat(composed(s)[0] as Value), 1e-12)
    sameLeaves(gradientOf(fused, s), gradientOf(composed, s), 1e-10)
  })

  it.each(['tanh', 'relu'] as const)('the %s RNN', (f) => {
    const s = step(57, 1)
    const fused = (q: Step): Value[] => [rnnCell(q.x, q.h, q.p, f)]
    const composed = (q: Step): Value[] => [refRnn(q.x, q.h, q.p, f)]
    expectClose(flat(fused(s)[0] as Value), flat(composed(s)[0] as Value), 1e-12)
    sameLeaves(gradientOf(fused, s), gradientOf(composed, s), 1e-10)
  })

  it('cells in float32 follow float64 to single precision', () => {
    const s = step(51, 4)
    const to32 = (p: CellParams): CellParams =>
      Object.fromEntries(Object.entries(p).map(([k, v]) => [k, cast(v as Value, 'float32')])) as unknown as CellParams
    const [h64] = lstmCell(s.x, [s.h, s.c], s.p)
    const [h32] = lstmCell(cast(s.x, 'float32'), [cast(s.h, 'float32'), cast(s.c, 'float32')], to32(s.p))
    expectClose(flat(h32), flat(h64), 1e-5)
  })
})

interface Net {
  readonly input: Value
  readonly layers: CellParams[][]
  readonly h0?: Value
  readonly c0?: Value
}

/** A network of `layers` layers (two directions each when bidirectional) over `[t, b, i]`. */
function net(
  mode: RecurrentMode,
  seed: number,
  shape: { t: number; b: number; i: number; h: number },
  o: CellOptions & { layers?: number; bidirectional?: boolean; states?: boolean } = {},
): Net {
  const dirs = o.bidirectional === true ? 2 : 1
  const layers: CellParams[][] = []
  for (let l = 0; l < (o.layers ?? 1); l++) {
    const inputs = l === 0 ? shape.i : (o.proj ?? shape.h) * dirs
    layers.push(
      Array.from({ length: dirs }, (_, d) => cell(seed + 10 * (l * dirs + d + 1), GATES[mode], shape.h, inputs, o)),
    )
  }
  const states = (o.layers ?? 1) * dirs
  return {
    input: n(seed, [shape.t, shape.b, shape.i], 1),
    layers,
    ...(o.states === true
      ? { h0: n(seed + 7, [states, shape.b, o.proj ?? shape.h]), c0: n(seed + 8, [states, shape.b, shape.h]) }
      : {}),
  }
}

const SMALL = { t: 6, b: 3, i: 4, h: 5 }

const steps = (x: Value): Value[] => split(x, x.shape[0] as number, 0).map((s) => reshape(s, [...x.shape].slice(1)))

/** One layer and direction as a loop of reference cells: the outputs `[t, b, h]`, the last hidden and cell states. */
function refLayer(
  mode: RecurrentMode,
  x: Value,
  p: CellParams,
  h0: Value,
  c0: Value,
  reverse: boolean,
): { out: Value; h: Value; c: Value } {
  let h = h0
  let c = c0
  const ts = steps(x)
  const outs: Value[] = Array.from({ length: ts.length })
  for (let k = 0; k < ts.length; k++) {
    const t = reverse ? ts.length - 1 - k : k
    const xt = ts[t] as Value
    if (mode === 'LSTM') [h, c] = refLstm(xt, h, c, p)
    else if (mode === 'GRU') h = refGru(xt, h, p)
    else h = refRnn(xt, h, p, mode === 'RNN_TANH' ? 'tanh' : 'relu')
    outs[t] = h
  }
  return { out: stack(outs, 0), h, c }
}

/** A whole network as loops of reference cells: layers in order, both directions per layer, outputs and final states. */
function refNet(mode: RecurrentMode, p: Net, bidirectional: boolean): { output: Value; h: Value; c: Value } {
  let seq = p.input
  const hs: Value[] = []
  const cs: Value[] = []
  const b = p.input.shape[1] as number
  for (const [l, dirs] of p.layers.entries()) {
    const outs: Value[] = []
    for (const [d, params] of dirs.entries()) {
      const i = l * dirs.length + d
      const hidden = (params.weightHh as Value).shape[1] as number
      const cells = (params.weightIh as Value).shape[0] as number
      const units = cells / GATES[mode]
      const h0 = p.h0 === undefined ? mul(n(0, [b, hidden]), 0) : reshape(sliceAxis(p.h0, 0, i, i + 1), [b, hidden])
      const c0 = p.c0 === undefined ? mul(n(0, [b, units]), 0) : reshape(sliceAxis(p.c0, 0, i, i + 1), [b, units])
      const r = refLayer(mode, seq, params, h0, c0, d === 1)
      outs.push(r.out)
      hs.push(r.h)
      cs.push(r.c)
    }
    seq = outs.length === 1 ? (outs[0] as Value) : concat(outs, 2)
  }
  void bidirectional
  return { output: seq, h: stack(hs, 0), c: stack(cs, 0) }
}

describe('a network is the loop of its cells', () => {
  it.each([
    ['LSTM', 'LSTM', 1, {}],
    ['LSTM with initial states', 'LSTM', 5, { states: true }],
    ['stacked bidirectional LSTM', 'LSTM', 31, { layers: 2, bidirectional: true, states: true }],
    ['GRU', 'GRU', 11, {}],
    ['GRU without biases, three layers', 'GRU', 12, { bih: false, bhh: false, layers: 3 }],
    ['bidirectional GRU', 'GRU', 34, { layers: 2, bidirectional: true }],
    ['tanh RNN', 'RNN_TANH', 21, {}],
    ['ReLU RNN with initial states', 'RNN_RELU', 22, { states: true }],
    ['bidirectional tanh RNN', 'RNN_TANH', 23, { bidirectional: true, layers: 2 }],
  ] as const)('%s: outputs, final states and gradients', (_name, mode, seed, o) => {
    const p = net(mode, seed, SMALL, o)
    const bidirectional = 'bidirectional' in o
    const run = (q: Net): Value[] => {
      const r = recurrent(q.input, q.layers, { mode, ...(bidirectional ? { bidirectional: true } : {}) }, q.h0, q.c0)
      return [r.output, r.h, ...(r.c === undefined ? [] : [r.c])]
    }
    const ref = (q: Net): Value[] => {
      const r = refNet(mode, q, bidirectional)
      return [r.output, r.h, ...(mode === 'LSTM' ? [r.c] : [])]
    }
    for (const [i, v] of run(p).entries()) expectClose(flat(v), flat(ref(p)[i] as Value), 1e-11)
    sameLeaves(gradientOf(run, p), gradientOf(ref, p), 1e-9)
  })

  it('an LSTM with a projection is the loop of projected cells', () => {
    const p = net('LSTM', 6, { ...SMALL, h: 6 }, { proj: 3, states: true })
    const r = recurrent(p.input, p.layers, { mode: 'LSTM' }, p.h0, p.c0)
    const want = refNet('LSTM', p, false)
    expectClose(flat(r.output), flat(want.output), 1e-11)
    expectClose(flat(r.h), flat(want.h), 1e-11)
  })

  it('batch first is the time-first network on the transposed input', () => {
    const p = net('LSTM', 7, { ...SMALL, t: 3, b: 6 })
    const timeFirst = recurrent(p.input, p.layers, { mode: 'LSTM' })
    const batchFirst = recurrent(swapaxes(p.input, 0, 1), p.layers, { mode: 'LSTM', batchFirst: true })
    expectClose(flat(batchFirst.output), flat(swapaxes(timeFirst.output, 0, 1)), 1e-14)
    expectClose(flat(batchFirst.h), flat(timeFirst.h), 1e-14)
  })

  it('float32 follows float64 to single precision', () => {
    const p = net('LSTM', 41, SMALL, { states: true, layers: 2, bidirectional: true })
    const to32 = (c: CellParams): CellParams =>
      Object.fromEntries(Object.entries(c).map(([k, v]) => [k, cast(v as Value, 'float32')])) as unknown as CellParams
    const layers32 = p.layers.map((l) => l.map(to32))
    const a = recurrent(p.input, p.layers, { mode: 'LSTM', bidirectional: true }, p.h0, p.c0)
    const b = recurrent(
      cast(p.input, 'float32'),
      layers32,
      { mode: 'LSTM', bidirectional: true },
      cast(p.h0 as Value, 'float32'),
      cast(p.c0 as Value, 'float32'),
    )
    expectClose(flat(b.output), flat(a.output), 1e-4)
  })
})

describe('sequences of different lengths', () => {
  const lengths = [6, 3, 1]
  it.each([
    ['LSTM', 'LSTM', 31, false],
    ['bidirectional LSTM', 'LSTM', 32, true],
    ['bidirectional GRU, two layers', 'GRU', 34, true],
  ] as const)(
    '%s: each sequence in a padded batch is the sequence run alone and cut, zeros after its end',
    (_name, mode, seed, bidirectional) => {
      const p = net(mode, seed, SMALL, { layers: 2, bidirectional })
      const options = { mode, ...(bidirectional ? { bidirectional: true } : {}) }
      const padded = recurrent(p.input, p.layers, { ...options, lengths })
      for (const [row, len] of lengths.entries()) {
        const alone = sliceAxis(sliceAxis(p.input, 1, row, row + 1), 0, 0, len)
        const want = recurrent(alone, p.layers, options)
        expectClose(flat(sliceAxis(sliceAxis(padded.output, 1, row, row + 1), 0, 0, len)), flat(want.output), 1e-11)
        expectClose(flat(sliceAxis(padded.h, 1, row, row + 1)), flat(want.h), 1e-11)
        if (len < SMALL.t) {
          expect(
            flat(sliceAxis(sliceAxis(padded.output, 1, row, row + 1), 0, len, SMALL.t)).every((v) => v === 0),
          ).toBe(true)
        }
      }
    },
  )

  it('a sequence of length zero keeps its initial state', () => {
    const p = net('GRU', 35, SMALL, { layers: 3, states: true })
    const r = recurrent(p.input, p.layers, { mode: 'GRU', lengths: [6, 0, 2] }, p.h0)
    expectClose(flat(sliceAxis(r.h, 1, 1, 2)), flat(sliceAxis(p.h0 as Value, 1, 1, 2)), 1e-14)
  })

  it('the gradient does not reach the padding', () => {
    const p = net('LSTM', 31, SMALL, {})
    const loss = (x: Value): Value => sum(sin(recurrent(x, p.layers, { mode: 'LSTM', lengths }).output))
    const g = grad(loss)(p.input) as Value
    for (const [row, len] of lengths.entries())
      expect(flat(sliceAxis(sliceAxis(g, 1, row, row + 1), 0, len, SMALL.t)).every((v) => v === 0)).toBe(true)
  })

  it('packed sequences give the outputs of the padded ones at their valid steps', () => {
    const lstm = new LSTM(4, 5, { numLayers: 2, bidirectional: true, key: key(70) })
    const x = n(73, [6, 3, 4], 1)
    const padded = lstm.apply(lstm.params, { input: x, lengths })
    const packed = lstm.apply(lstm.params, packPaddedSequence(x, lengths))
    expectClose(flat(packed.h), flat(padded.h), 1e-12)
    expect(flat((packed.output as unknown as { data: Value }).data).length).toBe(
      lengths.reduce((a, b) => a + b, 0) * 10,
    )
  })

  it('an unbatched input is a batch of one', () => {
    const gru = new GRU(4, 5, { numLayers: 2, key: key(71) })
    const x = n(74, [6, 4], 1)
    const single = gru.apply(gru.params, x)
    const batched = gru.apply(gru.params, reshape(x, [6, 1, 4]))
    expectClose(flat(single.output as Value), flat(batched.output as Value), 1e-14)
  })
})

describe('a network passes the finite-difference check', () => {
  const ok = (f: (...xs: Value[]) => Value, xs: Value[]): void => {
    expect(checkPrimitive(f, xs, { rtol: 1e-5, atol: 1e-7 }).failures).toEqual([])
  }

  it('an LSTM with a projection and initial states, in its input and states', () => {
    const p = net('LSTM', 6, { t: 3, b: 2, i: 3, h: 4 }, { proj: 2, states: true })
    ok((x, h0, c0) => recurrent(x, p.layers, { mode: 'LSTM' }, h0, c0).output, [p.input, p.h0 as Value, p.c0 as Value])
  })

  it('a padded bidirectional LSTM, in its input', () => {
    const p = net('LSTM', 33, { t: 4, b: 2, i: 3, h: 3 }, { bidirectional: true })
    ok((x) => recurrent(x, p.layers, { mode: 'LSTM', bidirectional: true, lengths: [4, 2] }).output, [p.input])
  })
})

describe('dropout between the layers', () => {
  const p = net('LSTM', 36, SMALL, { layers: 3 })
  const run = (o: { dropout?: number; k?: number }): Value =>
    recurrent(p.input, p.layers, {
      mode: 'LSTM',
      ...(o.dropout === undefined ? {} : { dropout: o.dropout, training: true, key: key(o.k ?? 99) }),
    }).output

  it('is a function of its key, changes the output, and a rate of zero changes nothing', () => {
    expect(flat(run({ dropout: 0.4 }))).toEqual(flat(run({ dropout: 0.4 })))
    expect(flat(run({ dropout: 0.4 }))).not.toEqual(flat(run({ dropout: 0.4, k: 98 })))
    expect(flat(run({ dropout: 0.4 }))).not.toEqual(flat(run({})))
    expectClose(flat(run({ dropout: 0 })), flat(run({})), 1e-14)
  })
})

describe('scans of cells', () => {
  const xs = n(60, [5, 3, 4], 1)
  const lstmStep =
    (p: CellParams) =>
    (carry: [Value, Value], x: Value): readonly [[Value, Value], Value] => {
      const [h, c] = lstmCell(x, carry, p)
      return [[h, c], h]
    }

  it('a scan of a cell is the unrolled loop, forwards and backwards', () => {
    const p = cell(63, 4, 5, 4)
    const h0 = n(61, [3, 5])
    const c0 = n(62, [3, 5])
    const forward = scan(lstmStep(p), [h0, c0] as [Value, Value], xs)
    const loop = refLayer('LSTM', xs, p, h0, c0, false)
    expectClose(flat(forward.ys), flat(loop.out), 1e-12)
    expectClose(flat(forward.carry[1]), flat(loop.c), 1e-12)
    const backward = scan(lstmStep(p), [h0, c0] as [Value, Value], xs, { reverse: true })
    const loopBack = refLayer('LSTM', xs, p, h0, c0, true)
    expectClose(flat(backward.ys), flat(loopBack.out), 1e-12)
    // A reversed scan is a forward scan over the reversed sequence, its outputs in reverse.
    const flipped = scan(lstmStep(p), [h0, c0] as [Value, Value], flip(xs, 0))
    expectClose(flat(backward.ys), flat(flip(flipped.ys, 0)), 1e-12)
  })

  it('the gradient of a scan sees every use of the carry, with or without the outputs used', () => {
    const start = { h: n(61, [3, 5]), c: n(62, [3, 5]) }
    const p = cell(65, 4, 5, 4)
    const outputsOnly = (q: { p: CellParams; h: Value; c: Value; xs: Value }): Value =>
      sum(sin(scan(lstmStep(q.p), [q.h, q.c] as [Value, Value], q.xs).ys))
    const stateOnly = (q: { p: CellParams; h: Value; c: Value; xs: Value }): Value =>
      sum(sin(scan(lstmStep(q.p), [q.h, q.c] as [Value, Value], q.xs).carry[1]))
    const loopOutputs = (q: { p: CellParams; h: Value; c: Value; xs: Value }): Value =>
      sum(sin(refLayer('LSTM', q.xs, q.p, q.h, q.c, false).out))
    const loopState = (q: { p: CellParams; h: Value; c: Value; xs: Value }): Value =>
      sum(sin(refLayer('LSTM', q.xs, q.p, q.h, q.c, false).c))
    const inputs = { p, ...start, xs }
    sameLeaves(treeLeaves(grad(outputsOnly)(inputs)), treeLeaves(grad(loopOutputs)(inputs)), 1e-10)
    sameLeaves(treeLeaves(grad(stateOnly)(inputs)), treeLeaves(grad(loopState)(inputs)), 1e-10)
  })
})

describe('the cells under the other transformations', () => {
  const p = cell(80, 4, 3, 2)
  const q = cell(81, 3, 3, 2)
  const x = n(82, [4, 2], 1)
  const h = n(83, [4, 3])
  const c = n(84, [4, 3])
  const lstm = (e: { x: Value; h: Value; c: Value }): Value => {
    const [h2, c2] = lstmCell(e.x, [e.h, e.c], p)
    return add(sum(sin(h2)), sum(mul(c2, 2)))
  }

  it('vmap over examples is the loop over them, and vmap of the gradient is the loop of gradients', () => {
    const perExample = vmap((e: { x: Value; h: Value; c: Value }) => lstm(e))({ x, h, c }) as Value
    const gradients = vmap(grad(lstm))({ x, h, c }) as { x: Value; h: Value; c: Value }
    for (let i = 0; i < 4; i++) {
      const row = (v: Value): Value => reshape(sliceAxis(v, 0, i, i + 1), [v.shape[1] as number])
      const one = { x: reshape(row(x), [1, 2]), h: reshape(row(h), [1, 3]), c: reshape(row(c), [1, 3]) }
      expect(flat(perExample)[i] as number).toBeCloseTo(flat(lstm(one))[0] as number, 12)
      const g = grad(lstm)(one) as { x: Value; h: Value; c: Value }
      expectClose(flat(sliceAxis(gradients.h, 0, i, i + 1)), flat(g.h), 1e-12)
    }
  })

  it('the forward-mode tangent is the gradient along the direction', () => {
    const direction = { x: n(85, [4, 2]), h: n(86, [4, 3]), c: n(87, [4, 3]) }
    const { out, tangent } = jvp((e: { x: Value; h: Value; c: Value }) => lstm(e), { x, h, c }, direction)
    expect(flat(out)[0] as number).toBeCloseTo(flat(lstm({ x, h, c }))[0] as number, 12)
    const g = grad(lstm)({ x, h, c }) as { x: Value; h: Value; c: Value }
    let along = 0
    for (const k of ['x', 'h', 'c'] as const) {
      const gk = flat(g[k])
      const dk = flat(direction[k])
      for (let i = 0; i < gk.length; i++) along += (gk[i] as number) * (dk[i] as number)
    }
    expect(flat(tangent)[0] as number).toBeCloseTo(along, 10)
  })

  it('the second derivative is symmetric, for the LSTM and the GRU', () => {
    const gru = (v: Value): Value => sum(sin(gruCell(x, v, q)))
    for (const f of [(v: Value) => lstm({ x, h: v, c }), gru]) {
      const hess = flat(hessian(f)(h) as Value)
      const size = 12
      expect(hess.length).toBe(size * size)
      for (let a = 0; a < size; a++)
        for (let b = 0; b < a; b++) expect(hess[a * size + b] as number).toBeCloseTo(hess[b * size + a] as number, 10)
    }
  })
})
