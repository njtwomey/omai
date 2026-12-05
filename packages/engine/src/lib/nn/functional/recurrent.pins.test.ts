import { describe, expect, it } from 'vitest'
import { bitExact, bitsPin } from '../../../testing/pins.ts'
import { grad, hessian, jvp, vmap } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import { add, cast, mul, sin, sum, treeLeaves, type Value } from '../../tensor/index.ts'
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

// The recurrent cells are fused into single primitives (a speed fix: review NS-18): nothing a network returns may move. Each case
// below is the hash of every output of a run bit for bit (a -0 and the sign of every zero count) and of the gradient, with respect to
// every parameter and input, of the sum of the sines of those outputs, taken from the chain of operations the cells were made of before
// the change: LSTM, GRU and the tanh and ReLU RNN, with and without each bias, with a projection, stacked and bidirectional with
// padded sequences and dropout, in float32, a cell by itself, a scan of a cell forwards and backwards, and packed sequences.
//
// Retaken with the change: the gradient hashes of the 34 float64 cases that run a sequence (the single steps, float32 and the
// transformation cases kept theirs, and no hash of an output moved). The fused cells give the gradients of the inputs, of the biases
// and of the input weights bit for bit as before, and the hidden-state projection no longer makes a transposed copy of its weight at
// every step. The reverse sweep adds the cotangents that reach a weight used by every step in the order of its depth-first walk, and
// without the per-step copies (one node each) that order is the other way round, so the sum of the steps' terms for the hidden weights
// (`weightHh`, and `weightHr` of a projection) moves in its last bits: at most 1.8e-15 absolute and 3.4e-16 of the leaf's largest
// entry over these cases, in 12% to 53% of that leaf's entries, in a tanh RNN with no fused cell as well as in the others.

const n = (seed: number, shape: number[], scale = 0.5): Value => mul(normal(key(seed), shape), scale)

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

/** The hash of the outputs and of the gradient of the sum of their sines with respect to every leaf of the inputs. */
function pin<P>(inputs: P, run: (p: P) => Value[]): { readonly values: string; readonly gradient: string } {
  const loss = (p: P): Value =>
    run(p)
      .map((y) => sum(sin(y)))
      .reduce((total, s) => add(total, s))
  return { values: bitsPin(run(inputs)), gradient: bitsPin(treeLeaves(grad(loss)(inputs))) }
}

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

const run =
  (
    mode: RecurrentMode,
    options: { bidirectional?: boolean; batchFirst?: boolean; lengths?: number[]; dropout?: number } = {},
  ) =>
  (p: Net): Value[] => {
    const r = recurrent(
      p.input,
      p.layers,
      {
        mode,
        ...(options.bidirectional === true ? { bidirectional: true } : {}),
        ...(options.batchFirst === true ? { batchFirst: true } : {}),
        ...(options.lengths === undefined ? {} : { lengths: options.lengths }),
        ...(options.dropout === undefined ? {} : { dropout: options.dropout, training: true, key: key(99) }),
      },
      p.h0,
      p.c0,
    )
    return [r.output, r.h, ...(r.c === undefined ? [] : [r.c])]
  }

const SMALL = { t: 6, b: 3, i: 4, h: 5 }

// The jvp pin of the cells was retaken after the pairwise order of the tensor sums (TB-22, docs/perf/pairwise-summation.md): with the old
// kernels restored all nine cases pass with the hashes taken from the old chain.
const EXPECTED: Record<string, unknown> = {
  lstm: {
    both: { values: 'c8a86428a36e1470', gradient: 'ddb6c364c5081666' },
    none: { values: 'b044f02c122c3102', gradient: '96e42057b792c6e5' },
    inputBias: { values: 'b665d9921df9986c', gradient: '8678fcd26f88ee3c' },
    hiddenBias: { values: '02bc7ce0d5737c74', gradient: 'a32303cd5dff9dc1' },
    states: { values: 'b4679dd73e418299', gradient: 'd81fd8dde1a48d43' },
    projected: { values: 'b557d4c8eb2c3b14', gradient: 'efe7d0a1f46773b5' },
    batchFirst: { values: 'bf737c46932a5d7a', gradient: 'c4ed29cfac68f87f' },
  },
  gru: {
    both: { values: '478f95f3599026f3', gradient: 'e8427b8b5fb87da7' },
    none: { values: '5114a1c50c377499', gradient: '0ee460a21f5777ca' },
    inputBias: { values: 'e4d616270f931985', gradient: 'ac5c20e58cb468cb' },
    hiddenBias: { values: '5bd6b88f204478e5', gradient: 'ef31cd3643e05a88' },
    states: { values: 'ddb851c31b89b241', gradient: 'ca90fc2ac5d7ad52' },
    batchFirst: { values: 'a631f457cf5af691', gradient: 'b290682df9fdb351' },
  },
  rnn: {
    tanh: { values: 'b30b9bce8c8e406c', gradient: '637b4402b9f00002' },
    relu: { values: '183ecb435e7d0c03', gradient: 'cc62c8f423a97d2e' },
    bidirectional: { values: 'e4f08efd9e5a5e83', gradient: '7bbfef6345271461' },
  },
  stacked: {
    lstm: { values: 'ec663395c39d69f7', gradient: '38a5cf226f8c4e30' },
    lstmStates: { values: '73e346e5182660f9', gradient: 'a6b1743c2de8184a' },
    lstmProjected: { values: 'a873adf8151348b2', gradient: 'add77c9806bb2a68' },
    gru: { values: 'a00cdce3c065cf8b', gradient: '9fe4bb3c979f75fe' },
    gruStates: { values: '9999949831baa280', gradient: '34aeeac8ea72a2b8' },
    lstmDropout: { values: '630b77a7e85ffe0f', gradient: 'd2701a6330c53161' },
    gruDropout: { values: 'bc763ea87e76534c', gradient: 'e4d8d7b1c9b8ee07' },
  },
  float32: {
    lstm: { values: '09ae3305803a25f1', gradient: '551254fd8979d79d' },
    gru: { values: '16f8a05440506cd0', gradient: 'bff420d8409aaa2a' },
    rnn: { values: '08907ec2a8e31b4a', gradient: 'c26dfa11a26b6e73' },
    lstmPadded: { values: '96d078ba10ea3488', gradient: '8dcf92f7972d1163' },
  },
  cells: {
    lstm: { values: '01dcb03e9a1a2768', gradient: 'c456a813a611507d' },
    lstmNoBias: { values: 'cdbaac0824c7f574', gradient: '0b2dff728e3dc3ac' },
    lstmProjected: { values: '7582a554d60d9220', gradient: '3600b32251ae17a0' },
    gru: { values: '1aa2e144ce215010', gradient: '830e0bf2a88cb9ce' },
    gruNoBias: { values: '157b6dd0d6e5ace8', gradient: '3459c9b204b11ef6' },
    gruHiddenBias: { values: 'e468e9239f7807d9', gradient: 'af7e9307bf747847' },
    rnnTanh: { values: 'fa72027337205ec5', gradient: '71ec97d4b0973bcc' },
    rnnRelu: { values: 'd221e1c6619cbd50', gradient: 'fb9ef735177ce0db' },
  },
  scans: {
    lstm: { values: 'e5136a65909cee35', gradient: 'e23f6d14ced14246' },
    lstmReverse: { values: '2763c5f82bed9b9c', gradient: 'e2aa51fac0150782' },
    lstmOutputsOnly: { values: '6b2ee5dbe4a2c0c1', gradient: '70a309ed97a37d9d' },
    lstmStateOnly: { values: '2943d15cf968e44c', gradient: 'f1fd970350656757' },
    gru: { values: '8f90b6f54e4562d5', gradient: '7ecc92617fd1563d' },
    gruReverse: { values: 'eac715631b66d009', gradient: '2123ec262f6823c6' },
  },
  modules: {
    lstmPadded: { values: '621d40bec100c91c', gradient: '6559388311320f15' },
    gruPadded: { values: 'b990ca6f854ea553', gradient: '289ae039e096dd0d' },
    lstmPacked: { values: 'b051a42cabd859e8', gradient: '6559388311320f15' },
    gruPacked: { values: '23e6bd31ec898fbf', gradient: '289ae039e096dd0d' },
    projected: { values: 'a30087c52d5d8ef1', gradient: '1e5f8b299c4d0d3f' },
    lstmUnbatched: { values: 'dcf05cdb750eca8f', gradient: '9d6344e57f56dfcf' },
  },
  transformed: {
    vmap: '971312ee2509437a',
    vmapGrad: 'e8be63b73b573143',
    jvp: '70a08a4fe19f55c1',
    hessian: '79f8c0a05dead3aa',
    gruHessian: '7c34b0cc88f9dfd0',
  },
}

/** Compare the pins of a group of cases with the recorded ones (an unrecorded group fails with its pins in the message). */
function check(actual: unknown, name: string): void {
  const expected = EXPECTED[name]
  if (expected === undefined) throw new Error(`unpinned ${name}: ${JSON.stringify(actual)}`)
  expect(actual).toEqual(expected)
}

describe.skipIf(!bitExact)('the recurrent networks keep their bits', () => {
  it('an LSTM: biases, no biases, one bias, a projection, initial states', () => {
    check(
      {
        both: pin(net('LSTM', 1, SMALL), run('LSTM')),
        none: pin(net('LSTM', 2, SMALL, { bih: false, bhh: false }), run('LSTM')),
        inputBias: pin(net('LSTM', 3, SMALL, { bhh: false }), run('LSTM')),
        hiddenBias: pin(net('LSTM', 4, SMALL, { bih: false }), run('LSTM')),
        states: pin(net('LSTM', 5, SMALL, { states: true }), run('LSTM')),
        projected: pin(net('LSTM', 6, { ...SMALL, h: 6 }, { proj: 3, states: true }), run('LSTM')),
        batchFirst: pin(net('LSTM', 7, { ...SMALL, t: 3, b: 6 }), run('LSTM', { batchFirst: true })),
      },
      'lstm',
    )
  })

  it('a GRU: biases, no biases, one bias, an initial state', () => {
    check(
      {
        both: pin(net('GRU', 11, SMALL), run('GRU')),
        none: pin(net('GRU', 12, SMALL, { bih: false, bhh: false }), run('GRU')),
        inputBias: pin(net('GRU', 13, SMALL, { bhh: false }), run('GRU')),
        hiddenBias: pin(net('GRU', 14, SMALL, { bih: false }), run('GRU')),
        states: pin(net('GRU', 15, SMALL, { states: true }), run('GRU')),
        batchFirst: pin(net('GRU', 16, { ...SMALL, t: 3, b: 6 }), run('GRU', { batchFirst: true })),
      },
      'gru',
    )
  })

  it('a tanh RNN and a ReLU RNN', () => {
    check(
      {
        tanh: pin(net('RNN_TANH', 21, SMALL), run('RNN_TANH')),
        relu: pin(net('RNN_RELU', 22, SMALL, { states: true }), run('RNN_RELU')),
        bidirectional: pin(
          net('RNN_TANH', 23, SMALL, { bidirectional: true, layers: 2 }),
          run('RNN_TANH', { bidirectional: true }),
        ),
      },
      'rnn',
    )
  })

  it('stacked and bidirectional networks over padded sequences, with dropout between the layers', () => {
    const lengths = [6, 3, 1]
    const zeroLength = [6, 0, 2]
    check(
      {
        lstm: pin(
          net('LSTM', 31, SMALL, { layers: 2, bidirectional: true }),
          run('LSTM', { bidirectional: true, lengths }),
        ),
        lstmStates: pin(
          net('LSTM', 32, SMALL, { layers: 2, bidirectional: true, states: true }),
          run('LSTM', { bidirectional: true, lengths: zeroLength }),
        ),
        lstmProjected: pin(
          net('LSTM', 33, { ...SMALL, h: 6 }, { layers: 2, bidirectional: true, proj: 3 }),
          run('LSTM', { bidirectional: true, lengths }),
        ),
        gru: pin(
          net('GRU', 34, SMALL, { layers: 2, bidirectional: true }),
          run('GRU', { bidirectional: true, lengths }),
        ),
        gruStates: pin(net('GRU', 35, SMALL, { layers: 3, states: true }), run('GRU', { lengths: zeroLength })),
        lstmDropout: pin(net('LSTM', 36, SMALL, { layers: 3 }), run('LSTM', { dropout: 0.4 })),
        gruDropout: pin(
          net('GRU', 37, SMALL, { layers: 2, bidirectional: true }),
          run('GRU', { bidirectional: true, dropout: 0.3, lengths }),
        ),
      },
      'stacked',
    )
  })

  it('in float32', () => {
    const to32 = (p: Net): Net => ({
      input: cast(p.input, 'float32'),
      layers: p.layers.map((l) =>
        l.map(
          (c) =>
            Object.fromEntries(
              Object.entries(c).map(([k, v]) => [k, cast(v as Value, 'float32')]),
            ) as unknown as CellParams,
        ),
      ),
      ...(p.h0 === undefined ? {} : { h0: cast(p.h0, 'float32'), c0: cast(p.c0 as Value, 'float32') }),
    })
    check(
      {
        lstm: pin(to32(net('LSTM', 41, SMALL, { states: true })), run('LSTM')),
        gru: pin(to32(net('GRU', 42, SMALL)), run('GRU')),
        rnn: pin(to32(net('RNN_TANH', 43, SMALL)), run('RNN_TANH')),
        lstmPadded: pin(
          to32(net('LSTM', 44, SMALL, { layers: 2, bidirectional: true })),
          run('LSTM', { bidirectional: true, lengths: [6, 3, 1] }),
        ),
      },
      'float32',
    )
  })
})

describe.skipIf(!bitExact)('the cells and scans keep their bits', () => {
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

  it('one step of each cell', () => {
    const lstm = (s: Step): Value[] => lstmCell(s.x, [s.h, s.c], s.p).slice()
    const gru = (s: Step): Value[] => [gruCell(s.x, s.h, s.p)]
    const rnn = (s: Step, f: 'tanh' | 'relu'): Value[] => [rnnCell(s.x, s.h, s.p, f)]
    check(
      {
        lstm: pin(step(51, 4), lstm),
        lstmNoBias: pin(step(52, 4, { bih: false, bhh: false }), lstm),
        lstmProjected: pin(step(53, 4, { proj: 3 }), lstm),
        gru: pin(step(54, 3), gru),
        gruNoBias: pin(step(55, 3, { bih: false, bhh: false }), gru),
        gruHiddenBias: pin(step(56, 3, { bih: false }), gru),
        rnnTanh: pin(step(57, 1), (s) => rnn(s, 'tanh')),
        rnnRelu: pin(step(58, 1), (s) => rnn(s, 'relu')),
      },
      'cells',
    )
  })

  it('a scan of a cell, forwards and backwards, and with an unused output', () => {
    const xs = n(60, [5, 3, 4], 1)
    const lstmStep =
      (p: CellParams) =>
      (carry: [Value, Value], x: Value): readonly [[Value, Value], Value] => {
        const [h, c] = lstmCell(x, carry, p)
        return [[h, c], h]
      }
    const gruStep =
      (p: CellParams) =>
      (h: Value, x: Value): readonly [Value, Value] => {
        const next = gruCell(x, h, p)
        return [next, next]
      }
    const start = { h: n(61, [3, 5]), c: n(62, [3, 5]) }
    const lstmRun =
      (reverse: boolean) =>
      (q: { p: CellParams; h: Value; c: Value; xs: Value }): Value[] => {
        const r = scan(lstmStep(q.p), [q.h, q.c] as [Value, Value], q.xs, { reverse })
        return [r.ys, r.carry[0], r.carry[1]]
      }
    const gruRun =
      (reverse: boolean) =>
      (q: { p: CellParams; h: Value; xs: Value }): Value[] => {
        const r = scan(gruStep(q.p), q.h, q.xs, { reverse })
        return [r.ys, r.carry]
      }
    // Only the outputs of the steps are used: the cell state of the last step gets no cotangent from the carry.
    const outputsOnly = (q: { p: CellParams; h: Value; c: Value; xs: Value }): Value[] => [
      scan(lstmStep(q.p), [q.h, q.c] as [Value, Value], q.xs).ys,
    ]
    const stateOnly = (q: { p: CellParams; h: Value; c: Value; xs: Value }): Value[] => [
      scan(lstmStep(q.p), [q.h, q.c] as [Value, Value], q.xs).carry[1],
    ]
    check(
      {
        lstm: pin({ p: cell(63, 4, 5, 4), ...start, xs }, lstmRun(false)),
        lstmReverse: pin({ p: cell(64, 4, 5, 4, { bhh: false }), ...start, xs }, lstmRun(true)),
        lstmOutputsOnly: pin({ p: cell(65, 4, 5, 4), ...start, xs }, outputsOnly),
        lstmStateOnly: pin({ p: cell(66, 4, 5, 4), ...start, xs }, stateOnly),
        gru: pin({ p: cell(67, 3, 5, 4), h: start.h, xs }, gruRun(false)),
        gruReverse: pin({ p: cell(68, 3, 5, 4, { bih: false }), h: start.h, xs }, gruRun(true)),
      },
      'scans',
    )
  })

  it('the modules over padded and packed sequences, batched and not', () => {
    const lstm = new LSTM(4, 5, { numLayers: 2, bidirectional: true, key: key(70) })
    const gru = new GRU(4, 5, { numLayers: 2, key: key(71) })
    const projected = new LSTM(4, 6, { projSize: 3, key: key(72) })
    const x = n(73, [6, 3, 4], 1)
    const lengths = [6, 3, 1]
    const over =
      (m: LSTM | GRU) =>
      (q: { params: typeof m.params; x: Value }): Value[] => {
        const r = m.apply(q.params, { input: q.x, lengths })
        return [r.output as Value, r.h, ...(r.c === undefined ? [] : [r.c])]
      }
    const packed =
      (m: LSTM | GRU) =>
      (q: { params: typeof m.params; x: Value }): Value[] => {
        const r = m.apply(q.params, packPaddedSequence(q.x, lengths))
        const out = r.output as unknown as { data: Value }
        return [out.data, r.h, ...(r.c === undefined ? [] : [r.c])]
      }
    const unbatched =
      (m: LSTM | GRU) =>
      (q: { params: typeof m.params; x: Value }): Value[] => {
        const r = m.apply(q.params, q.x)
        return [r.output as Value, r.h, ...(r.c === undefined ? [] : [r.c])]
      }
    check(
      {
        lstmPadded: pin({ params: lstm.params, x }, over(lstm)),
        gruPadded: pin({ params: gru.params, x }, over(gru)),
        lstmPacked: pin({ params: lstm.params, x }, packed(lstm)),
        gruPacked: pin({ params: gru.params, x }, packed(gru)),
        projected: pin({ params: projected.params, x }, over(projected)),
        lstmUnbatched: pin({ params: lstm.params, x: n(74, [6, 4], 1) }, unbatched(lstm)),
      },
      'modules',
    )
  })
})

describe.skipIf(!bitExact)('the cells under the other transformations keep their values', () => {
  const p = cell(80, 4, 3, 2)
  const q = cell(81, 3, 3, 2)
  const x = n(82, [4, 2], 1)
  const h = n(83, [4, 3])
  const c = n(84, [4, 3])

  it('vmap over examples, vmap of the gradient, forward mode and the second derivative', () => {
    const lstm = (e: { x: Value; h: Value; c: Value }): Value => {
      const [h2, c2] = lstmCell(e.x, [e.h, e.c], p)
      return add(sum(sin(h2)), sum(mul(c2, 2)))
    }
    const gru = (e: { x: Value; h: Value }): Value => sum(sin(gruCell(e.x, e.h, q)))
    const perExample = vmap((e: { x: Value; h: Value; c: Value }) => lstm({ x: e.x, h: e.h, c: e.c }))
    const batchedGrad = vmap(grad(lstm))
    const forward = jvp(
      (e: { x: Value; h: Value; c: Value }) => lstm(e),
      { x, h, c },
      { x: n(85, [4, 2]), h: n(86, [4, 3]), c: n(87, [4, 3]) },
    )
    const curvature = hessian((v: Value) => lstm({ x, h: v, c }))(h)
    const gruCurvature = hessian((v: Value) => gru({ x, h: v }))(h)
    const hashes = {
      vmap: bitsPin([perExample({ x: x, h, c })]),
      vmapGrad: bitsPin(treeLeaves(batchedGrad({ x, h, c }))),
      jvp: bitsPin([forward.out, forward.tangent]),
      hessian: bitsPin([curvature]),
      gruHessian: bitsPin([gruCurvature]),
    }
    check(hashes, 'transformed')
  })
})
