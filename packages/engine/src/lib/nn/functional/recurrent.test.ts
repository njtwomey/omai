import { describe, expect, it } from 'vitest'
import { bitExact } from '../../../testing/pins.ts'
import { checkPrimitive, grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import { add, mul, sin, sliceAxis, sum, tanh, toArray, toFlat, treeLeaves, type Value } from '../../tensor/index.ts'
import * as NN from '../index.ts'
import {
  gruCell,
  lengthsFromMask,
  lstmCell,
  packedLengths,
  packPaddedSequence,
  padPackedSequence,
  recurrent,
  rnnCell,
  scan,
} from './recurrent.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const ok = (f: (...xs: Value[]) => Value, xs: Value[]): void => {
  expect(checkPrimitive(f, xs, { rtol: 1e-5, atol: 1e-7 }).failures).toEqual([])
}

describe('recurrent gradients', () => {
  it('cells pass the conformance check', () => {
    ok(
      (x, h, wi, wh, b) => rnnCell(x, h, { weightIh: wi, weightHh: wh, biasIh: b }),
      [n(0, [2, 3]), n(1, [2, 2]), n(2, [2, 3]), n(3, [2, 2]), n(4, [2])],
    )
    ok(
      (x, h, c, wi, wh) => lstmCell(x, [h, c], { weightIh: wi, weightHh: wh })[0],
      [n(5, [1, 2]), n(6, [1, 2]), n(7, [1, 2]), n(8, [8, 2]), n(9, [8, 2])],
    )
    ok(
      (x, h, wi, wh, bh) => gruCell(x, h, { weightIh: wi, weightHh: wh, biasHh: bh }),
      [n(10, [1, 2]), n(11, [1, 2]), n(12, [6, 2]), n(13, [6, 2]), n(14, [6])],
    )
  })

  it('a bidirectional GRU over padded sequences passes the conformance check', () => {
    const p = { weightIh: n(15, [6, 2]), weightHh: n(16, [6, 2]) }
    ok((x) => recurrent(x, [[p, p]], { mode: 'GRU', bidirectional: true, lengths: [3, 1] }).output, [n(17, [3, 2, 2])])
  })
})

describe('recurrent behaviour', () => {
  it('scans forwards and backwards', () => {
    const xs = [[1], [2], [3]]
    const back = scan((c: Value, x: Value) => [x, c] as const, n(0, [1]), xs, { reverse: true })
    expect(toArray(back.carry)).toEqual([1])
    expect(toFlat(sliceAxis(back.ys, 0, 0, 2))).toEqual([2, 3])
  })

  it('steps past a sequence length leave the state alone and output zeros', () => {
    const p = { weightIh: n(1, [3, 2]), weightHh: n(2, [3, 3]) }
    const x = n(3, [4, 1, 2])
    const short = recurrent(x, [[p]], { mode: 'RNN_TANH', lengths: [2] })
    const cut = recurrent(sliceAxis(x, 0, 0, 2), [[p]], { mode: 'RNN_TANH' })
    expect(toFlat(short.h)).toEqual(toFlat(cut.h))
    expect(toFlat(sliceAxis(short.output, 0, 2, 4)).every((v) => v === 0)).toBe(true)
    expect(() => recurrent(x, [[p]], { mode: 'RNN_TANH', lengths: [9] })).toThrow()
    expect(() => recurrent(x, [[p, p]], { mode: 'RNN_TANH' })).toThrow()
  })

  it('packs and unpacks variable-length batches', () => {
    const x = n(4, [4, 3, 2])
    const packed = packPaddedSequence(x, [2, 4, 1])
    expect(packed.batchSizes).toEqual([3, 2, 1, 1])
    expect(packed.sortedIndices).toEqual([1, 0, 2])
    expect(packedLengths(packed)).toEqual([2, 4, 1])
    const { padded, lengths } = padPackedSequence(packed, { batchFirst: true, totalLength: 5 })
    expect(padded.shape).toEqual([3, 5, 2])
    expect(lengths).toEqual([2, 4, 1])
    expect(() => packPaddedSequence(x, [2, 4, 1], { enforceSorted: true })).toThrow()
    expect(
      lengthsFromMask([
        [true, true, false],
        [true, false, false],
      ]),
    ).toEqual([2, 1])
  })

  it('modules: dropout between layers needs a key, unbatched inputs work', () => {
    const lstm = new NN.LSTM(2, 3, { numLayers: 2, dropout: 0.5, key: key(0) })
    expect(() => lstm.forward(n(5, [4, 1, 2]))).toThrow()
    expect(lstm.forward(n(5, [4, 1, 2]), { key: key(1) }).output).toBeDefined()
    const gru = new NN.GRU(2, 3, { key: key(2) }).eval()
    const r = gru.forward(n(6, [4, 2]))
    expect((r.output as Value).shape).toEqual([4, 3])
    expect(r.h.shape).toEqual([1, 3])
    expect(new NN.RNN(2, 3, { bidirectional: true }).outputShape([4, 1, 2])).toEqual([4, 1, 6])
    expect(() => new NN.RNNBase('GRU', 2, 3, { projSize: 1 })).toThrow()
    expect(new NN.LSTMCell(2, 3).forward(n(7, [2]))[0].shape).toEqual([3])
  })
})

describe.skipIf(!bitExact)('recurrent gradients keep their values', () => {
  // FNV-1a over the bytes of every element, with -0 read as +0: the time steps and the gates are now split by one
  // operation each (a -0 in a cotangent may stay -0, decided 2026-11-28), and every other bit is that of the slices.
  const digest = (xs: readonly Value[]): string => {
    let h = 0xcbf29ce484222325n
    const bytes = new Uint8Array(8)
    const view = new DataView(bytes.buffer)
    for (const x of xs) {
      for (const v of toFlat(x)) {
        view.setFloat64(0, v === 0 ? 0 : v)
        for (const b of bytes) h = BigInt.asUintN(64, (h ^ BigInt(b)) * 0x100000001b3n)
      }
    }
    return h.toString(16)
  }
  const cell = (seed: number, gates: number, hidden: number, inputs: number) => ({
    weightIh: n(seed, [gates * hidden, inputs]),
    weightHh: n(seed + 1, [gates * hidden, hidden]),
    biasIh: n(seed + 2, [gates * hidden]),
    biasHh: n(seed + 3, [gates * hidden]),
  })

  // The digests were taken from the slices per step and per gate, before the split primitive. The first two were retaken (2026-12-05)
  // when the cells became primitives and the hidden-state product stopped making a transposed copy of the weight at every step: the
  // gradients of the inputs, biases and input weights are the same bits, the sum over the steps for the hidden weights moves in its
  // last bits (see recurrent.pins.test.ts). The third digest, a scan of tanh with no cell, is the old one.
  it('a padded two-layer bidirectional LSTM, a GRU and a reversed scan', () => {
    const lstm = {
      input: n(1, [5, 3, 4]),
      layers: [
        [cell(10, 4, 3, 4), cell(20, 4, 3, 4)],
        [cell(30, 4, 3, 6), cell(40, 4, 3, 6)],
      ],
    }
    const lossLstm = (p: typeof lstm): Value => {
      const r = recurrent(p.input, p.layers, { mode: 'LSTM', bidirectional: true, lengths: [5, 3, 1] })
      return add(add(sum(sin(r.output)), sum(r.h)), sum(mul(r.c as Value, 0.5)))
    }
    expect(digest(treeLeaves(grad(lossLstm)(lstm)))).toBe('3763fd27214f47ca')
    const gru = { input: n(2, [4, 2, 3]), layers: [[cell(50, 3, 2, 3)]] }
    const lossGru = (p: typeof gru): Value => sum(sin(recurrent(p.input, p.layers, { mode: 'GRU' }).output))
    expect(digest(treeLeaves(grad(lossGru)(gru)))).toBe('bcbd28bfa67a3f7e')
    const step = (c: Value, x: Value): [Value, Value] => {
      const s = tanh(add(mul(c, 0.9), x))
      return [s, mul(s, s)]
    }
    const lossScan = (v: Value): Value => sum(scan(step, n(4, [2]), v, { reverse: true }).ys)
    expect(digest([grad(lossScan)(n(3, [6, 2]))])).toBe('4583b452c9d26b59')
  })
})
