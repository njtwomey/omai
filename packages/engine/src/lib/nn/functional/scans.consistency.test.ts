// The scans take their time steps (and chunks) from one split of each input instead of one slice a step, and the long convolutions are
// computed without the Toeplitz tensor. Whatever the route, each scan is its definition (a loop over the steps, a sum over the lags), the
// forms of one computation agree in value and in gradient, and a start state or its absence changes only what it should.

import { describe, expect, it } from 'vitest'
import { expectClose } from '../../../testing/close.ts'
import { checkPrimitive, grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  concat,
  exp,
  eye,
  mul,
  neg,
  reshape,
  sliceAxis,
  sum,
  tile,
  toFlat,
  treeLeaves,
  type Value,
} from '../../tensor/index.ts'
import { decayedLinearAttention, wkv } from './linear-recurrent.ts'
import {
  causalConvolution,
  channelCausalConvolution,
  deltaRule,
  linearRecurrence,
  lruInit,
  lruScan,
  selectiveScan,
  ssd,
  ssmRecurrence,
} from './state-space.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const positive = (seed: number, shape: number[]): Value => exp(mul(n(seed, shape), 0.3))
const negative = (seed: number, shape: number[]): Value => neg(positive(seed, shape))
const flat = (v: Value): number[] => Array.from(toFlat(v))

/** The gradients, leaf by leaf, of the sum of the squares of every output of `run` (squares, so no output is a plain sum). */
function gradients<P>(run: (p: P) => Value[], inputs: P): Value[] {
  const loss = (p: P): Value =>
    run(p)
      .map((y) => sum(mul(y, y)))
      .reduce((a, b) => add(a, b))
  return treeLeaves(grad(loss)(inputs))
}

function agree(a: Value[], b: Value[], tol: number): void {
  expect(a.length).toBe(b.length)
  for (const [i, v] of a.entries()) expectClose(flat(v), flat(b[i] as Value), tol)
}

describe('the long convolutions are the sum over the lags', () => {
  /** y_t = sum_{s <= t} K_s u_{t-s} + d u_t, for one row, as the definition says. */
  function causal(u: number[], kernel: number[], d: number): number[] {
    return u.map((_, t) => {
      let total = d * (u[t] as number)
      for (let s = 0; s < kernel.length && s <= t; s++) total += (kernel[s] as number) * (u[t - s] as number)
      return total
    })
  }

  it.each([
    ['one row, the kernel as long as the row', [12], 12],
    ['several rows, a short kernel', [3, 12], 5],
    ['leading axes that share the kernel', [2, 3, 10], 10],
  ] as const)('causalConvolution: %s', (_name, shape, taps) => {
    const u = n(81, [...shape])
    const kernel = n(82, [taps])
    const d = n(83, [])
    const got = flat(causalConvolution(u, kernel, d))
    const len = shape[shape.length - 1] as number
    const rows = flat(u).length / len
    for (let r = 0; r < rows; r++) {
      const want = causal(flat(u).slice(r * len, (r + 1) * len), flat(kernel), flat(d)[0] as number)
      expectClose(got.slice(r * len, (r + 1) * len), want, 1e-12)
    }
  })

  it.each([
    ['the kernel as long as the sequence', [2, 12, 3], [3, 12]],
    ['a shorter kernel', [3, 12, 2], [2, 4]],
    ['one tap', [2, 6, 2], [2, 1]],
    ['one example', [1, 9, 4], [4, 9]],
  ] as const)('channelCausalConvolution: %s', (_name, us, ks) => {
    const u = n(91, [...us])
    const kernel = n(92, [...ks])
    const got = flat(channelCausalConvolution(u, kernel))
    const [b, l, h] = us
    const x = flat(u)
    const k = flat(kernel)
    const taps = ks[1] as number
    for (let e = 0; e < b; e++)
      for (let t = 0; t < l; t++)
        for (let c = 0; c < h; c++) {
          let total = 0
          for (let s = 0; s < taps && s <= t; s++)
            total += (k[c * taps + s] as number) * (x[(e * l + t - s) * h + c] as number)
          expect(got[(e * l + t) * h + c] as number).toBeCloseTo(total, 11)
        }
  })

  it('both are differentiable: the gradients pass finite differences', () => {
    const ok = (f: (...xs: Value[]) => Value, xs: Value[]): void => {
      expect(checkPrimitive(f, xs, { rtol: 1e-5, atol: 1e-7 }).failures).toEqual([])
    }
    ok((u, k, d) => causalConvolution(u, k, d), [n(1, [2, 7]), n(2, [4]), n(3, [])])
    ok((u, k) => channelCausalConvolution(u, k), [n(4, [2, 6, 2]), n(5, [2, 3])])
  })
})

describe('the linear recurrence', () => {
  /** h_t = a_t h_{t-1} + b_t as the definition says, for every column of a [T, C] input. */
  function loop(a: number[][], b: number[][], h0: number[]): number[][] {
    let h = h0
    return b.map((row, t) => {
      h = row.map((bt, c) => ((a[t] as number[])[c] as number) * (h[c] as number) + bt)
      return h
    })
  }
  const rows = (v: Value, t: number, c: number): number[][] => {
    const x = flat(v)
    return Array.from({ length: t }, (_, i) => x.slice(i * c, (i + 1) * c))
  }

  it('is the loop of its definition, with and without a start', () => {
    const a = mul(positive(11, [9, 6]), 0.5)
    const b = n(12, [9, 6])
    const h0 = n(13, [6])
    expectClose(flat(linearRecurrence(a, b, h0)), loop(rows(a, 9, 6), rows(b, 9, 6), flat(h0)).flat(), 1e-12)
    expectClose(
      flat(linearRecurrence(a, b)),
      loop(
        rows(a, 9, 6),
        rows(b, 9, 6),
        flat(h0).map(() => 0),
      ).flat(),
      1e-12,
    )
  })

  it('one decay for every step is the decay repeated at every step, in value and in gradient', () => {
    const shared = mul(positive(14, [1, 3, 2]), 0.5)
    const input = { a: shared, b: n(15, [9, 3, 2]), h0: n(16, [3, 2]) }
    const once = (p: typeof input): Value[] => [linearRecurrence(p.a, p.b, p.h0)]
    const repeated = (p: typeof input): Value[] => [linearRecurrence(tile(p.a, [9, 1, 1]), p.b, p.h0)]
    agree(once(input), repeated(input), 1e-13)
    agree(gradients(once, input), gradients(repeated, input), 1e-10)
  })

  it('a start state is the first input: starting from h0 equals a zero start with a_0 h0 added to b_0', () => {
    const a = mul(positive(17, [6, 4]), 0.5)
    const b = n(18, [6, 4])
    const h0 = n(19, [4])
    const first = add(sliceAxis(b, 0, 0, 1), mul(sliceAxis(a, 0, 0, 1), reshape(h0, [1, 4])))
    const shifted = linearRecurrence(a, concat([first, sliceAxis(b, 0, 1, 6)], 0))
    expectClose(flat(linearRecurrence(a, b, h0)), flat(shifted), 1e-12)
  })

  it('the gradients pass finite differences', () => {
    expect(
      checkPrimitive(
        (a, b, h0) => linearRecurrence(a, b, h0),
        [mul(positive(20, [4, 3]), 0.5), n(21, [4, 3]), n(22, [3])],
        {
          rtol: 1e-5,
          atol: 1e-7,
        },
      ).failures,
    ).toEqual([])
  })
})

describe('the state-space scans', () => {
  it('the diagonal and the dense recurrences agree when the dense matrix is diagonal', () => {
    const a = positive(31, [4])
    const b = n(32, [4])
    const c = n(33, [4])
    const u = n(34, [9])
    const d = n(35, [])
    const dense = mul(reshape(a, [4, 1]), eye(4))
    expectClose(flat(ssmRecurrence({ a, b }, c, u, d)), flat(ssmRecurrence({ a: dense, b }, c, u, d)), 1e-12)
  })

  it('the recurrence is x_t = A x_{t-1} + B u_t, y_t = C x_t + D u_t for a one-state system', () => {
    // a = 0.5, b = 2, c = 3, d = 1: x_t = 0.5 x_{t-1} + 2 u_t, y_t = 3 x_t + u_t, for u = [1, 0, 2].
    const y = flat(ssmRecurrence({ a: [0.5], b: [2] }, [3], [1, 0, 2], 1))
    const x = [2, 1, 4.5]
    expectClose(y, [3 * (x[0] as number) + 1, 3 * (x[1] as number) + 0, 3 * (x[2] as number) + 2], 1e-14)
  })

  it('the selective scan with and without a start, skip and gate: gradients are finite-difference exact', () => {
    const input = {
      x: n(21, [1, 4, 2]),
      dt: positive(22, [1, 4, 2]),
      a: negative(23, [2, 3]),
      b: n(24, [1, 4, 3]),
      c: n(25, [1, 4, 3]),
      d: n(26, [2]),
      z: n(27, [1, 4, 2]),
      h0: n(28, [1, 2, 3]),
    }
    expect(
      checkPrimitive(
        (x, dt, a, b, c, d, z, h0) => selectiveScan({ x, dt, a, b, c, d, z, h0 }).y,
        [input.x, input.dt, input.a, input.b, input.c, input.d, input.z, input.h0],
        { rtol: 1e-5, atol: 1e-7 },
      ).failures,
    ).toEqual([])
  })

  it('without a start the state is zero: the scan equals the scan from an explicit zero state', () => {
    const base = {
      x: n(21, [2, 9, 3]),
      dt: positive(22, [2, 9, 3]),
      a: negative(23, [3, 4]),
      b: n(24, [2, 9, 4]),
      c: n(25, [2, 9, 4]),
    }
    const zero = mul(n(28, [2, 3, 4]), 0)
    const a = selectiveScan(base)
    const b = selectiveScan({ ...base, h0: zero })
    expectClose(flat(a.y), flat(b.y), 1e-14)
    expectClose(flat(a.state), flat(b.state), 1e-14)
  })

  it('the three forms of the dual agree in outputs, states and gradients, the chunks not dividing the length', () => {
    const input = {
      x: n(31, [2, 11, 2, 3]),
      dt: positive(32, [2, 11, 2]),
      a: negative(33, [2]),
      b: n(34, [2, 11, 4]),
      c: n(35, [2, 11, 4]),
      h0: n(36, [2, 2, 3, 4]),
    }
    const form =
      (f: 'recurrent' | 'quadratic' | 'chunked', chunk: number) =>
      (p: typeof input): Value[] => {
        const r = ssd(p, f, chunk)
        return [r.y, r.state]
      }
    const reference = form('recurrent', 4)
    for (const other of [form('quadratic', 4), form('chunked', 4), form('chunked', 1), form('chunked', 20)]) {
      agree(other(input), reference(input), 1e-10)
      agree(gradients(other, input), gradients(reference, input), 1e-8)
    }
  })

  it('the delta rule: gradients are finite-difference exact, and a zero start equals none', () => {
    const q = n(41, [1, 5, 3])
    const k = n(42, [1, 5, 3])
    const v = n(43, [1, 5, 2])
    const beta = mul(positive(44, [1, 5]), 0.3)
    const s0 = n(45, [1, 2, 3])
    expect(
      checkPrimitive((a, b, c, d, e) => deltaRule(a, b, c, d, e).output, [q, k, v, beta, s0], {
        rtol: 1e-5,
        atol: 1e-7,
      }).failures,
    ).toEqual([])
    const bare = deltaRule(q, k, v, beta)
    const zero = deltaRule(q, k, v, beta, mul(s0, 0))
    expectClose(flat(bare.output), flat(zero.output), 1e-14)
  })

  it('the LRU scan: a zero start equals none, and gradients are finite-difference exact in the input and the state', () => {
    const params = lruInit(key(51), 4, 3)
    const u = n(52, [2, 5, 3])
    const re = n(53, [2, 4])
    const im = n(54, [2, 4])
    const bare = lruScan(params, u)
    const zero = lruScan(params, u, { re: mul(re, 0), im: mul(im, 0) })
    expectClose(flat(bare.y), flat(zero.y), 1e-14)
    expect(
      checkPrimitive((x, r, i) => lruScan(params, x, { re: r, im: i }).y, [u, re, im], { rtol: 1e-5, atol: 1e-7 })
        .failures,
    ).toEqual([])
  })
})

describe('the linear-attention scans', () => {
  const base = { q: n(61, [2, 2, 7, 3]), k: n(62, [2, 2, 7, 3]), v: n(63, [2, 2, 7, 4]), state: n(64, [2, 2, 3, 4]) }
  const scalar = { ...base, logDecay: neg(positive(65, [2, 2, 7])) }
  const vector = { ...base, logDecay: neg(positive(66, [2, 2, 7, 3])) }
  const run =
    (form: 'recurrent' | 'chunked', chunk: number) =>
    (p: typeof base & { logDecay?: Value }): Value[] => {
      const r = decayedLinearAttention(p, form, chunk)
      return [r.output, r.state]
    }

  it.each([
    ['no decay', base],
    ['one decay for each head', scalar],
    ['one decay for each key dimension', vector],
  ] as const)('the chunked form is the recurrent form in value and gradient: %s', (_name, input) => {
    agree(run('chunked', 3)(input), run('recurrent', 3)(input), 1e-10)
    agree(gradients(run('chunked', 3), input), gradients(run('recurrent', 3), input), 1e-8)
  })

  it('a decay of zero in the log (no forgetting) is the plain causal sum of the outputs', () => {
    const zero = { ...base, logDecay: mul(neg(positive(65, [2, 2, 7])), 0) }
    agree(run('recurrent', 3)(zero), run('recurrent', 3)(base), 1e-12)
  })

  it('the WKV recurrence: gradients are finite-difference exact', () => {
    const input = { k: n(71, [1, 5, 2]), v: n(72, [1, 5, 2]), w: positive(73, [2]), u: n(74, [2]) }
    expect(
      checkPrimitive((k, v, w, u) => wkv(k, v, w, u).output, [input.k, input.v, input.w, input.u], {
        rtol: 1e-5,
        atol: 1e-7,
      }).failures,
    ).toEqual([])
  })
})
