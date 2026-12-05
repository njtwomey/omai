import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { RUNS } from '../../../testing/arbitrary.ts'
import { expectConformant } from '../../../testing/check.ts'
import { grad, vmap } from '../../autodiff/index.ts'
import { sos as makeSos, tf, zpk } from '../../systems/index.ts'
import {
  mul,
  reshape,
  sin,
  sliceAxis,
  squeeze,
  stack,
  sum,
  tensor,
  toArray,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import * as S from '../index.ts'
import { iir } from './_iir.ts'

const x = tensor([0.3, -1.2, 0.8, 2.1, -0.4, 0.9, 1.5, -0.7])

describe('lfilter derivatives', () => {
  it('passes the conformance check in the signal, coefficients and initial state', () => {
    const b = tensor([0.4, 0.2, -0.1])
    const a = tensor([1.1, -0.5, 0.2])
    expectConformant((bb, aa, xx) => S.lfilter(bb, aa, xx), [b, a, x])
    expectConformant((bb, aa, xx, zi) => S.lfilter(bb, aa, xx, { zi }).y, [b, a, x, tensor([0.3, -0.2])])
    expectConformant((bb, aa, xx, zi) => S.lfilter(bb, aa, xx, { zi }).zf, [b, a, x, tensor([0.3, -0.2])])
    expectConformant((bb, aa, xx, zi) => S.lfilter(bb, aa, xx, { zi }).zf, [b, a, tensor([1, 2]), tensor([0.3, -0.2])])
  })

  it('has second derivatives', () => {
    const f = (a: Value): Value => sum(S.lfilter([1], a, x))
    expectConformant((a) => grad(f)(a), [tensor([1, -0.4])])
  })

  it('vectorises over signals', () => {
    const rows = tensor([
      [1, 0, 0, 0],
      [0, 1, 2, 3],
    ])
    const batched = vmap((r: Value) => S.lfilter([1, 1], [1, -0.5], r))(rows) as Value
    const looped = stack([S.lfilter([1, 1], [1, -0.5], [1, 0, 0, 0]), S.lfilter([1, 1], [1, -0.5], [0, 1, 2, 3])])
    expect(toArray(batched)).toEqual(toArray(looped))
  })

  it('differentiates the composed filters', () => {
    const sos = tensor([
      [0.2, 0.4, 0.2, 1, -0.3, 0.1],
      [1, -1, 0, 1, -0.2, 0],
    ])
    expectConformant((s, xx) => S.sosfilt(s, xx), [sos, x])
    expectConformant((bb, aa, xx) => S.filtfilt(bb, aa, xx, { padlen: 3 }), [tensor([0.5, 0.5]), tensor([1, -0.3]), x])
    expectConformant((bb, xx) => S.filtfilt(bb, [1, -0.3], xx, { method: 'gust' }), [tensor([0.5, 0.5]), x])
    expectConformant((xx) => S.sosfiltfilt(sos, xx, { padlen: 2 }), [x])
    expectConformant((xx) => S.savgolFilter(xx, 5, 2), [x])
    expectConformant((xx) => S.medfilt(xx, 3), [x])
    expectConformant((bb, aa) => S.lfilterZi(bb, aa), [tensor([0.5, 0.2]), tensor([1, -0.3])])
  })
})

describe('filter identities', () => {
  it('splits a signal: filtering in two pieces with states equals filtering at once', () => {
    fc.assert(
      fc.property(
        fc.array(fc.double({ min: -2, max: 2, noNaN: true }), { minLength: 6, maxLength: 12 }),
        fc.integer({ min: 1, max: 5 }),
        (xs, cut) => {
          const b = [0.3, 0.2, 0.1]
          const a = [1, -0.4, 0.1]
          const whole = toFlat(S.lfilter(b, a, xs))
          const first = S.lfilter(b, a, xs.slice(0, cut), { zi: [0, 0] })
          const second = S.lfilter(b, a, xs.slice(cut), { zi: first.zf })
          const joined = [...toFlat(first.y), ...toFlat(second.y)]
          joined.forEach((v, i) => {
            expect(v).toBeCloseTo(whole[i] ?? 0, 10)
          })
        },
      ),
      { numRuns: RUNS },
    )
  })

  it('agrees across representations and with lfiltic', () => {
    const b = [0.2, 0.3]
    const a = [1, -0.5]
    const xs = [1, 2, -1, 0.5, 3]
    const direct = toFlat(S.lfilter(b, a, xs))
    const viaSystem = toFlat(S.applyFilter(tf([0.2, 0.3], [1, -0.5], { dt: 1 }), xs))
    for (const [i, v] of viaSystem.entries()) expect(v).toBeCloseTo(direct[i] ?? 0, 12)
    const viaZpk = toFlat(S.applyFilter(zpk([-1.5], [0.5], 0.2, { dt: 1 }), xs))
    for (const [i, v] of viaZpk.entries()) expect(v).toBeCloseTo(direct[i] ?? 0, 12)
    const viaSos = toFlat(S.applyFilter(makeSos([[0.2, 0.3, 0, 1, -0.5, 0]], { dt: 1 }), xs))
    for (const [i, v] of viaSos.entries()) expect(v).toBeCloseTo(direct[i] ?? 0, 12)
    // Continue a filtering from its past outputs and inputs.
    const head = toFlat(S.lfilter(b, a, xs.slice(0, 3)))
    const zi = S.lfiltic(b, a, [head[2] ?? 0], [xs[2] ?? 0])
    const tail = toFlat(S.lfilter(b, a, xs.slice(3), { zi }).y)
    for (const [i, v] of tail.entries()) expect(v).toBeCloseTo(direct[3 + i] ?? 0, 12)
    expect(() => S.lfilter([1], [0, 1], xs)).toThrow()
    expect(() => S.applyFilter(tf([1], [1, 1]), xs)).toThrow()
    expect(() => S.filtfilt(b, a, [1, 2, 3])).toThrow()
  })
})

// The gradients of the examples added in order from zero, as the per-example loop of vmap added them.
function inOrder(vs: readonly Value[]): number[] {
  const acc = new Float64Array(toFlat(vs[0] as Value).length)
  for (const v of vs)
    toFlat(v).forEach((x, j) => {
      acc[j] = (acc[j] as number) + x
    })
  return Array.from(acc)
}

// The batch rule of the filtering primitive (autodiff review AT-9): the signals of a batch filtered as one stack of rows,
// with the values and gradients of the per-example loop, bit for bit (the gradient of shared coefficients adds each
// example's sum in order, as the loop did).
describe('lfilter under vmap', () => {
  const b = tensor([0.5, 0.3, 0.1])
  const a = tensor([1, -0.4, 0.2])
  const xs = tensor([
    [0.5, -1.25, 2, 3, -0.75, 0.125, 1.5, 4],
    [-2.5, 1.5, 0.25, 0.875, -3, 1, 2.25, -6],
    [1e-3, 40, -0.5, 7, 0.0625, -11, 3.5, 0.75],
  ])
  const row = (v: Value, i: number): Value => squeeze(sliceAxis(v, 0, i, i + 1), 0)
  const each = (f: (i: number) => Value): Value[] => [0, 1, 2].map(f)
  it('filters a batch of signals as the loop did', () => {
    expect(toFlat(vmap((x: Value) => S.lfilter(b, a, x))(xs))).toEqual(
      toFlat(stack(each((i) => S.lfilter(b, a, row(xs, i))))),
    )
    const pairs = reshape(stack([xs, mul(xs, 2)]), [2, 3, 8])
    const nested = vmap((x: Value) => S.lfilter(b, a, x))(pairs)
    expect(toFlat(nested)).toEqual(toFlat(stack([S.lfilter(b, a, xs), S.lfilter(b, a, mul(xs, 2))])))
    const filters = stack([b, mul(b, 2), mul(b, -1)])
    const x0 = row(xs, 0)
    expect(toFlat(vmap((bb: Value) => S.lfilter(bb, a, x0))(filters))).toEqual(
      toFlat(stack(each((i) => S.lfilter(row(filters, i), a, x0)))),
    )
  })
  it('gives the gradients of the loop, for the signals and for shared coefficients', () => {
    const loss = (bb: Value, aa: Value, x: Value): Value => sum(sin(S.lfilter(bb, aa, x)))
    const perRow = vmap((x: Value) => grad((u: Value) => loss(b, a, u))(x))(xs)
    expect(toFlat(perRow)).toEqual(toFlat(stack(each((i) => grad((u: Value) => loss(b, a, u))(row(xs, i))))))
    // The filter itself: the coefficients' cotangents are the examples' added in order.
    const filter = (bb: Value, aa: Value, x: Value): Value => sum(sin(iir(bb, aa, reshape(x, [1, 8]))))
    const gb = grad((bb: Value) => sum(vmap((x: Value) => filter(bb, a, x))(xs)))(b)
    expect(Array.from(toFlat(gb))).toEqual(inOrder(each((i) => grad((bb: Value) => filter(bb, a, row(xs, i)))(b))))
    const ga = grad((aa: Value) => sum(vmap((x: Value) => filter(b, aa, x))(xs)))(a)
    expect(Array.from(toFlat(ga))).toEqual(inOrder(each((i) => grad((aa: Value) => filter(b, aa, row(xs, i)))(a))))
    // lfilter normalises the coefficients once for every example: printed from the engine before the batch rule.
    expect(Array.from(toFlat(grad((bb: Value) => sum(vmap((x: Value) => loss(bb, a, x))(xs)))(b)))).toEqual([
      15.708647461799126, 20.277775472828882, -6.8835516076311345,
    ])
    expect(Array.from(toFlat(grad((aa: Value) => sum(vmap((x: Value) => loss(b, aa, x))(xs)))(a)))).toEqual([
      -15.375595101679645, -1.690869656531858, 7.249730135408939,
    ])
  })
})
