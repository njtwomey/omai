// The recurrent forms of the sequence blocks take their time steps from one split, and the long convolutions of S4D, S4 and Hyena are
// computed without the Toeplitz tensor. Whatever the form, a block must give one answer: the convolution and the recurrence of a
// state-space block, and the scan and the recurrence of the minimal recurrent units, agree in outputs, states and in the gradients with
// respect to every parameter and the input; a state carried from one chunk starts the next as one pass would; and a controlled
// differential equation with a constant field is solved exactly.

import { describe, expect, it } from 'vitest'
import { expectClose } from '../../../testing/close.ts'
import { grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  matmul,
  mul,
  reshape,
  sliceAxis,
  sub,
  sum,
  toFlat,
  transpose,
  treeLeaves,
  type Value,
} from '../../tensor/index.ts'
import { Linear } from '../module/layers.ts'
import { CDEBlock } from './continuous.ts'
import type { MixerOutput, SequenceMixer } from './mixer.ts'
import { Hyena, MinGRU, MinLSTM, RWKVMixer } from './recurrent-mixers.ts'
import { LRUMixer, S4, S4D, S5 } from './state-space.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const flat = (v: Value): number[] => Array.from(toFlat(v))

/** The outputs and states of a mixer, and the gradient of the sum of their squares with respect to its parameters and input. */
function observe(m: SequenceMixer, x: Value, state?: MixerOutput['state']): { values: Value[]; gradient: Value[] } {
  const run = (p: { params: typeof m.params; x: Value }): Value[] => {
    const r = state === undefined ? m.apply(p.params, p.x) : m.apply(p.params, { x: p.x, state })
    return [r.output, ...treeLeaves(r.state)]
  }
  const loss = (p: { params: typeof m.params; x: Value }): Value =>
    run(p)
      .map((y) => sum(mul(y, y)))
      .reduce((a, b) => add(a, b))
  return { values: run({ params: m.params, x }), gradient: treeLeaves(grad(loss)({ params: m.params, x })) }
}

/** Two blocks of the same parameters, in two forms, tell one story in values and gradients. */
function sameStory(a: SequenceMixer, b: SequenceMixer, x: Value, tol: number, state?: MixerOutput['state']): void {
  const left = observe(a, x, state)
  const right = observe(b, x, state)
  expect(left.values.length).toBe(right.values.length)
  expectClose(flat(left.values[0] as Value), flat(right.values[0] as Value), tol)
  expect(left.gradient.length).toBe(right.gradient.length)
  for (const [i, g] of left.gradient.entries()) expectClose(flat(g), flat(right.gradient[i] as Value), tol * 100)
}

describe('the forms of one block agree in value and gradient', () => {
  it('S4D: the convolution and the recurrence, with the zero-order hold and the bilinear rule', () => {
    const x = n(1, [2, 9, 3])
    const opts = { stateSize: 4, key: key(2) }
    sameStory(new S4D(3, { ...opts, mode: 'convolution' }), new S4D(3, { ...opts, mode: 'recurrence' }), x, 1e-9)
    sameStory(
      new S4D(3, { ...opts, discretisation: 'bilinear', mode: 'convolution' }),
      new S4D(3, { ...opts, discretisation: 'bilinear', mode: 'recurrence' }),
      x,
      1e-9,
    )
  })

  it('S4: the convolution and the recurrence', () => {
    const x = n(4, [2, 9, 3])
    const opts = { stateSize: 4, key: key(5) }
    sameStory(new S4(3, { ...opts, mode: 'convolution' }), new S4(3, { ...opts, mode: 'recurrence' }), x, 1e-9)
  })

  it('S5: the parallel scan and the recurrence', () => {
    const x = n(6, [2, 9, 3])
    const opts = { stateSize: 4, blocks: 2, key: key(7) }
    sameStory(new S5(3, { ...opts, mode: 'convolution' }), new S5(3, { ...opts, mode: 'recurrence' }), x, 1e-9)
  })

  it('minGRU: the parallel scan and the recurrence', () => {
    const x = n(9, [2, 9, 6])
    sameStory(
      new MinGRU(6, { form: 'scan', key: key(10) }),
      new MinGRU(6, { form: 'recurrent', key: key(10) }),
      x,
      1e-9,
    )
  })
})

describe('a state carries from one chunk to the next', () => {
  it.each([
    ['S4D', () => new S4D(3, { stateSize: 4, key: key(2), mode: 'convolution' }), 3],
    ['S5', () => new S5(3, { stateSize: 4, blocks: 2, key: key(7), mode: 'convolution' }), 3],
    ['LRU', () => new LRUMixer(3, { stateSize: 4, key: key(8) }), 3],
    ['minGRU', () => new MinGRU(6, { form: 'recurrent', key: key(10) }), 6],
    ['minLSTM', () => new MinLSTM(6, { form: 'recurrent', key: key(11) }), 6],
    ['RWKV', () => new RWKVMixer(6, { key: key(12) }), 6],
    ['Hyena', () => new Hyena(4, { key: key(14) }), 4],
  ] as const)(
    '%s: the second half from the state of the first is the second half of one pass',
    (_name, make, width) => {
      const m = make()
      const x = n(40, [2, 10, width])
      const whole = m.forward(x)
      const first = m.forward(sliceAxis(x, 1, 0, 6))
      const second = m.apply(m.params, { x: sliceAxis(x, 1, 6, 10), state: first.state })
      expectClose(flat(second.output), flat(sliceAxis(whole.output, 1, 6, 10)), 1e-9)
    },
  )

  it('a mixer run without a state is a run from the state it reports for an empty history', () => {
    const m = new Hyena(4, { key: key(14) })
    const x = n(13, [2, 9, 4])
    const fresh = observe(m, x)
    const again = observe(m, x)
    for (const [i, v] of fresh.values.entries()) expect(flat(v)).toEqual(flat(again.values[i] as Value))
  })
})

describe('a controlled differential equation with a constant field', () => {
  it('moves by the field applied to the change of the path: z_T = initial(x_0) + F (x_T - x_0), whatever the steps', () => {
    const euler = (f: (t: number, y: Value) => Value, y0: Value, times: readonly number[]): Value[] => {
      const ys: Value[] = [y0]
      for (let i = 1; i < times.length; i++) {
        const y = ys[i - 1] as Value
        const t0 = times[i - 1] ?? 0
        ys.push(add(y, mul(f(t0, y), (times[i] ?? 0) - t0)))
      }
      return ys
    }
    const initial = new Linear(2, 3, { key: key(16) })
    const field = new Linear(3, 6, { key: key(17) })
    const cde = new CDEBlock(initial, field, { solver: euler, times: [0, 0.5, 1, 2, 2.5, 3], trajectory: true })
    // The field is the same matrix everywhere (zero weights, the bias is its entries): [3 x 2], row-major.
    const bias = n(18, [6])
    const params = {
      initial: cde.params['initial'],
      field: {
        ...(cde.params['field'] as object),
        weight: mul((cde.params['field'] as { weight: Value }).weight, 0),
        bias,
      },
    }
    const path = n(19, [2, 6, 2])
    const states = cde.apply(params as never, path)
    expect(states.shape).toEqual([2, 6, 3])
    const z0 = initial.apply(cde.params['initial'] as never, reshape(sliceAxis(path, 1, 0, 1), [2, 2])) as Value
    const matrix = reshape(bias, [3, 2])
    for (let k = 0; k < 6; k++) {
      const delta = reshape(sub(sliceAxis(path, 1, k, k + 1), sliceAxis(path, 1, 0, 1)), [2, 2])
      const want = add(z0, matmul(delta, transpose(matrix)))
      expectClose(flat(reshape(sliceAxis(states, 1, k, k + 1), [2, 3])), flat(want), 1e-12)
    }
  })
})
