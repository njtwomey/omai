import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../../autodiff/index.ts'
import { generate } from '../../data/index.ts'
import { copyTask } from '../../datasets/index.ts'
import { crossEntropy } from '../../losses/index.ts'
import { key, normal } from '../../random/index.ts'
import { concat, oneHot, reshape, sliceAxis, sum, swapaxes, toFlat, type Value, zeros } from '../../tensor/index.ts'
import { tapContext } from '../../trace/index.ts'
import { Linear } from './layers.ts'
import { GRU, gradientByPosition, LSTM, RNN } from './recurrent.ts'

const flat = (v: Value): number[] => Array.from(toFlat(v), Number)

const close = (a: Value, b: Value, digits = 10): void => {
  const want = flat(b)
  const got = flat(a)
  expect(got.length).toBe(want.length)
  for (const [i, w] of want.entries()) expect(got[i]).toBeCloseTo(w, digits)
}

describe('recurrent taps', () => {
  it('taps the hidden state at every position, layer by layer, only when layer outputs are asked for', () => {
    const rnn = new GRU(3, 4, { numLayers: 3, batchFirst: true, key: key(0) })
    const x = normal(key(1), [2, 5, 3])
    const quiet = tapContext()
    rnn.forward(x, { taps: quiet, path: 'rnn' })
    expect([...quiet.entries.keys()]).toEqual([])
    const taps = tapContext(true, { outputs: true })
    const out = rnn.forward(x, { taps, path: 'rnn' })
    expect([...taps.entries.keys()]).toEqual(['rnn.hidden_l0', 'rnn.hidden_l1', 'rnn.output'])
    expect(rnn.tapNames()).toEqual(['hidden_l0', 'hidden_l1', 'output'])
    expect(taps.entries.get('rnn.hidden_l0')?.value.shape).toEqual([2, 5, 4])
    close(taps.entries.get('rnn.output')?.value as Value, out.output as Value, 14)
    // The first layer alone gives the first tapped states.
    const first = new GRU(3, 4, { batchFirst: true, key: key(9) })
    first.loadStateDict(Object.fromEntries(Object.entries(rnn.stateDict()).filter(([k]) => k.endsWith('_l0'))))
    close(taps.entries.get('rnn.hidden_l0')?.value as Value, first.forward(x).output as Value, 14)
    const one = tapContext(true, { outputs: true })
    new RNN(3, 4, { key: key(2) }).forward(normal(key(3), [5, 3]), { taps: one })
    expect(one.entries.get('output')?.value.shape).toEqual([5, 4])
  })
})

describe('gradientByPosition', () => {
  // The copy memory task: a symbol, then blanks, and the symbol to be said again at the end.
  const symbols = generate(copyTask, { key: key(0), knobs: { n: 32, minLength: 1, maxLength: 1, symbols: 4 } }).data
  const T = 20
  const first = sliceAxis(symbols.inputs, 1, 0, 1)
  const ids = concat([first, zeros([32, T - 1], { dtype: symbols.inputs.dtype })], 1)
  const x = swapaxes(oneHot(ids, symbols.vocabulary.length), 0, 1)
  const head = new Linear(16, symbols.vocabulary.length, { key: key(2) })
  const recall = (hidden: Value): Value =>
    crossEntropy(head.apply(head.params, reshape(sliceAxis(hidden, 0, T - 1, T), [32, 16])), reshape(first, [32]))

  it('falls with the distance from where the loss reads, on a copy task', () => {
    const r = gradientByPosition(new RNN(6, 16, { key: key(1) }), x, recall)
    const norm = flat(r.norm)
    expect(norm).toHaveLength(T)
    for (let s = 1; s < T; s++) expect(norm[s]).toBeGreaterThan(norm[s - 1] as number)
    expect((norm[0] as number) / (norm[T - 1] as number)).toBeLessThan(1e-4)
    expect(r.gradient.shape).toEqual([T, 32, 16])
    expect(r.cell).toBeUndefined()
  })

  it.each([
    ['RNN', new RNN(6, 16, { numLayers: 2, key: key(4) })],
    ['GRU', new GRU(6, 16, { numLayers: 2, key: key(5) })],
    ['LSTM', new LSTM(6, 16, { numLayers: 2, key: key(6) })],
  ])('is the states and gradients of the module itself (%s)', (_name, rnn) => {
    const r = gradientByPosition(rnn, x, recall)
    const whole = rnn.forward(x)
    close(r.hidden, whole.output as Value, 12)
    expect(r.loss).toBeCloseTo(flat(recall(whole.output as Value))[0] as number, 12)
    // Cut the sequence after position 7: the gradient with respect to h0 (and c0) of the rest is that of the states.
    const cut = 8
    const head_ = rnn.forward(sliceAxis(x, 0, 0, cut))
    const tail = sliceAxis(x, 0, cut, T)
    const later = valueAndGrad((s: { h: Value; c?: Value }) => {
      const y = rnn.forward({ input: tail, h0: s.h, ...(s.c === undefined ? {} : { c0: s.c }) })
      return recall(concat([zeros([cut, 32, 16]), y.output as Value], 0))
    })({ h: head_.h, ...(head_.c === undefined ? {} : { c: head_.c }) })
    close(sliceAxis(r.gradient, 0, cut - 1, cut), sliceAxis(later.grad.h, 0, 1, 2), 12)
    if (later.grad.c !== undefined)
      close(sliceAxis(r.cellGradient as Value, 0, cut - 1, cut), sliceAxis(later.grad.c, 0, 1, 2), 12)
  })

  it('reports a lower layer, batch first, and refuses what it cannot read', () => {
    const rnn = new RNN(3, 4, { numLayers: 2, batchFirst: true, key: key(7) })
    const input = normal(key(8), [2, 6, 3])
    const taps = tapContext(true, { outputs: true })
    rnn.forward(input, { taps })
    const r = gradientByPosition(rnn, input, (h) => sum(h), { layer: 0 })
    close(r.hidden, taps.entries.get('hidden_l0')?.value as Value, 12)
    expect(r.gradient.shape).toEqual([2, 6, 4])
    expect(r.norm.shape).toEqual([6])
    expect(() => gradientByPosition(rnn, input, (h) => sum(h), { layer: 2 })).toThrow('layer')
    expect(() => gradientByPosition(rnn, zeros([6, 3]), (h) => sum(h))).toThrow('three axes')
    expect(() => gradientByPosition(new RNN(3, 4, { bidirectional: true }), input, (h) => sum(h))).toThrow('direction')
  })
})
