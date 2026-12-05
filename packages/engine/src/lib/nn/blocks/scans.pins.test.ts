import { describe, expect, it } from 'vitest'
import { bitExact, gradientPin } from '../../../testing/pins.ts'
import { key, normal } from '../../random/index.ts'
import { add, mul, treeLeaves, type Value } from '../../tensor/index.ts'
import { Linear } from '../module/layers.ts'
import { CDEBlock } from './continuous.ts'
import type { MixerOutput, SequenceMixer } from './mixer.ts'
import { Hyena, MinGRU, MinLSTM, RWKVMixer } from './recurrent-mixers.ts'
import { LRUMixer, S4, S4D, S5 } from './state-space.ts'

// The recurrent forms of the sequence blocks take their time steps from one split, and the long convolutions of S4D, S4 and
// Hyena are computed without the Toeplitz tensor. Neither may move a bit: each case is the hash of the outputs and the
// states of a block and of the gradient of a loss over them with respect to its parameters and its input, taken before the
// change (a -0 hashes as 0: a gradient through a split may keep a -0 that a scatter of slices turned into +0, decided 2026-11-28).

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)

/** The outputs and states of a mixer, with the pin of the gradient with respect to its parameters and its input. */
function pinMixer(m: SequenceMixer, x: Value, state?: MixerOutput['state']): { values: string; gradient: string } {
  const run = (p: { params: typeof m.params; x: Value }): Value[] => {
    const r = state === undefined ? m.apply(p.params, p.x) : m.apply(p.params, { x: p.x, state })
    return [r.output, ...treeLeaves(r.state)]
  }
  return gradientPin({ params: m.params, x }, run)
}

const EXPECTED: Record<string, unknown> = {
  S4D: {
    convolution: { values: '8765ab20c0844ac4', gradient: '18ef56dc6e857e50' },
    recurrence: { values: '213ae58d229576f9', gradient: 'f0996941ac975b6d' },
    bilinear: { values: 'c607670d834b7dd1', gradient: 'c04c0d742904f954' },
    resumed: { values: '5eff5416c8824404', gradient: '3909d1e06b4ce95c' },
  },
  S4: {
    convolution: { values: 'a2acdee355787acf', gradient: '7d7d34ac1e6bc19c' },
    recurrence: { values: '440cdfedd5100fbf', gradient: '67b662bc5873151e' },
  },
  S5: {
    scan: { values: '112a73f585e95a17', gradient: '57e17b2c5e291534' },
    recurrence: { values: '65f06832142cf5b0', gradient: 'cab0dccae1d7fe92' },
    lru: { values: '39da5d4704ff15f3', gradient: '61615f9daa6922cd' },
  },
  minimal: {
    minGruScan: { values: 'e7050a78091dc666', gradient: 'c5afc8bb01c8c5a5' },
    minGruRecurrent: { values: '00661b061437c0fe', gradient: '1b18d86bcb2fc187' },
    minLstmRecurrent: { values: 'af0074145ff57a1a', gradient: 'd8db9df9db75d8d1' },
    // The gradient hash was retaken when silu became one fused primitive with the closed-form slope (the decided change of the last
    // bits): 20 of 576 gradient entries moved, by at most 5.6e-17 (3e-17 of the largest); the values did not move.
    rwkv: { values: 'fe38b862183bd5ce', gradient: '74068ddd1a22d961' },
  },
  Hyena: {
    fresh: { values: 'a277446825fa1c48', gradient: '777eddc472f70dd0' },
    resumed: { values: '8951148517b281b1', gradient: '6367ac728dd7299c' },
  },
  CDEBlock: { values: 'fb22a503a08850c1', gradient: '681a661eed6a66f2' },
}

describe.skipIf(!bitExact)('the recurrent forms of the sequence blocks keep their bits', () => {
  it('S4D in the convolution and the recurrence form, and resumed from a state', () => {
    const x = n(1, [2, 9, 3])
    const opts = { stateSize: 4, key: key(2) }
    const conv = new S4D(3, { ...opts, mode: 'convolution' })
    const rec = new S4D(3, { ...opts, mode: 'recurrence' })
    const bilinear = new S4D(3, { ...opts, discretisation: 'bilinear', mode: 'convolution' })
    const resumed = pinMixer(conv, x, conv.forward(n(3, [2, 4, 3])).state)
    expect({
      convolution: pinMixer(conv, x),
      recurrence: pinMixer(rec, x),
      bilinear: pinMixer(bilinear, x),
      resumed,
    }).toEqual(EXPECTED['S4D'])
  })

  it('S4 in the convolution and the recurrence form', () => {
    const x = n(4, [2, 9, 3])
    const opts = { stateSize: 4, key: key(5) }
    expect({
      convolution: pinMixer(new S4(3, { ...opts, mode: 'convolution' }), x),
      recurrence: pinMixer(new S4(3, { ...opts, mode: 'recurrence' }), x),
    }).toEqual(EXPECTED['S4'])
  })

  it('S5 in the scan and the recurrence form, and the LRU mixer', () => {
    const x = n(6, [2, 9, 3])
    const opts = { stateSize: 4, blocks: 2, key: key(7) }
    expect({
      scan: pinMixer(new S5(3, { ...opts, mode: 'convolution' }), x),
      recurrence: pinMixer(new S5(3, { ...opts, mode: 'recurrence' }), x),
      lru: pinMixer(new LRUMixer(3, { stateSize: 4, key: key(8) }), x),
    }).toEqual(EXPECTED['S5'])
  })

  it('minGRU, minLSTM and RWKV, and the two forms of the minimal recurrences', () => {
    const x = n(9, [2, 9, 6])
    expect({
      minGruScan: pinMixer(new MinGRU(6, { form: 'scan', key: key(10) }), x),
      minGruRecurrent: pinMixer(new MinGRU(6, { form: 'recurrent', key: key(10) }), x),
      minLstmRecurrent: pinMixer(new MinLSTM(6, { form: 'recurrent', key: key(11) }), x),
      rwkv: pinMixer(new RWKVMixer(6, { key: key(12) }), x),
    }).toEqual(EXPECTED['minimal'])
  })

  it('Hyena from nothing and from a history', () => {
    const x = n(13, [2, 9, 4])
    const m = new Hyena(4, { key: key(14) })
    const past = m.forward(n(15, [2, 5, 4])).state
    expect({ fresh: pinMixer(m, x), resumed: pinMixer(m, x, past) }).toEqual(EXPECTED['Hyena'])
  })

  it('a CDE block over a control path, the whole trajectory', () => {
    const euler = (f: (t: number, y: Value) => Value, y0: Value, times: readonly number[]): Value[] => {
      const ys: Value[] = [y0]
      for (let i = 1; i < times.length; i++) {
        const y = ys[i - 1] as Value
        const t0 = times[i - 1] ?? 0
        ys.push(add(y, mul(f(t0, y), (times[i] ?? 0) - t0)))
      }
      return ys
    }
    const cde = new CDEBlock(new Linear(2, 3, { key: key(16) }), new Linear(3, 6, { key: key(17) }), {
      solver: euler,
      times: [0, 0.5, 1, 2, 2.5, 3],
      trajectory: true,
    })
    const run = (p: { params: typeof cde.params; path: Value }): Value[] => [cde.apply(p.params, p.path)]
    expect(gradientPin({ params: cde.params, path: n(18, [2, 6, 2]) }, run)).toEqual(EXPECTED['CDEBlock'])
  })
})
