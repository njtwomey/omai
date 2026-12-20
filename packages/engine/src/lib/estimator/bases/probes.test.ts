import { describe, expect, expectTypeOf, it } from 'vitest'
import { key } from '../../random/index.ts'
import { real } from '../../space/index.ts'
import { asTensor, full, toFlat } from '../../tensor/index.ts'
import { probe } from '../../trace/index.ts'
import type { LearnData } from '../estimator.ts'
import { kindProbeInfo, kindProbes } from './kinds.ts'
import { NO_CHANNELS, observable } from './observable.ts'

interface MeanState {
  readonly i: number
  readonly m: number
}

// A model that moves its estimate a third of the way to the mean of the targets each step, with a probe of its own.
const meanModel = observable({
  name: 'mean',
  kind: 'regressor',
  defaults: {},
  channels: { fit: NO_CHANNELS, predict: NO_CHANNELS },
  algorithm: (data: LearnData) => {
    const target = toFlat(asTensor(data.y ?? [])).reduce((a, b) => a + b, 0) / 4
    return {
      name: 'mean',
      config: {},
      init: (): MeanState => ({ i: 0, m: 0 }),
      step: (s: MeanState): MeanState => ({ i: s.i + 1, m: s.m + (target - s.m) / 3 }),
      done: (s: MeanState) => (s.i >= 3 ? 'converged' : undefined),
    }
  },
  params: (s: MeanState) => ({ mean: s.m }),
  chain: (p: { readonly mean: number }) => (x, step) => {
    const rows = asTensor(x).shape[0] ?? 0
    return { answers: { predicted: step('predicted', () => full([rows], p.mean)) }, channels: {} }
  },
  verbs: (_p, _h, chain) => ({ predict: (x) => chain(x).answers.predicted() }),
  probes: {
    'model/shifted': probe({
      description: 'the estimate moved by a constant, and the number of training rows',
      args: { by: real(-10, 10, { default: 1, description: 'the shift' }) },
      compute: (s: MeanState, { by }, ctx: { readonly data: LearnData }) => ({
        value: s.m + by,
        rows: asTensor(ctx.data.x).shape[0] ?? 0,
      }),
    }),
  },
})

const data = { x: [[0], [1], [2], [3]], y: [2, 2, 2, 2] }

describe('probes of an observable model', () => {
  it('computes its own probe with the defaults filled in, and with arguments given', () => {
    const s = meanModel.session(data, { key: key(0) })
    s.advance()
    expect(s.probe(s.t, 'model/shifted')).toEqual({ value: s.state.m + 1, rows: 4 })
    expect(s.probe(0, 'model/shifted', { by: 5 })).toEqual({ value: 5, rows: 4 })
    expectTypeOf(s.probe(0, 'model/shifted')).toEqualTypeOf<{ value: number; rows: number }>()
    expectTypeOf(s.probe(0, 'model/params')).toEqualTypeOf<{ readonly mean: number }>()
  })

  it('refuses an argument it does not take, with the nearest name, and a value outside its range', () => {
    const s = meanModel.session(data, { key: key(0) })
    expect(() => s.probe(0, 'model/shifted', { bye: 2 } as never)).toThrow(
      /unknown option 'bye' \(did you mean 'by'\?\)/,
    )
    expect(() => s.probe(0, 'model/shifted', { by: 50 })).toThrow(
      /by = 50 is outside its range \(a number in \[-10, 10\]\)/,
    )
  })

  it('lists model/params, its kind’s probes and its own, and puts the arguments on the contract', () => {
    expect(Object.keys(meanModel.probes)).toEqual([
      'model/params',
      'model/decision-surface',
      'model/predictions',
      'model/shifted',
    ])
    expect(meanModel.probes['model/shifted'].args['by']?.description).toBe('the shift')
    const s = meanModel.session(data)
    const source = s.contract['model/shifted']
    expect(source?.kind === 'derived' ? Object.keys(source.args ?? {}) : []).toEqual(['by'])
  })

  it('gives the decision surface its resolution, features and padding', () => {
    const s = meanModel.session(data, { key: key(0) })
    s.advance()
    const surface = s.probe(s.t, 'model/decision-surface', { resolution: 7, padding: 0 })
    expect(surface.x).toHaveLength(7)
    expect(surface.x[0]).toBe(0)
    expect(surface.x[6]).toBe(3)
  })
})

describe('the kind probes', () => {
  const fitted = () => ({
    estimator: 'x',
    kind: 'classifier' as const,
    params: {},
    predict: (x: unknown) => full([4], 1),
  })
  it('refuses features that are not two of the columns', () => {
    const probes = kindProbes('classifier', {
      data: {
        x: [
          [0, 0],
          [1, 1],
        ],
      },
      fitted,
    })
    expect(() => probes['model/decision-surface']?.compute(null, { features: [0, 2] })).toThrow(
      /not two of the 2 columns/,
    )
  })

  it('lists only what the kind has', () => {
    expect(Object.keys(kindProbeInfo('outlier'))).toEqual(['model/scores'])
    expect(Object.keys(kindProbeInfo('density'))).toEqual([])
  })
})
