import { expectTypeOf, test } from 'vitest'
import { real } from '../../space/index.ts'
import { add, asTensor, full, type Tensor, type TensorLike, toFlat } from '../../tensor/index.ts'
import { probe, type RealSteps } from '../../trace/index.ts'
import { type LearnData, withDefaultScore } from '../estimator.ts'
import { checkOptions } from '../options.ts'
import { type EstimatorOf, NO_CHANNELS, observable } from './observable.ts'

interface MeanHyper {
  readonly shrink: number
}

interface MeanState {
  readonly i: number
  readonly m: number
}

type MeanParams = { readonly mean: number }

const meanProbes = {
  'model/shifted': probe({
    description: 'the estimate moved by a constant',
    args: { by: real(-10, 10, { default: 1 }) },
    compute: (s: MeanState, { by }) => s.m + by,
  }),
}

type MeanModel = EstimatorOf<{
  hyper: MeanHyper
  kind: 'regressor'
  params: MeanParams
  state: MeanState
  probes: typeof meanProbes
}>

// A factory whose return type is written with the alias (what isolatedDeclarations asks of library code).
function meanModel(hyper: Partial<MeanHyper> = {}): MeanModel {
  checkOptions('mean', hyper, { shrink: 'number' })
  return observable(
    {
      name: 'mean',
      kind: 'regressor',
      defaults: { shrink: 0 },
      channels: { fit: NO_CHANNELS, predict: NO_CHANNELS },
      algorithm: (data: LearnData) => {
        const target = toFlat(asTensor(data.y ?? []))[0] ?? 0
        return {
          name: 'mean',
          config: {},
          init: (): MeanState => ({ i: 0, m: 0 }),
          step: (s: MeanState): MeanState => ({ i: s.i + 1, m: s.m + (target - s.m) / 3 }),
          done: (s: MeanState) => (s.i >= 3 ? 'converged' : undefined),
        }
      },
      params: (s: MeanState): MeanParams => ({ mean: s.m }),
      chain: (p: MeanParams) => (x: TensorLike, step) => {
        const rows = asTensor(x).shape[0] ?? 0
        return { answers: { predicted: step('predicted', () => add(full([rows], p.mean), 0)) }, channels: {} }
      },
      verbs: (_p, _h, chain) =>
        withDefaultScore('regressor', { predict: (x: TensorLike) => chain(x).answers.predicted() }),
      probes: meanProbes,
    },
    { shrink: 0, ...hyper },
  )
}

test('EstimatorOf: a factory can say its type, and the session, verbs and probes stay typed', () => {
  const model = meanModel()
  const s = model.session({ x: [[0]], y: [1] })
  expectTypeOf(s.probe(0, 'model/shifted', { by: 2 })).toEqualTypeOf<number>()
  expectTypeOf(s.probe(0, 'model/params')).toEqualTypeOf<MeanParams>()
  expectTypeOf(s.state).toEqualTypeOf<MeanState>()
  expectTypeOf(model.fit({ x: [[0]], y: [1] }).score).toEqualTypeOf<(data: LearnData) => number>()
  expectTypeOf(model.with({ shrink: 0.5 })).toEqualTypeOf<MeanModel>()
})

test('EstimatorOf: channels and answers by name', () => {
  type WithFit = EstimatorOf<{
    hyper: MeanHyper
    kind: 'clusterer'
    params: MeanParams
    fit: { readonly 'solver/moved': RealSteps }
  }>
  const model = meanModel() as unknown as WithFit
  model.withObservables({ fit: { 'solver/moved': true } })
  // @ts-expect-error: a channel the model does not have
  model.withObservables({ fit: { 'solver/move': true } })
  expectTypeOf(model.fit({ x: [[0]] }).predict).toEqualTypeOf<(x: TensorLike) => Tensor>()
})
