import { describe, expectTypeOf, it } from 'vitest'
import type { LearnData } from '../../estimator/estimator.ts'
import { type Contract, defineContract, Log, scalar } from '../../trace/index.ts'
import type { TrainState as NetState } from '../training/state.ts'
import { type BareTrainerEstimator, defineTrainer } from './_define-trainer.ts'

const data: LearnData = { x: [[0], [1]], y: [0, 1] }

describe('the trainer base', () => {
  type CriticPath = 'gan/critic'

  it('infers the particular`s paths from its contract', () => {
    const t = defineTrainer({
      name: 'gan',
      kind: 'other',
      defaults: { lr: 0.1 },
      model: () => {
        throw new Error('unused')
      },
      objective: () => () => {
        throw new Error('unused')
      },
      optimiser: () => {
        throw new Error('unused')
      },
      settings: () => ({ learningRate: 0.1 }),
      contract: (): Contract<NetState, CriticPath> => defineContract({ 'gan/critic': scalar() }),
    })
    expectTypeOf(t).toExtend<BareTrainerEstimator<{ readonly lr: number }, CriticPath>>()
    t.session(data, { logs: { 'gan/critic': Log() } })
    // @ts-expect-error not a path of the trainer
    t.session(data, { logs: { 'gan/critic2': Log() } })
  })
})
