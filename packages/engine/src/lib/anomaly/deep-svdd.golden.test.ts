import { expect } from 'vitest'
import { learnGolden, num } from '../../testing/learn.ts'
import { LeakyReLU, mlp, type Params } from '../nn/index.ts'
import { sgd } from '../optim/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { deepSvddAlgorithm, type SvddObjective } from './deep-svdd.ts'

/** The training from the reference's initial weights: six full-batch steps of gradient descent. */
function train(inputs: readonly unknown[], objective: SvddObjective, nu: number) {
  const [x, first, second] = inputs as [Tensor, Tensor, Tensor]
  const model = mlp([3, 4, 2], { activation: () => new LeakyReLU(), bias: false, key: key(0) })
  model.params = { '0': { weight: first }, '2': { weight: second } }
  const training = deepSvddAlgorithm(x, {
    model,
    optimizer: sgd({ learningRate: 0.5 }),
    epochs: 6,
    objective,
    nu,
    weightDecay: 0.1,
  })
  const losses: number[] = []
  const { state, status } = runAlgorithm(
    {
      ...training,
      step: (s, ctx) => {
        const next = training.step(s, ctx)
        losses.push(next.loss)
        return next
      },
    },
    { maxSteps: 10 },
  )
  expect(status).toBe('completed')
  const out = model.apply(state.params, x, { train: false }) as Tensor
  const distances = toFlat(out).reduce<number[]>((d2, v, i) => {
    const row = Math.floor(i / 2)
    d2[row] = (d2[row] ?? 0) + (v - (state.centre[i % 2] ?? 0)) ** 2
    return d2
  }, [])
  return {
    centre: [...state.centre],
    losses,
    distances,
    first: (state.params['0'] as Params)['weight'] as Tensor,
    second: (state.params['2'] as Params)['weight'] as Tensor,
  }
}

learnGolden('deep SVDD against the same training in torch', 'anomaly/deep_svdd', {
  train: (inputs, p) => train(inputs, p['nu'] === undefined ? 'one-class' : 'soft-boundary', num(p, 'nu', 0.1)),
})
