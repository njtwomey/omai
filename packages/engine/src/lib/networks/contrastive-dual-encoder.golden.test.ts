import { learnGolden, num } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import { type Tensor, tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { contrastiveDualEncoderAlgorithm, type TowerParams } from './contrastive-dual-encoder.ts'

/** The parameters of a tower with one hidden layer, as the network keeps them. */
const tower = (w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor): TowerParams => ({
  '0': { weight: w1, bias: b1 },
  '2': { weight: w2, bias: b2 },
})

learnGolden(
  'Contrastive dual encoder against torch (CLIP and SigLIP losses, Adam, frozen towers)',
  'networks/dual_encoder',
  {
    contrastiveDualEncoder: (inputs, p) => {
      const [xa, xb, a1, a2, a3, a4, b1, b2, b3, b4] = inputs as [
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
      ]
      const freeze = p['freeze'] as string
      const temperature = num(p, 'temperature')
      const steps = num(p, 'steps')
      const algorithm = contrastiveDualEncoderAlgorithm(
        { a: xa, b: xb },
        {
          hidden: [num(p, 'hidden')],
          dim: num(p, 'dim'),
          loss: p['loss'] as 'softmax' | 'sigmoid',
          temperature: temperature < 0 ? 'learned' : temperature,
          ...(freeze === 'none' ? {} : { freeze: freeze as 'a' | 'b' }),
          start: { a: tower(a1, a2, a3, a4), b: tower(b1, b2, b3, b4) },
          batchSize: xa.shape[0] ?? 2,
          steps,
          learningRate: num(p, 'learningRate'),
        },
      )
      // The loss at step t is that of a run of t steps: the keys of the steps do not depend on where the run stops.
      const losses: number[] = []
      for (let t = 1; t < steps; t++) losses.push(runAlgorithm(algorithm, { maxSteps: t, key: key(0) }).state.loss)
      const state = runAlgorithm(algorithm, { maxSteps: steps, key: key(0) }).state
      losses.push(state.loss)
      return {
        losses: tensor(losses),
        temperature: tensor([state.temperature]),
        retrieval: tensor([state.retrieval]),
        alignment: tensor([state.alignment]),
        gap: tensor([state.gap]),
        embeddingsA: state.embeddingsA,
        embeddingsB: state.embeddingsB,
      }
    },
  },
)
