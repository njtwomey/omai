/**
 * What the autoencoders (`autoencoder.ts`, `vae.ts`) say alike: the tape paths of a network the trainer base leaves
 * undescribed, and the reconstruction error of rows.
 */

import type { Module, TrainState } from '../nn/index.ts'
import { asTensor, item, mean, square, sub, type Tensor, type TensorLike } from '../tensor/index.ts'
import { type Contract, event, scalar, tensor as tensorPath } from '../trace/index.ts'
import { layersOf } from './bases/_trainer.ts'

/**
 * What the tape says of the trainer base's paths where the base says nothing: the direction of the gradient norm, what
 * the two events are and the shapes of the layers' tensors.
 */
export function described(model: Module): Contract<TrainState> {
  const out: Record<string, Contract<TrainState>[string]> = {
    'train/gradNorm': scalar({ description: 'global gradient norm', quantity: 'stationarity', direction: 'lower' }),
    'train/step/end': event({
      description: 'a training step has finished',
      context: { t: 'the step just finished', step: 'minibatches so far' },
    }),
    'train/epoch/end': event({
      description: 'a pass over the rows has finished',
      context: { t: 'the step just finished', epoch: 'epochs so far' },
    }),
  }
  for (const { index, module } of layersOf(model)) {
    out[`layer/${index}/activations`] = tensorPath({
      role: 'activation',
      shape: ['rows', 'units'],
      description: 'the layer’s output on the probe rows',
    })
    if (Object.keys(module.params).length === 0) continue
    out[`layer/${index}/weights`] = tensorPath({
      role: 'param',
      shape: ['outputs', 'inputs'],
      description: 'the layer’s weight (summarised unless asked in full)',
    })
    out[`layer/${index}/params`] = tensorPath({
      role: 'param',
      shape: ['parameters'],
      description: 'all of the layer’s parameters, flattened',
    })
  }
  return out
}

/** The mean squared reconstruction error of the rows of `x`, over every entry. */
export const errorOf = (x: TensorLike, rebuilt: TensorLike): number =>
  item(mean(square(sub(asTensor(x), asTensor(rebuilt)))))

/** The mean squared reconstruction error of each row `[m]`: large for a row unlike those fitted. */
export const rowErrors = (x: TensorLike, rebuilt: TensorLike): Tensor<'float64'> =>
  mean(square(sub(asTensor(x), asTensor(rebuilt))), 1) as Tensor<'float64'>
