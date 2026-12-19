/**
 * The tape paths of a network that the trainer base leaves undescribed, for the estimators on it to put in their
 * contracts: the direction of the gradient norm, the two events and the shapes of the layers' tensors.
 */

import type { Module, TrainState } from '../nn/index.ts'
import { layersOf } from '../nn/trainer/_trainer.ts'
import { type Contract, event, scalar, tensor as tensorPath } from '../trace/index.ts'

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
    // A normalisation's weight is one number for each of its features.
    const weight = (module.params as { readonly weight?: { readonly shape: readonly number[] } }).weight
    out[`layer/${index}/weights`] = tensorPath({
      role: 'param',
      shape: weight?.shape.length === 1 ? ['features'] : ['outputs', 'inputs'],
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
