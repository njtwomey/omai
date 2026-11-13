/**
 * The `subsample` knob of the variational methods: a program run so that every plate larger than a given size draws a random
 * subset of that size per run (the minibatch), whatever the program itself asked for. The ELBO of a run is then the minibatch's,
 * unbiased, with each site's log density scaled by the plate's size over the batch's.
 */

import { handle } from '../../handlers.ts'
import type { Model } from '../../primitives.ts'

/**
 * The program with every plate larger than `size` subsampled to `size` (a plate that already draws fewer, or that was given its
 * indices, is left as it is). A size of zero returns the program itself.
 *
 * @param model - The program.
 * @param size - The batch size (0: no change).
 * @returns The program that minibatches its large plates.
 */
export function subsampled<D = void>(model: Model<D>, size: number): Model<D> {
  if (!(size > 0)) return model
  return handle(model, () => ({
    process: (msg) => {
      if (msg.type === 'plate' && msg.value === undefined && (msg.subsampleSize ?? 0) > size) msg.subsampleSize = size
    },
  }))
}
