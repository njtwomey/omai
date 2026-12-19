/**
 * A search keeps the channels of the model it searches over, with their types, on the model it refits.
 */

import { describe, expectTypeOf, it } from 'vitest'
import { echoStateNetwork } from '../networks/index.ts'
import type { Reservoir } from '../nn/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { gridSearchCv, halvingGridSearchCv, randomizedSearchCv } from './wrappers.ts'

describe('a search over a model with channels', () => {
  it('gives the refitted model its channels', () => {
    const esn = echoStateNetwork({ reservoir: {} as Reservoir }).withObservables({ fit: { 'solver/weights': true } })
    const data = { x: [[0]], y: [1] }
    const searches = [
      gridSearchCv(esn, {}).fit(data).best,
      randomizedSearchCv(esn, {}).fit(data).best,
      halvingGridSearchCv(esn, {}).fit(data).best,
    ]
    for (const best of searches)
      if (best !== undefined) expectTypeOf(best.observed['solver/weights']).toEqualTypeOf<Tensor<'float64'>>()
  })
})
