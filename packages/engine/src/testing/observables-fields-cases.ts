/**
 * The table of the observability test of fields: the three fits as algorithms, as methods run by a session and as
 * functions that run them in one call. The fields and scenes are tiny (eight samples of a line, two views of four
 * pixels square), and the failures are signals and images that are not numbers. Not part of the public API:
 * `lib/fields/observables.test.ts` reads it, with the exemptions beside it.
 */

import { generate } from '../lib/data/index.ts'
import { multiViewImages } from '../lib/datasets/index.ts'
import * as fields from '../lib/fields/index.ts'
import { adam, optimisers } from '../lib/optim/index.ts'
import { key } from '../lib/random/index.ts'
import { full, linspace, mul, reshape } from '../lib/tensor/index.ts'
import { failureFixture, methodCase, type ObservableCase, pathCase, trainerCase } from '../lib/trace/index.ts'

const x = reshape(linspace(-1, 1, 8), [8, 1])
const signal = { x, y: mul(x, 2) }
const lostSignal = { x, y: full([8, 1], Number.NaN) }
const optimizer = () => adam({ learningRate: 0.01 })
const shape = optimisers.make({ kind: 'adam' })

const field = () => fields.neuralField({ inputDim: 1, outputDim: 1, width: 8, depth: 1, key: key(0) })
const views = () =>
  fields.nerfData(generate(multiViewImages, { knobs: { views: 2, resolution: 4, heldOut: 0, objects: 1 } }))
const lostViews = () => {
  const data = views()
  return { ...data, images: full(data.images.shape, Number.NaN) }
}
const nerf = () =>
  fields.nerfModel({ width: 4, depth: 1, positionEncoding: { kind: 'frequency', octaves: 2 }, key: key(0) })
const nerfOptions = () => ({ optimizer: optimizer(), batchRays: 8, samples: 4 })
const gaussians = () => fields.randomGaussians(key(0), 8)
const densify = { from: 1, until: 8, every: 2, gradientThreshold: 1e-12, maxGaussians: 16 }

const algorithms: ObservableCase[] = [
  trainerCase('fitFieldAlgorithm', () => fields.fitFieldAlgorithm(field(), signal, { optimizer: optimizer() }), {
    steps: 5,
    failure: failureFixture(() => fields.fitFieldAlgorithm(field(), lostSignal, { optimizer: optimizer() })),
  }),
  trainerCase('fitNerfAlgorithm', () => fields.fitNerfAlgorithm(nerf(), views(), nerfOptions()), {
    randomSteps: true,
    steps: 3,
    failure: failureFixture(() => fields.fitNerfAlgorithm(nerf(), lostViews(), nerfOptions())),
  }),
  trainerCase('fitSplatsAlgorithm', () => fields.fitSplatsAlgorithm(gaussians(), views(), { optimiser: shape }), {
    randomSteps: true,
    steps: 4,
    failure: failureFixture(() => fields.fitSplatsAlgorithm(gaussians(), lostViews(), { optimiser: shape })),
  }),
  trainerCase(
    'fitSplatsAlgorithm:densify',
    () => fields.fitSplatsAlgorithm(gaussians(), views(), { optimiser: shape, densify }),
    { randomSteps: true, steps: 4 },
  ),
]

const methods: ObservableCase[] = [
  methodCase('trainer', 'fitFieldMethod', () => fields.fitFieldMethod, {
    startOnly: true,
    steps: 4,
    config: { resolution: 8, width: 8, depth: 1, probeResolution: 8 },
  }),
  methodCase('trainer', 'fitNerfMethod', () => fields.fitNerfMethod, {
    randomSteps: true,
    steps: 3,
    config: { views: 2, heldOut: 1, resolution: 4, objects: 1, width: 4, depth: 1, samples: 4, batchRays: 8 },
  }),
  methodCase('trainer', 'fitSplatsMethod', () => fields.fitSplatsMethod, {
    randomSteps: true,
    steps: 4,
    config: {
      views: 2,
      heldOut: 1,
      resolution: 4,
      objects: 1,
      gaussians: 8,
      densify: true,
      densifyFrom: 1,
      densifyUntil: 8,
      densifyEvery: 2,
      gradientThreshold: 1e-6,
      maxGaussians: 16,
    },
  }),
]

const calls: ObservableCase[] = [
  pathCase('fitField', (tracer, policy) =>
    fields.fitField(field(), signal, { optimizer: optimizer(), steps: 4, tracer, policy }),
  ),
  pathCase('fitNerf', (tracer, policy) =>
    fields.fitNerf(nerf(), views(), { ...nerfOptions(), steps: 3, tracer, policy }),
  ),
  pathCase('fitSplats', (tracer, policy) =>
    fields.fitSplats(gaussians(), views(), { optimiser: shape, steps: 3, tracer, policy }),
  ),
]

/** The cases, one per method or configuration. */
export const cases: readonly ObservableCase[] = [...algorithms, ...methods, ...calls]

/** Exports with no case, and why: none of fields's indexed methods is left out. */
export const notCovered: Readonly<Record<string, string>> = {}
