import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { generate } from '../data/index.ts'
import { multiViewImages } from '../datasets/index.ts'
import { adam, optimisers } from '../optim/index.ts'
import { key } from '../random/index.ts'
import { linspace, mul, reshape } from '../tensor/index.ts'
import { fitFieldChannels } from './fit-field.ts'
import { fitNerfChannels } from './fit-nerf.ts'
import { fitSplatsChannels } from './fit-splats.ts'
import * as fields from './index.ts'

const x = reshape(linspace(-1, 1, 8), [8, 1])
const signal = { x, y: mul(x, 2) }
const optimizer = () => adam({ learningRate: 0.01 })
const shape = optimisers.make({ kind: 'adam' })
const field = () => fields.neuralField({ inputDim: 1, outputDim: 1, width: 8, depth: 1, key: key(0) })
const views = () =>
  fields.nerfData(generate(multiViewImages, { knobs: { views: 2, resolution: 4, heldOut: 0, objects: 1 } }))
const gaussians = () => fields.randomGaussians(key(0), 8)
const densify = { from: 1, until: 8, every: 2, gradientThreshold: 1e-12, maxGaussians: 16 }

describeAlgorithmChannels([
  algorithmRow(() => fields.fitFieldAlgorithm(field(), signal, { optimizer: optimizer() }), fitFieldChannels, 5),
  algorithmRow(
    () =>
      fields.fitNerfAlgorithm(
        fields.nerfModel({ width: 4, depth: 1, positionEncoding: { kind: 'frequency', octaves: 2 }, key: key(1) }),
        fields.nerfData(generate(multiViewImages, { knobs: { views: 2, resolution: 4, heldOut: 0, objects: 1 } })),
        { optimizer: adam({ learningRate: 0.01 }), batchRays: 8, samples: 4 },
      ),
    fitNerfChannels,
    3,
  ),
  algorithmRow(() => fields.fitSplatsAlgorithm(gaussians(), views(), { optimiser: shape }), fitSplatsChannels, 4, [
    () => fields.fitSplatsAlgorithm(gaussians(), views(), { optimiser: shape, densify }),
  ]),
])
