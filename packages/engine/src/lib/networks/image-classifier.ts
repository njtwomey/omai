/**
 * A classifier of small images by the name of its network: `imageClassifier({ network: { kind: 'resnet' } })` builds a
 * LeNet, VGG, ResNet, vision transformer or gMLP from `nn`'s table of image networks and trains it on the trainer base
 * (`nn/trainer`), with the optimiser as a slot. The data is one row of pixels per image, as `digits()` gives it. A
 * query reports what every layer gave, by the layer's name; the tape holds each layer's activation size, its share of
 * zeros and its gradient on probe rows; and `imageNetworkOf` hands back the trained network to cut and attribute.
 */

import type { Json } from '../base/index.ts'
import { OmaiError } from '../base/index.ts'
import type { ClassifierAnswers } from '../estimator/bases/observable.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { NETWORK_PREDICT, type NetworkPredictChannels } from '../learn/channels.ts'
import { crossEntropy } from '../losses/index.ts'
import { blocks, layerActivations, lossAndGrads, NamedSequential, type Params, type TrainState } from '../nn/index.ts'
import type { Module } from '../nn/module/module.ts'
import {
  CLASSIFIER_TRAINER_FIT,
  type ClassifierTrainerFitChannels,
  type NetworkSteps,
  type ObservableTrainerEstimator,
  observableTrainer,
} from '../nn/trainer/observable-trainer.ts'
import { trainerClasses } from '../nn/trainer/rows.ts'
import type { TrainerParams } from '../nn/trainer/trainer.ts'
import { optimisers } from '../optim/index.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import { completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  asTensor,
  cast,
  equal,
  item,
  mean,
  searchsorted,
  sliceAxis,
  sqrt,
  square,
  sum,
  type Tensor,
  toFlat,
  treePaths,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { type ChannelTable, type Contract, derived, onceChannel, stateFromJson, valueTypes } from '../trace/index.ts'

/** The hyperparameters of {@link imageClassifier}. */
export interface ImageClassifierHyper {
  /**
   * The network slot: a configuration of `blocks.imageNetworks`, its name and knobs (`{ kind: 'vgg', width: 8 }`).
   */
  readonly network: SpaceValue
  /** The shape of one image (default: one square channel, read off the number of pixels in a row). */
  readonly image?: blocks.ImageShape
  /** The optimiser slot: a configuration of `optimisers.space`. */
  readonly optimiser: SpaceValue
  readonly learningRate: number
  /** A configuration of `schedules` shaping the learning rate (default constant). */
  readonly schedule?: SpaceValue
  /** Passes over the rows. */
  readonly epochs: number
  /** Minibatches in all, instead of epochs. */
  readonly steps?: number
  readonly batchSize: number
  /** Hold out this share of the rows to log `eval/loss` and `eval/accuracy` (default none). */
  readonly validationFraction?: number
  readonly clipNorm?: number
}

const DEFAULTS: ImageClassifierHyper = {
  network: { kind: 'lenet' },
  optimiser: { kind: 'adam' },
  learningRate: 0.01,
  epochs: 10,
  batchSize: 64,
}

/** The paths the image classifier adds to the trainer base's. */
export type ImageClassifierPath = 'layers/norm' | 'layers/zeros' | 'layers/grad-norm'

/** What one layer gave for the queries. */
export interface LayerOutput {
  /** The layer's dotted name in the module tree. */
  readonly layer: string
  /** What it gave for the queries: the first dimension is the query. */
  readonly output: Tensor<'float64'>
}

/** What a query of an image classifier can observe: the score and every layer's output. */
export interface ImagePredictChannels extends Omit<NetworkPredictChannels, 'query/activations'> {
  /** What every layer gave for the queries, in the order they ran (attention weights as `<block>.self_attn.weights`). */
  readonly 'query/layers': readonly LayerOutput[]
}

const IMAGE_PREDICT: ChannelTable<ImagePredictChannels> = {
  'query/score': NETWORK_PREDICT['query/score'],
  'query/layers': onceChannel(
    'what every layer gave for the queries, by name, in the order the layers ran',
    valueTypes.list(valueTypes.record({ layer: valueTypes.text(), output: valueTypes.float64(['...']) })),
  ),
}

/** The shape of the images in the rows: the one given, or a square of one channel. */
const imageOf = (data: LearnData, h: ImageClassifierHyper): blocks.ImageShape => {
  const x = asTensor(data.x)
  const pixels = x.shape[1] ?? 0
  if (x.shape.length !== 2)
    throw new OmaiError(
      'shape',
      `imageClassifier takes one row of pixels per image [n, pixels], got [${x.shape.join(', ')}]; reshape(images, [n, -1])`,
    )
  if (h.image !== undefined) return h.image
  const side = Math.round(Math.sqrt(pixels))
  if (side * side !== pixels)
    throw new OmaiError('value', `imageClassifier: ${pixels} pixels are not a square image; give image`)
  return { channels: 1, height: side, width: side }
}

const classCount = (data: LearnData): number =>
  (trainerClasses('classifier', data, 'image-classifier') ?? [0, 1]).length

/** The network with the reshaping of rows as its first part, so every part keeps its own name. */
const build = (image: blocks.ImageShape, h: ImageClassifierHyper, classes: number, key: Key): NamedSequential => {
  const net = blocks.imageNetworks.make(h.network)(image, classes, key)
  return new NamedSequential(
    { input: new blocks.ImageRows(image), ...(Object.fromEntries(net.children()) as Record<string, Module>) },
    { kind: net.kind },
  )
}

/**
 * `imageClassifier` with typed observables: a query reports the logits and every layer's activations by name. A fit
 * records its training curves; everything else is off unless switched on.
 */
export type ImageClassifierEstimator = ObservableTrainerEstimator<
  ImageClassifierHyper,
  ImageClassifierPath,
  unknown,
  ClassifierAnswers,
  ClassifierTrainerFitChannels,
  ImagePredictChannels
>

/**
 * A classifier of small images by the name of its network. `fit(data)` takes rows of pixels and labels, builds the
 * network the hyperparameters name and trains it on the mean cross-entropy; `with(...)` changes the network, its knobs
 * or the training. Pixels are used as given, so scale them to about [0, 1] first. The session tape has, beside the
 * trainer base's paths, `layers/norm`, `layers/zeros` and `layers/grad-norm` by layer name, when asked for.
 *
 * @param changes - Changes to the defaults (LeNet, Adam at 0.01, 10 epochs of minibatches of 64).
 * @returns The estimator.
 * @concept convolution
 * @index estimator Classify small images with a network by name (LeNet, VGG, ResNet, ViT, gMLP).
 * @example
 * ```ts
 * import { imageClassifier } from 'omai-engine/networks'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * // Four 4 by 4 images: a bright left half is class 0, a bright right half class 1.
 * const left = [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0]
 * const right = left.map((v) => 1 - v)
 * const data = { x: [left, right, left, right], y: [0, 1, 0, 1] }
 * const est = imageClassifier({ network: { kind: 'lenet', activation: 'relu', pooling: 'max' }, epochs: 20 })
 * const fitted = est.fit(data, { key: key(0) })
 * toFlat(fitted.predict(data.x)) // => [0, 1, 0, 1]
 * ```
 */
export function imageClassifier(changes: Partial<ImageClassifierHyper> = {}): ImageClassifierEstimator {
  checkOptions('image-classifier', changes, {
    network: 'any',
    image: 'any',
    optimiser: 'any',
    learningRate: 'number',
    schedule: 'any',
    epochs: 'number',
    steps: 'number',
    batchSize: 'number',
    validationFraction: 'number',
    clipNorm: 'number',
  })
  const completed = (given: Partial<ImageClassifierHyper>): ImageClassifierHyper => ({
    ...DEFAULTS,
    ...given,
    network: completeOption(blocks.imageNetworks, given.network ?? DEFAULTS.network),
    optimiser: completeOption(optimisers, given.optimiser ?? DEFAULTS.optimiser),
  })
  return observableTrainer<
    ImageClassifierHyper,
    ImageClassifierPath,
    unknown,
    ClassifierAnswers,
    ClassifierTrainerFitChannels,
    ImagePredictChannels
  >(
    {
      channels: { fit: CLASSIFIER_TRAINER_FIT, predict: IMAGE_PREDICT },
      query: imageQuery,
      update: (h, more) => completed({ ...h, ...more }),
      name: 'image-classifier',
      kind: 'classifier',
      defaults: DEFAULTS,
      hyperSpace: (h) =>
        dict({
          network: blocks.imageNetworks.space,
          optimiser: optimisers.space,
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
          epochs: int(1, 1000, { log: true, default: h.epochs, label: 'epochs' }),
          batchSize: int(1, 4096, { log: true, default: h.batchSize, label: 'batch size' }),
        }),
      model: (data, h, key) => build(imageOf(data, h), h, classCount(data), key),
      objective: () => (p, t) => crossEntropy(p, t),
      optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
      settings: (h, data) => ({
        learningRate: h.learningRate,
        epochs: h.epochs,
        batchSize: Math.min(h.batchSize, asTensor(data.x).shape[0] ?? h.batchSize),
        ...(h.schedule === undefined ? {} : { schedule: h.schedule }),
        ...(h.steps === undefined ? {} : { steps: h.steps }),
        ...(h.clipNorm === undefined ? {} : { clipNorm: h.clipNorm }),
        ...(h.validationFraction === undefined ? {} : { validationFraction: h.validationFraction }),
      }),
      contract: layerContract,
    },
    completed(changes),
  )
}

/** Each layer's activation size, share of zeros and gradient on the first rows of the data, at a step. */
function layerContract(data: LearnData, h: ImageClassifierHyper): Contract<TrainState, ImageClassifierPath> {
  const model = build(imageOf(data, h), h, classCount(data), makeKey(0))
  const rows = Math.min(32, asTensor(data.x).shape[0] ?? 1)
  const x = sliceAxis(asTensor(data.x), 0, 0, rows)
  const seen = (s: TrainState): Record<string, Tensor> =>
    layerActivations(model, x, { params: s.params, buffers: s.buffers })
  const perLayer = (of: Record<string, Tensor>, measure: (values: Tensor) => Value): Json =>
    Object.fromEntries(Object.entries(of).map(([name, a]) => [name, item(measure(a))])) as Json
  const rms = (a: Tensor): Value => sqrt(mean(square(a)))
  const zeroShare = (a: Tensor): Value => mean(cast(equal(a, 0), 'float64'))
  return {
    'layers/norm': derived<TrainState>({
      cost: 'dear',
      description: 'the root mean square of each layer’s activations on the first rows, by layer name',
      compute: (s) => perLayer(seen(s), rms),
    }),
    'layers/zeros': derived<TrainState>({
      cost: 'dear',
      description: 'the share of each layer’s activations that are exactly zero (dead ReLU units), by layer name',
      compute: (s) => perLayer(seen(s), zeroShare),
    }),
    'layers/grad-norm': derived<TrainState>({
      cost: 'dear',
      description: 'the norm of the gradient of each layer’s parameters on the first rows, by layer name',
      compute: (s) => {
        const labels = asTensor(data.y ?? [])
        const classes = [...new Set(toFlat(labels))].sort((a, b) => a - b)
        const y = searchsorted(classes, sliceAxis(labels, 0, 0, rows)) as Value
        const { grads } = lossAndGrads(model, s.params, s.buffers, x, (z) => crossEntropy(z, y), { train: false })
        // The squares summed over the parameters of each layer (its weight and bias).
        const total = new Map<string, Value>()
        for (const [path, g] of Object.entries(treePaths(grads))) {
          const layer = path.slice(0, path.lastIndexOf('.'))
          total.set(layer, add(total.get(layer) ?? asTensor(0), sum(square(g))))
        }
        return Object.fromEntries([...total].map(([layer, v]) => [layer, item(sqrt(v))])) as Json
      },
    }),
  }
}

/** A query of an image classifier: the logits, and what every layer gave. */
function imageQuery(
  model: Module,
  state: { readonly params: Params; readonly buffers: Params },
): NetworkSteps<ImagePredictChannels> {
  return (x, step, forward) => ({
    'query/score': step('query/score', () => forward() as Tensor<'float64'>),
    'query/layers': step('query/layers', () =>
      Object.entries(layerActivations(model, x, state)).map(([layer, output]) => ({
        layer,
        output: output as Tensor<'float64'>,
      })),
    ),
  })
}

/**
 * The network of a fitted image classifier, with its trained weights and in evaluation mode: a `NamedSequential` whose
 * first part `input` turns rows of pixels into images. Cut it (`net.split('act2')`) for Grad-CAM and the other
 * attribution methods, or read its layers with `layerActivations`. The `params` of a fitted value give it, those of
 * `session.fittedAt(t)` as it stood at step `t`.
 *
 * @param hyper - The classifier's hyperparameters (`estimator.hyper`).
 * @param params - The fitted parameters (`fitted.params`).
 * @returns The network.
 * @concept probing
 * @index function The network inside a fitted image classifier, to inspect.
 * @example
 * ```ts
 * import { imageClassifier, imageNetworkOf } from 'omai-engine/networks'
 * const est = imageClassifier({ epochs: 1 })
 * const rows = [[0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]]
 * const fitted = est.fit({ x: rows, y: [0, 1] })
 * const net = imageNetworkOf(est.hyper, fitted.params)
 * net.names().slice(0, 3) // => ['input', 'conv1', 'act1']
 * net.forward([[0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]]).shape // => [1, 2]
 * ```
 */
export function imageNetworkOf(hyper: ImageClassifierHyper, params: TrainerParams): NamedSequential {
  const classes = params.classes?.length ?? 2
  const net = build(imageOf({ x: zeros([1, params.d]) }, hyper), hyper, classes, makeKey(0))
  net.setParams(stateFromJson(params.params) as Params)
  net.setBuffers(stateFromJson(params.buffers) as Params)
  net.eval()
  return net
}
