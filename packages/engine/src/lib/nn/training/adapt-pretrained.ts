/**
 * Adapting a pretrained encoder to a new task by one of the four routes every transfer comparison needs: a linear
 * probe (the encoder frozen, a fresh head trained), fine-tuning (both trained from a fresh head), probing then
 * fine-tuning (LP-FT, which starts fine-tuning from the trained probe so the head's noise does not distort the features), and
 * training from scratch (the same network from a fresh initialisation). Layer-wise learning-rate decay gives the
 * layers nearer the input smaller rates.
 */

import { OmaiError } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import type { TabularData } from '../../data/index.ts'
import { type GradientTransformation, multiTransform } from '../../optim/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import { isValue, type Value } from '../../tensor/index.ts'
import { Sequential } from '../module/containers.ts'
import type { Module, Params } from '../module/module.ts'
import { fit } from './fit.ts'

/** How the pretrained encoder is used: see {@link adaptPretrained}. */
export type AdaptRoute = 'probe' | 'fine-tune' | 'probe-then-fine-tune' | 'scratch'

/** Options of {@link adaptPretrained}. */
export interface AdaptPretrainedOptions {
  /** The route. */
  readonly route: AdaptRoute
  /** A fresh head from a key (a module on the encoder's output). */
  readonly head: (key: Key) => Module
  /** The loss of predictions and targets. */
  readonly loss: (prediction: Value, target: Value) => Value
  /** The optimiser for a learning rate, for example `(rate) => adam({ learningRate: rate })`. */
  readonly optimizer: (learningRate: number) => GradientTransformation
  /** The learning rate of the head (and of the top layer under layer-wise decay). */
  readonly learningRate: number
  /** The epochs of the training (the fine-tuning stage of probe-then-fine-tune). */
  readonly epochs: number
  /** The epochs of the probe stage of probe-then-fine-tune (default `epochs`). */
  readonly probeEpochs?: number
  /** Layer-wise decay in (0, 1]: encoder layer `l` of `L` trains at `learningRate decay^(L + 1 - l)` (ELECTRA, BEiT). Not for the probe. */
  readonly layerDecay?: number
  /** Minibatch size (default the whole dataset). */
  readonly batchSize?: number
  /** The encoder's parameters to start from, loaded into it first (default its current ones); pass the same tree to every route to compare them. */
  readonly pretrained?: Params
  /** Shuffling and head-initialisation keys derive from this (default key(0)). */
  readonly key?: Key
}

/** The result of {@link adaptPretrained}. */
export interface AdaptPretrainedResult {
  /** The encoder and the head as one module, holding the trained parameters. */
  readonly model: Sequential
  /** The head after the probe stage of probe-then-fine-tune. */
  readonly probeHead?: Params
  /** The loss of every step, the probe stage first. */
  readonly losses: readonly number[]
  /** The steps each stage took: name, first step, count. */
  readonly stages: readonly { readonly name: string; readonly start: number; readonly steps: number }[]
}

/** A tree of the parameters' shape whose leaves are labels given by the path of each leaf. */
function labelled(params: Params, label: (path: readonly string[]) => string, path: readonly string[] = []): Params {
  return Object.fromEntries(
    Object.entries(params).map(([name, value]) => [
      name,
      isValue(value) ? label([...path, name]) : labelled(value as Params, label, [...path, name]),
    ]),
  )
}

/**
 * Adapt a pretrained encoder to a task by a route, as one call: `probe` freezes the encoder and trains a fresh head;
 * `fine-tune` trains both from a fresh head; `probe-then-fine-tune` (LP-FT, Kumar et al. 2022) probes for `probeEpochs`
 * and then fine-tunes from the trained head; `scratch` trains the same network from a fresh initialisation. The
 * encoder is a module whose output feeds the head; the pair is a `Sequential`. The encoder is trained in place on the
 * routes that train it and unfrozen on return; give every route the same `pretrained` tree to start each from it.
 * With `layerDecay` the layers of the encoder (its children that own parameters, in order) get the learning rates
 * `learningRate decay^(L + 1 - l)`, so the layer next to the head trains at `learningRate decay` and the head at `learningRate`.
 *
 * @param encoder - The pretrained encoder.
 * @param data - The training data (features and targets).
 * @param options - Route, head, loss, optimiser, rate, epochs, layer decay, batch size, starting parameters and key.
 * @returns The model with trained parameters, the probe head when there was a probe stage, the losses and the stages.
 * @throws OmaiError with code `value` for a layer decay outside (0, 1], or a layer decay with the probe route.
 * @concept transfer-learning
 * @reference Kumar et al. (2022), Fine-tuning can distort pretrained features and underperform out-of-distribution.
 * @index function Adapt a pretrained encoder by probe, fine-tune, LP-FT or scratch, with layer decay.
 * @example
 * ```ts
 * import { adaptPretrained, mlp, Linear } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { mse } from 'omai-engine/losses'
 * import { xy } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * const data = xy([[0], [1], [2], [3]], [[1], [3], [5], [7]])
 * const out = adaptPretrained(mlp([1, 4], { key: key(0) }), data, {
 *   route: 'probe',
 *   head: (k) => new Linear(4, 1, { key: k }),
 *   loss: (p, t) => mse(p, t),
 *   optimizer: (rate) => sgd({ learningRate: rate }),
 *   learningRate: 0.01,
 *   epochs: 50,
 * })
 * out.losses.length // => 50
 * ```
 */
export function adaptPretrained(
  encoder: Module,
  data: TabularData,
  options: AdaptPretrainedOptions,
): AdaptPretrainedResult {
  const decay = options.layerDecay
  if (decay !== undefined && !(decay > 0 && decay <= 1))
    throw new OmaiError('value', `adaptPretrained: layerDecay must be in (0, 1], got ${decay}`)
  if (decay !== undefined && options.route === 'probe')
    throw new OmaiError(
      'value',
      'adaptPretrained: layer decay applies to the layers a route trains; the probe trains only the head',
    )
  const base = resolveKey(options, 'adaptPretrained')
  if (options.pretrained !== undefined) encoder.setParams(options.pretrained)
  if (options.route === 'scratch') encoder.resetParameters(foldIn(base, 1))
  const model = new Sequential(encoder, options.head(foldIn(base, 0)))
  // Layers of the encoder: its children that own parameters, in order; everything else of the encoder is layer 0.
  const layerOf = new Map(
    encoder
      .children()
      .filter(([name]) => encoder.params[name] !== undefined && Object.keys(encoder.params[name] as Params).length > 0)
      .map(([name], i) => [name, i + 1] as const),
  )
  const depth = layerOf.size
  const optimizerFor = (): GradientTransformation => {
    if (decay === undefined) return options.optimizer(options.learningRate)
    const labels = labelled(model.params, ([part, child]) =>
      part === '1' ? 'head' : `layer${layerOf.get(child ?? '') ?? 0}`,
    )
    const transforms: Record<string, GradientTransformation> = { head: options.optimizer(options.learningRate) }
    for (let l = 0; l <= depth; l++)
      transforms[`layer${l}`] = options.optimizer(options.learningRate * decay ** (depth + 1 - l))
    return multiTransform(transforms, labels)
  }
  const losses: number[] = []
  const stages: { name: string; start: number; steps: number }[] = []
  const train = (name: string, epochs: number, stage: number, optimizer: GradientTransformation): void => {
    const run = fit(model, data, {
      loss: options.loss,
      optimizer,
      epochs,
      ...(options.batchSize === undefined ? {} : { batchSize: options.batchSize }),
      key: foldIn(base, 10 + stage),
    })
    stages.push({ name, start: losses.length, steps: run.steps })
    for (const v of run.losses) losses.push(v)
  }
  let probeHead: Params | undefined
  try {
    if (options.route === 'probe' || options.route === 'probe-then-fine-tune') {
      encoder.requiresGrad(false)
      train(
        'probe',
        options.route === 'probe' ? options.epochs : (options.probeEpochs ?? options.epochs),
        0,
        options.optimizer(options.learningRate),
      )
      probeHead = model.params['1'] as Params
      encoder.requiresGrad(true)
    }
    if (options.route !== 'probe') train('fine-tune', options.epochs, 1, optimizerFor())
  } finally {
    encoder.requiresGrad(true)
  }
  return {
    model,
    ...(options.route === 'probe-then-fine-tune' && probeHead !== undefined ? { probeHead } : {}),
    losses,
    stages,
  }
}
