/**
 * The echo state network as an estimator with typed observables: the readout of `esnFit` over a reservoir that stays
 * as it was drawn. A fit records the reservoir states the readout was fitted on and its weights; a query records the
 * states its inputs drive the reservoir through.
 */

import type { Chain } from '../estimator/bases/observable.ts'
import {
  type DirectValue,
  type ObservableDirectEstimator,
  observableEstimator,
} from '../estimator/bases/observable-direct.ts'
import { requireTargets } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import {
  type EsnGenerateOptions,
  type EsnModel,
  esnFit,
  esnGenerate,
  esnPredict,
  type Reservoir,
  reservoirStates,
} from '../nn/index.ts'
import { asTensor, squeeze, type Tensor, type TensorLike, toArray, toFlat, type Value } from '../tensor/index.ts'
import { type ChannelTable, onceChannel, traceTarget, valueTypes } from '../trace/index.ts'

/** The hyperparameters of {@link echoStateNetwork}. */
export interface EchoStateHyper {
  /** The reservoir, from `reservoir(options, key)`: its weights are random and stay fixed. */
  readonly reservoir: Reservoir
  /** Initial steps whose states are driven but not fitted (default 0). */
  readonly washout?: number
  /** The ridge penalty on the readout weights (default 1e-6). */
  readonly ridge?: number
}

/** What a fit of an echo state network records. */
export interface EchoStateFitChannels {
  /** The reservoir states of the training inputs `[steps, units]`. */
  readonly 'solver/states': Tensor<'float64'>
  /** The readout weights `[1 + inputs + units, outputs]`. */
  readonly 'solver/weights': Tensor<'float64'>
}

/** What lies behind a readout. */
export interface EchoStatePredictChannels {
  /** The reservoir states of the query's inputs `[queries, units]`. */
  readonly 'query/states': Tensor<'float64'>
}

const ECHO_FIT: ChannelTable<EchoStateFitChannels> = {
  'solver/states': onceChannel('the reservoir states of the training inputs', valueTypes.float64(['steps', 'units'])),
  'solver/weights': onceChannel('the readout weights', valueTypes.float64(['features', 'outputs'])),
}

const ECHO_PREDICT: ChannelTable<EchoStatePredictChannels> = {
  'query/states': onceChannel('the reservoir states of the query', valueTypes.float64(['queries', 'units'])),
}

/** The learnt parameters of an echo state network. */
export type EchoStateParams = {
  /** The readout weights `[1 + m + N][k]`. */
  readonly weights: number[][]
  /** The reservoir state after the last training input `[N]`. */
  readonly state: number[]
  /** The last training target `[k]`. */
  readonly last: number[]
}

/** The answers of an echo state network's query. */
export interface EchoStateAnswers {
  /** The readout over the query's inputs `[queries]` (`[queries, k]` for more than one output). */
  readonly predicted: Tensor
}

/** The verbs of a fitted echo state network. */
export interface EchoStateVerbs {
  /** The teacher-forced readout of an input sequence, from the zero state. */
  readonly predict: (inputs: TensorLike) => Tensor
  /** Continue past the training data ({@link esnGenerate}): predictions `[steps, k]`. */
  readonly generate: (steps: number, options?: EsnGenerateOptions) => Value
  /** The network as `esnPredict` and `esnGenerate` take it. */
  readonly model: EsnModel
}

/** An echo state network with observables. */
export type EchoStateEstimator = ObservableDirectEstimator<
  EchoStateHyper,
  DirectValue<EchoStateParams, EchoStateVerbs>,
  EchoStateAnswers,
  EchoStateFitChannels,
  EchoStatePredictChannels
>

const modelOf = (p: EchoStateParams, h: EchoStateHyper): EsnModel => ({
  reservoir: h.reservoir,
  weights: asTensor(p.weights) as Tensor,
  outputSize: p.last.length,
  state: asTensor(p.state) as Tensor,
  last: asTensor(p.last) as Tensor,
})

const echoChain =
  (model: EsnModel): Chain<EchoStateAnswers, EchoStatePredictChannels> =>
  (x, step) => ({
    answers: {
      predicted: step('predicted', () => {
        const out = esnPredict(model, x)
        return (model.outputSize === 1 ? squeeze(out, 1) : out) as Tensor
      }),
    },
    channels: { 'query/states': step('query/states', () => reservoirStates(model.reservoir, x) as Tensor<'float64'>) },
  })

/**
 * An echo state network (Jaeger 2001) as an estimator: the rows of `x` are an input sequence and `y` the targets at the
 * same steps (for a forecast, the input one step on), and only the linear readout is fitted, by ridge regression
 * (`esnFit`).
 *
 * @param hyper - The reservoir, the washout and the ridge penalty.
 * @returns The estimator.
 * @throws OmaiError with code `value` without targets, and the errors of `esnFit`.
 * @concept recurrent-networks
 * @index estimator Echo state network with a ridge readout, teacher forced or free running.
 * @example
 * ```ts
 * import { echoStateNetwork } from 'omai-engine/networks'
 * import { reservoir } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { arange, mul, sin, sliceAxis } from 'omai-engine/tensor'
 * const series = sin(mul(arange(0, 81), 0.3))
 * const x = sliceAxis(series, 0, 0, 80)
 * const y = sliceAxis(series, 0, 1, 81)
 * const esn = echoStateNetwork({ reservoir: reservoir({ units: 20, spectralRadius: 0.9 }, key(0)), washout: 5 })
 * esn.fit({ x, y }).predict(x).shape // => [80]
 * ```
 */
export function echoStateNetwork(hyper: EchoStateHyper): EchoStateEstimator {
  checkOptions('echo-state-network', hyper, { reservoir: 'any', washout: 'number', ridge: 'number' })
  return observableEstimator<
    EchoStateHyper,
    EchoStateParams,
    EchoStateVerbs,
    EchoStateAnswers,
    EchoStateFitChannels,
    EchoStatePredictChannels
  >(
    {
      name: 'echo-state-network',
      kind: 'regressor',
      defaults: hyper,
      channels: { fit: ECHO_FIT, predict: ECHO_PREDICT },
      fit: (data, h, options, report) => {
        const y = requireTargets(data, 'echoStateNetwork')
        const fitted = esnFit(h.reservoir, data.x, y, {
          ...(h.washout === undefined ? {} : { washout: h.washout }),
          ...(h.ridge === undefined ? {} : { ridge: h.ridge }),
          ...traceTarget(options),
        })
        const at = report.at(0)
        at('solver/states', () => reservoirStates(h.reservoir, data.x) as Tensor<'float64'>)
        at('solver/weights', () => fitted.weights as Tensor<'float64'>)
        return {
          weights: toArray(fitted.weights) as number[][],
          state: toFlat(fitted.state),
          last: toFlat(fitted.last),
        }
      },
      chain: (p, h) => echoChain(modelOf(p, h)),
      verbs: (p, h, chain) => {
        const model = modelOf(p, h)
        return {
          model,
          predict: (x) => chain(x).answers.predicted(),
          generate: (steps, options) => esnGenerate(model, steps, options),
        }
      },
    },
    hyper,
  )
}
