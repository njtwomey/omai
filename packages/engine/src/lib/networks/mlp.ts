/**
 * The multilayer perceptron estimators of scikit-learn (`MLPClassifier`, `MLPRegressor`) on the trainer base
 * (`nn/trainer`): fully connected layers of the hidden widths (`nn`'s `mlp`) with one activation between them, and
 * a logit per class (the classifier, trained on the mean cross-entropy) or one linear output per target (the regressor,
 * trained on half the mean squared error, scikit-learn's `squared_error`), plus scikit-learn's L2 penalty
 * `alpha |W|^2 / (2 n)` on the weights (not the biases; `n` the rows of the minibatch), by a gradient optimiser from the
 * `optimisers` slot over minibatches (Adam by default, scikit-learn's `adam`; `{ kind: 'sgd', momentum: 0.9, nesterov:
 * true }` is its `sgd`) or by L-BFGS over all the rows (its `lbfgs`), as a phase of `nn`'s trainer. The fitted value
 * has the verbs of its kind (`predict`, `predictProba`, `decisionFunction` and `score` for the classifier; `predict`
 * and `score`, R^2, for the regressor), the session and the tape of the trainer base.
 *
 * Differences from scikit-learn: the weights start from `nn`'s initialisation (PyTorch's), not scikit-learn's Glorot
 * draw, so seeded results agree in behaviour rather than digit for digit; two classes get two logits and a softmax,
 * where scikit-learn uses one logistic unit (the two models are the same); there is no stop on a loss plateau (the
 * `earlyStopping` callback of `nn` is the way to add one). Features (and, for the regressor, targets) are used as
 * given: as scikit-learn advises, put a scaler in front in a `pipeline`.
 */

import type { ClassifierAnswers, RegressorAnswers } from '../estimator/bases/observable.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { NETWORK_PREDICT, type NetworkPredictChannels } from '../learn/channels.ts'
import { crossEntropy, mse } from '../losses/index.ts'
import { type FitPhase, Identity, type Module, mlp, type Params, ReLU, Sigmoid, Tanh } from '../nn/index.ts'
import { layersOf, layerTree, sideBySideLayers } from '../nn/trainer/layers.ts'
import {
  CLASSIFIER_TRAINER_FIT,
  type ClassifierTrainerFitChannels,
  type NetworkSteps,
  type ObservableTrainerEstimator,
  observableTrainer,
  REGRESSOR_TRAINER_FIT,
  type RegressorTrainerFitChannels,
} from '../nn/trainer/observable-trainer.ts'
import { heldOutRows, trainerClasses } from '../nn/trainer/rows.ts'
import type { TrainerParticular } from '../nn/trainer/trainer.ts'
import { optimisers } from '../optim/index.ts'
import { choice, completeOption, dict, real, type SpaceValue } from '../space/index.ts'
import { add, asTensor, mul, reshape, square, sum, type Tensor, treePaths, type Value } from '../tensor/index.ts'

/**
 * The hyperparameters of {@link mlpClassifier} and {@link mlpRegressor}, with scikit-learn's names in the descriptions.
 *
 * @example
 * ```ts
 * import { mlpClassifier } from 'omai-engine/networks'
 * mlpClassifier({ hidden: [32, 16], activation: 'tanh' }).hyper.hidden // => [32, 16]
 * ```
 */
export interface MlpHyper {
  /**
   * The hidden widths (`hidden_layer_sizes`, default `[100]`); `[]` is multinomial logistic regression for the
   * classifier and ridge regression for the regressor.
   */
  readonly hidden: readonly number[]
  /** The hidden activation (`activation`): `relu` (default), `tanh`, `logistic` or `identity`. */
  readonly activation: 'relu' | 'tanh' | 'logistic' | 'identity'
  /** `gradient` (default): the `optimiser` over minibatches; `lbfgs`: L-BFGS over all the rows (`solver`). */
  readonly solver: 'gradient' | 'lbfgs'
  /** The `optimisers` option of the gradient solver (default Adam). */
  readonly optimiser: SpaceValue
  /** The learning rate of the gradient solver (`learning_rate_init`, default 0.001). */
  readonly learningRate: number
  /** A `schedules` option shaping the learning rate (default constant). */
  readonly schedule?: SpaceValue
  /** The strength of the L2 penalty on the weights (`alpha`, default 1e-4). */
  readonly alpha: number
  /** Passes over the rows for the gradient solver, iterations for L-BFGS (`max_iter`, default 200). */
  readonly epochs: number
  /** Minibatches in all for the gradient solver, instead of epochs. */
  readonly steps?: number
  /** The minibatch size (`batch_size`, default `min(200, n)`). */
  readonly batchSize?: number
  /** L-BFGS stops once the largest entry of the gradient is below this (`tol`, default 1e-4). */
  readonly tol: number
  /**
   * Hold out this share of the rows to log `eval/loss` and the kind's metric, `eval/accuracy` (classifier) or
   * `eval/rmse` (regressor) (default none).
   */
  readonly validationFraction?: number
  readonly clipNorm?: number
}

/**
 * The defaults, scikit-learn's (the same for `MLPClassifier` and `MLPRegressor`).
 *
 * @example
 * ```ts
 * import { MLP_DEFAULTS } from 'omai-engine/networks'
 * MLP_DEFAULTS.hidden // => [100]
 * ```
 */
export const MLP_DEFAULTS: MlpHyper = {
  hidden: [100],
  activation: 'relu',
  solver: 'gradient',
  optimiser: { kind: 'adam' },
  learningRate: 0.001,
  alpha: 1e-4,
  epochs: 200,
  tol: 1e-4,
}

const activations = { relu: ReLU, tanh: Tanh, logistic: Sigmoid, identity: Identity }

const rowsOf = (data: LearnData): number => asTensor(data.x).shape[0] ?? 0

const classCount = (data: LearnData): number => (trainerClasses('classifier', data, 'mlp-classifier') ?? [0, 1]).length

/** The regressor's outputs: one for a vector of targets, else the columns of the targets. */
const targetCount = (data: LearnData): number => {
  const y = data.y === undefined ? undefined : asTensor(data.y)
  return y === undefined || y.shape.length < 2 ? 1 : (y.shape[1] ?? 1)
}

/** The minibatch size: the one asked for, else scikit-learn's `min(200, n)`; all the training rows for L-BFGS. */
const batchOf = (h: MlpHyper, data: LearnData): number => {
  const rows = rowsOf(data) - heldOutRows(rowsOf(data), h.validationFraction)
  return h.solver === 'lbfgs' ? rows : Math.min(h.batchSize ?? 200, rows)
}

/** The sum of the squared weights of every layer, the biases left out (what scikit-learn's `alpha` penalises). */
const squaredWeights = (params: Params): Value =>
  Object.entries(treePaths(params))
    .filter(([path]) => path.endsWith('weight'))
    .reduce<Value>((total, [, w]) => add(total, sum(square(w))), asTensor(0))

/**
 * `mlpClassifier` with typed observables: a query reports the output and the hidden activations. A fit records its
 * training curves; everything else is off unless switched on.
 */
export type MlpClassifierEstimator = ObservableTrainerEstimator<
  MlpHyper,
  string,
  unknown,
  ClassifierAnswers,
  ClassifierTrainerFitChannels,
  NetworkPredictChannels
>

/**
 * `mlpRegressor` with typed observables: a query reports the output and the hidden activations. A fit records its
 * training curves; everything else is off unless switched on.
 */
export type MlpRegressorEstimator = ObservableTrainerEstimator<
  MlpHyper,
  string,
  unknown,
  RegressorAnswers,
  RegressorTrainerFitChannels,
  NetworkPredictChannels
>

/**
 * The multilayer perceptron classifier of scikit-learn (`MLPClassifier`) on the trainer base: hidden widths, activation,
 * a gradient optimiser over minibatches or L-BFGS over all the rows, and scikit-learn's L2 penalty on the weights.
 * `fit` returns the classifier verbs (`predict`, `predictProba`, `decisionFunction`, `score`) over the trained
 * network; `session` steps the training with the trainer base's paths; `with` changes any hyperparameter.
 *
 * @param hyper - Changes to the defaults (scikit-learn's: `[100]` ReLU units, Adam at 0.001, alpha 1e-4, 200 epochs).
 * @returns The estimator.
 * @index estimator Multilayer perceptron classifier (scikit-learn's MLPClassifier) on the trainer base.
 * @example
 * ```ts
 * import { mlpClassifier } from 'omai-engine/networks'
 * import { key } from 'omai-engine/random'
 * import { sum, toFlat } from 'omai-engine/tensor'
 * const data = { x: [[0, 0], [0, 1], [1, 0], [1, 1]], y: [0, 1, 1, 0] }
 * const net = mlpClassifier({ hidden: [8], activation: 'tanh', solver: 'lbfgs', epochs: 100 })
 * const fitted = net.fit(data, { key: key(0) })
 * toFlat(fitted.predict(data.x)) // => [0, 1, 1, 0]
 * Math.round(toFlat(sum(fitted.predictProba?.(data.x) ?? [], 1))[0] ?? 0) // => 1
 * ```
 */
export function mlpClassifier(hyper: Partial<MlpHyper> = {}): MlpClassifierEstimator {
  checkOptions('mlp-classifier', hyper, {
    hidden: 'any',
    activation: ['relu', 'tanh', 'logistic', 'identity'],
    solver: ['gradient', 'lbfgs'],
    optimiser: 'any',
    learningRate: 'number',
    schedule: 'any',
    alpha: 'number',
    epochs: 'number',
    steps: 'number',
    batchSize: 'number',
    tol: 'number',
    validationFraction: 'number',
    clipNorm: 'number',
  })
  return observableTrainer<
    MlpHyper,
    string,
    unknown,
    ClassifierAnswers,
    ClassifierTrainerFitChannels,
    NetworkPredictChannels
  >(
    {
      ...mlpParticular('classifier'),
      channels: { fit: CLASSIFIER_TRAINER_FIT, predict: NETWORK_PREDICT },
      query: mlpQuery,
    },
    withDefaults(hyper),
  )
}

/**
 * The multilayer perceptron regressor of scikit-learn (`MLPRegressor`) on the trainer base: hidden widths, activation,
 * one linear output per target, half the mean squared error (scikit-learn's `squared_error`), a gradient optimiser over
 * minibatches or L-BFGS over all the rows, and scikit-learn's L2 penalty on the weights. `fit` returns `predict`
 * (`[m]` for a vector of targets, `[m, k]` for `k` columns) and `score` (R^2) over the trained network; `session`
 * steps the training with the trainer base's paths; `with` changes any hyperparameter. Without hidden layers and with
 * L-BFGS it is ridge regression with the penalty `alpha` on the coefficients and none on the intercept.
 *
 * @param hyper - Changes to the defaults (scikit-learn's: `[100]` ReLU units, Adam at 0.001, alpha 1e-4, 200 epochs).
 * @returns The estimator.
 * @index estimator Multilayer perceptron regressor (scikit-learn's MLPRegressor) on the trainer base.
 * @example
 * ```ts
 * import { mlpRegressor } from 'omai-engine/networks'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const data = { x: [[0], [1], [2], [3]], y: [1, 3, 5, 7] }
 * const net = mlpRegressor({ hidden: [], solver: 'lbfgs', epochs: 100 })
 * const fitted = net.fit(data, { key: key(0) })
 * toFlat(fitted.predict(data.x)).map(Math.round) // => [1, 3, 5, 7]
 * ```
 */
export function mlpRegressor(hyper: Partial<MlpHyper> = {}): MlpRegressorEstimator {
  checkOptions('mlp-regressor', hyper, {
    hidden: 'any',
    activation: ['relu', 'tanh', 'logistic', 'identity'],
    solver: ['gradient', 'lbfgs'],
    optimiser: 'any',
    learningRate: 'number',
    schedule: 'any',
    alpha: 'number',
    epochs: 'number',
    steps: 'number',
    batchSize: 'number',
    tol: 'number',
    validationFraction: 'number',
    clipNorm: 'number',
  })
  return observableTrainer<
    MlpHyper,
    string,
    unknown,
    RegressorAnswers,
    RegressorTrainerFitChannels,
    NetworkPredictChannels
  >(
    {
      ...mlpParticular('regressor'),
      channels: { fit: REGRESSOR_TRAINER_FIT, predict: NETWORK_PREDICT },
      query: mlpQuery,
    },
    withDefaults(hyper),
  )
}

/** A query of an MLP: the rows through its layers, keeping what each activation gives. */
function mlpQuery(
  model: Module,
  state: { readonly params: Params; readonly buffers: Params },
): NetworkSteps<NetworkPredictChannels> {
  return (x, step, forward) => {
    const hidden = step('layers', () => {
      let h = asTensor(x) as Value
      const outputs: Value[] = []
      for (const layer of layersOf(model)) {
        const own = layerTree(state.params, layer)
        h = layer.module.apply(own, h, { train: false, buffers: layerTree(state.buffers, layer) })
        // A layer with no parameters is an activation: what it gives is a hidden layer's output.
        if (Object.keys(own).length === 0) outputs.push(h)
      }
      return sideBySideLayers(outputs, asTensor(x).shape[0] ?? 0)
    })
    return {
      'query/score': step('query/score', () => forward() as Tensor<'float64'>),
      'query/activations': step('query/activations', hidden),
    }
  }
}

/** The defaults with the changes given, the optimiser completed from its table. */
const withDefaults = (hyper: Partial<MlpHyper>): MlpHyper => ({
  ...MLP_DEFAULTS,
  ...hyper,
  optimiser: completeOption(optimisers, hyper.optimiser ?? MLP_DEFAULTS.optimiser),
})

/** Half the mean squared error over every target (scikit-learn's `squared_error`), targets shaped as the outputs. */
const halfSquaredError = (p: Value, t: Value): Value => mul(mse(p, reshape(t, p.shape)), 0.5)

/** What the classifier and the regressor share over the trainer base; the kind sets the outputs and the objective. */
const mlpParticular = (kind: 'classifier' | 'regressor'): TrainerParticular<MlpHyper> => ({
  name: kind === 'classifier' ? 'mlp-classifier' : 'mlp-regressor',
  kind,
  defaults: MLP_DEFAULTS,
  hyperSpace: (h) =>
    dict({
      activation: choice(['relu', 'tanh', 'logistic', 'identity'], { default: h.activation, label: 'activation' }),
      solver: choice(['gradient', 'lbfgs'], { default: h.solver, label: 'solver' }),
      optimiser: optimisers.space,
      learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
      alpha: real(0, 10, { default: h.alpha, label: 'L2 penalty' }),
    }),
  model: (data, h, key): Module => {
    const Activation = activations[h.activation]
    const d = asTensor(data.x).shape[1] ?? 1
    const outputs = kind === 'classifier' ? classCount(data) : targetCount(data)
    return mlp([d, ...h.hidden, outputs], { activation: () => new Activation(), key })
  },
  objective: () => (kind === 'classifier' ? (p, t) => crossEntropy(p, t) : halfSquaredError),
  penalty: (h, data) => {
    const scale = h.alpha / (2 * batchOf(h, data))
    return (params) => mul(squaredWeights(params), scale)
  },
  optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
  settings: (h, data) => {
    const phases: readonly FitPhase[] | undefined =
      h.solver === 'lbfgs' ? [{ name: 'lbfgs', lbfgs: { gradTol: h.tol }, steps: h.epochs }] : undefined
    return {
      learningRate: h.learningRate,
      epochs: h.epochs,
      batchSize: batchOf(h, data),
      ...(phases === undefined ? {} : { phases }),
      ...(h.schedule === undefined ? {} : { schedule: h.schedule }),
      ...(h.steps === undefined || h.solver === 'lbfgs' ? {} : { steps: h.steps }),
      ...(h.clipNorm === undefined ? {} : { clipNorm: h.clipNorm }),
      ...(h.validationFraction === undefined ? {} : { validationFraction: h.validationFraction }),
    }
  },
})
