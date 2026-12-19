/**
 * Bayes by Backprop (Blundell et al. 2015) as estimators on the trainer base (`nn/trainer`): `bayesByBackpropRegressor`
 * (a Gaussian likelihood with a known or a learned observation noise) and `bayesByBackpropClassifier` (a categorical
 * likelihood). The network is `nn`'s `bayesianMlp`: every weight and bias has a mean-field Gaussian posterior and a Gaussian
 * prior, and the forward estimator (`bayesEstimators`: weight sampling, local reparameterisation, flipout) is a
 * hyperparameter. The objective is the negative ELBO per training row: the minibatch's negative log-likelihood plus the
 * closed-form KL divided by the number of training rows, with an optional linear warm-up of the KL weight (annealing). Beyond
 * the base's paths the tape holds, at any logged step, the data term, the KL and the ELBO of the whole training set, the
 * posterior's mean scale, the noise and the predictive on a grid, so a view can play the posterior as it forms. A fitted
 * network predicts by the posterior mean (`predict`), by the average over weight draws (`predictive`, with the epistemic and
 * aleatoric variances), and holds its parameters (`posterior`).
 */

import type { Json } from '../base/index.ts'
import { maxOf, minOf } from '../base/index.ts'
import type { IterativeSession } from '../estimator/bases/iterative.ts'
import type { ClassifierAnswers, RegressorAnswers } from '../estimator/bases/observable.ts'
import type { FittedFacts, LearnData, Verbs } from '../estimator/estimator.ts'
import { labelTensor } from '../estimator/labels.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { BAYES_FIT, BAYES_PREDICT, type BayesFitChannels, type BayesPredictChannels } from '../learn/channels.ts'
import {
  bayesEstimators,
  bayesianElbo,
  bayesianMlp,
  categoricalLikelihood,
  GaussianNoiseHead,
  GELU,
  gaussianLikelihood,
  klPenalty,
  klWarmup,
  type Likelihood,
  type Module,
  mcPredictive,
  meanNll,
  networkKl,
  type Params,
  type PredictiveSummary,
  ReLU,
  Sequential,
  SiLU,
  Tanh,
  type TrainState,
} from '../nn/index.ts'
import {
  CLASSIFIER_TRAINER_FIT,
  type ClassifierTrainerFitChannels,
  type NetworkSteps,
  type ObservableTrainerEstimator,
  observableTrainer,
  REGRESSOR_TRAINER_FIT,
  type RegressorTrainerFitChannels,
} from '../nn/trainer/observable-trainer.ts'
import { trainerClasses } from '../nn/trainer/rows.ts'
import type { TrainerFitted, TrainerParams, TrainerPath } from '../nn/trainer/trainer.ts'
import { optimisers } from '../optim/index.ts'
import { foldIn, type Key, key as makeKey } from '../random/index.ts'
import { completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  argmax,
  asTensor,
  equal,
  item,
  linspace,
  mean,
  reshape,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import { type ChannelTable, type Contract, derived } from '../trace/index.ts'

/** The paths a Bayes by Backprop trainer's session adds to the trainer base's. */
export type BayesByBackpropPath =
  | 'bnn/kl'
  | 'bnn/nll'
  | 'bnn/elbo'
  | 'bnn/klWeight'
  | 'bnn/posteriorScale'
  | 'bnn/noise'
  | 'bnn/predictive'

/** The hyperparameters of the Bayes by Backprop trainers. */
export interface BayesByBackpropHyper {
  /** The hidden widths (default `[32]`); the input width is the data's and the output width the targets'. */
  readonly hidden: readonly number[]
  /** The hidden activation: `tanh` (default), `relu`, `gelu` or `silu`. */
  readonly activation: 'tanh' | 'relu' | 'gelu' | 'silu'
  /** The `bayesEstimators` option: `{ kind: 'local' }` (default), `weight` or `flipout`. */
  readonly estimator: SpaceValue
  /** The prior standard deviation of every weight and bias (default 1). */
  readonly priorScale: number
  /** The initial posterior standard deviation of every weight and bias (default 0.05). */
  readonly initialScale: number
  /** The parameterisation of the posterior scale: `softplus` (default) or `log`. */
  readonly parameterisation: 'softplus' | 'log'
  /** Regression: the known observation noise. Left out, the noise is learned, one standard deviation per output. */
  readonly noise?: number
  /** Regression with a learned noise: its initial value (default 0.5). */
  readonly initialNoise: number
  /** The weight of the KL term (default 1: the ELBO). */
  readonly klWeight: number
  /** Steps over which the KL weight rises linearly from 0 to its value (default 0: no annealing). */
  readonly klWarmup: number
  /** The weight draws of `predictive` and `predictProba` (default 50). */
  readonly predictSamples: number
  /** The `optimisers` option; the learning rate and schedule are separate. */
  readonly optimiser: SpaceValue
  readonly learningRate: number
  /** A `schedules` option shaping the learning rate (default constant). */
  readonly schedule?: SpaceValue
  readonly epochs: number
  /** Minibatches in all, instead of epochs. */
  readonly steps?: number
  /** Minibatch size (default the whole data). */
  readonly batchSize?: number
  readonly clipNorm?: number
  /** The draws of the data term of the probes `bnn/nll` and `bnn/elbo` (default 5). */
  readonly probeDraws: number
  /** The points and draws of the probe `bnn/predictive`, a grid over a single input's range (defaults 60 and 30). */
  readonly gridPoints: number
  readonly gridDraws: number
}

/** The default hyperparameters. */
export const BAYES_BY_BACKPROP_DEFAULTS: BayesByBackpropHyper = {
  hidden: [32],
  activation: 'tanh',
  estimator: { kind: 'local' },
  priorScale: 1,
  initialScale: 0.05,
  parameterisation: 'softplus',
  initialNoise: 0.5,
  klWeight: 1,
  klWarmup: 0,
  predictSamples: 50,
  optimiser: { kind: 'adam' },
  learningRate: 0.01,
  epochs: 100,
  probeDraws: 5,
  gridPoints: 60,
  gridDraws: 30,
}

/** What a fitted Bayes by Backprop network offers beyond the verbs of its kind. */
export interface BayesByBackpropVerbs {
  /** The network and its trained parameters. */
  readonly network: Module
  readonly state: { readonly params: Params; readonly buffers: Params }
  readonly likelihood: Likelihood
  /** Point predictions `[m]` (labels for the classifier) from the network at the posterior means (the classifier: the average over weight draws). */
  readonly predict: (x: TensorLike) => Tensor
  /**
   * The Monte Carlo predictive at inputs: the mean (class probabilities for a classifier), the epistemic and aleatoric
   * variances, and for a classifier the entropy and the mutual information.
   */
  readonly predictive: (x: TensorLike, options?: { readonly samples?: number; readonly key?: Key }) => PredictiveSummary
  /** The closed-form KL from the posterior to the prior at the trained parameters, in nats. */
  readonly kl: () => number
  /** The posterior's means and standard deviations by parameter path, `{ 'weight_mu': ..., 'weight_scale': ... }` flattened per layer. */
  readonly posterior: () => Readonly<Record<string, Tensor>>
}

/** A fitted Bayes by Backprop trainer: the trainer base's fitted value and the Bayesian verbs. */
export type BayesByBackpropFitted = TrainerFitted & BayesByBackpropVerbs

/** A session of Bayes by Backprop training: the trainer base's, whose `fittedAt(t)` has the Bayesian verbs. */
export type BayesByBackpropSession = IterativeSession<
  TrainState,
  TrainerParams,
  Verbs & FittedFacts & BayesByBackpropVerbs,
  TrainerPath<BayesByBackpropPath>
>

/**
 * A Bayes by Backprop estimator: the trainer base's with typed observables and the Bayesian verbs on what it fits. The
 * defaults are those of the regressor; the classifier's has a classifier's answers and curves.
 */
export type BayesByBackpropEstimator<
  A = RegressorAnswers,
  F = RegressorTrainerFitChannels & BayesFitChannels,
> = ObservableTrainerEstimator<
  BayesByBackpropHyper,
  BayesByBackpropPath,
  BayesByBackpropVerbs,
  A,
  F,
  BayesPredictChannels
>

/** The classifier's {@link BayesByBackpropEstimator}. */
export type BayesByBackpropClassifierEstimator = BayesByBackpropEstimator<
  ClassifierAnswers,
  ClassifierTrainerFitChannels & BayesFitChannels
>

const outputsOf = (kind: 'regressor' | 'classifier', data: LearnData): number => {
  if (kind === 'classifier') return classesOf(data).length
  const y = data.y === undefined ? undefined : asTensor(data.y)
  return y === undefined || y.shape.length < 2 ? 1 : (y.shape[1] ?? 1)
}

/** The class labels of a classification data set, sorted (the trainer base takes them as indices `0 .. k - 1`). */
const classesOf = (data: LearnData): number[] =>
  trainerClasses('classifier', data, 'bayes-by-backprop-classifier') ?? [0, 1]

const likelihoodOf = (kind: 'regressor' | 'classifier', h: BayesByBackpropHyper): Likelihood =>
  kind === 'classifier' ? categoricalLikelihood() : gaussianLikelihood(h.noise === undefined ? {} : { noise: h.noise })

const activationOf = (name: BayesByBackpropHyper['activation']): (() => Module) => {
  const table = { tanh: Tanh, relu: ReLU, gelu: GELU, silu: SiLU }
  const Activation = table[name]
  return () => new Activation()
}

const klWeightOf = (h: BayesByBackpropHyper): ((step: number) => number) => {
  const ramp = h.klWarmup > 0 ? klWarmup(h.klWarmup) : () => 1
  return (step) => h.klWeight * ramp(step)
}

const build = (kind: 'regressor' | 'classifier', data: LearnData, h: BayesByBackpropHyper, key: Key): Sequential => {
  const outputs = outputsOf(kind, data)
  const body = bayesianMlp([asTensor(data.x).shape[1] ?? 1, ...h.hidden, outputs], {
    activation: activationOf(h.activation),
    estimator: bayesEstimators.optionOf(h.estimator).name as 'weight' | 'local' | 'flipout',
    priorScale: h.priorScale,
    initialScale: h.initialScale,
    parameterisation: h.parameterisation,
    key,
  })
  return kind === 'regressor' && h.noise === undefined
    ? new Sequential(...body.layers, new GaussianNoiseHead(outputs, { initialNoise: h.initialNoise }))
    : body
}

/** The posterior scales of a network's parameters as numbers: the mean of every standard deviation, over all its layers. */
function meanScale(model: Module, params: Params): number {
  let total = 0
  let count = 0
  const visit = (m: Module<never, unknown>, p: Params): void => {
    const scales = (m as { scales?: (q: Params) => Tensor }).scales
    if (typeof scales === 'function') {
      const s = scales.call(m, p)
      const size = s.shape[0] ?? 0
      total += item(mean(s)) * size
      count += size
    }
    for (const [name, child] of m.children()) visit(child, (p[name] ?? {}) as Params)
  }
  visit(model, params)
  return count === 0 ? Number.NaN : total / count
}

// The weight draws of a fitted network's predictive when the caller gives no key: fixed, so the verbs and the query
// agree, and neither a fit's exposition nor a prediction reads the default context.
const PREDICTIVE_KEY: Key = makeKey(0)

function verbsOf(
  kind: 'regressor' | 'classifier',
  model: Module,
  state: { readonly params: Params; readonly buffers: Params },
  data: LearnData,
  h: BayesByBackpropHyper,
): BayesByBackpropVerbs & Verbs & FittedFacts {
  const likelihood = likelihoodOf(kind, h)
  const predictive = (
    x: TensorLike,
    options: { readonly samples?: number; readonly key?: Key } = {},
  ): PredictiveSummary =>
    mcPredictive(model, state.params, x, {
      likelihood,
      samples: options.samples ?? h.predictSamples,
      key: options.key ?? PREDICTIVE_KEY,
    })
  const verbs: Omit<BayesByBackpropVerbs, 'predict'> = {
    network: model,
    state,
    likelihood,
    predictive,
    kl: () => item(networkKl(model, state.params)),
    posterior: () => {
      const out: Record<string, Tensor> = {}
      const visit = (m: Module<never, unknown>, p: Params, path: string): void => {
        const layer = m as {
          posterior?: (q: Params) => { weightMean: Value; weightScale: Value; biasMean?: Value; biasScale?: Value }
        }
        if (typeof layer.posterior === 'function') {
          const q = layer.posterior(p)
          out[`${path}weight_mean`] = q.weightMean as Tensor
          out[`${path}weight_scale`] = q.weightScale as Tensor
          if (q.biasMean !== undefined) out[`${path}bias_mean`] = q.biasMean as Tensor
          if (q.biasScale !== undefined) out[`${path}bias_scale`] = q.biasScale as Tensor
        }
        for (const [name, child] of m.children()) visit(child, (p[name] ?? {}) as Params, `${path}${name}.`)
      }
      visit(model, state.params, '')
      return out
    },
  }
  if (kind === 'regressor')
    return {
      ...verbs,
      // the prediction of the mean network, as a vector for one output
      predict: (x) => {
        const f = likelihood.meanOf(model.apply(state.params, asTensor(x) as Value, { train: false }))
        return (f.shape.length === 2 && f.shape[1] === 1 ? reshape(f, [f.shape[0] ?? 0]) : f) as Tensor
      },
    }
  const classes = classesOf(data)
  return {
    ...verbs,
    classes,
    predictProba: (x) => predictive(x).mean,
    predict: (x) => {
      const index = argmax(predictive(x).mean, 1)
      return labelTensor(classes.reduce<Value>((label, value, i) => where(equal(index, i), value, label), index))
    },
  }
}

/** A query of a Bayesian network: the mean network's output and the spread of the draws from the posterior. */
function bayesQuery(kind: 'regressor' | 'classifier') {
  return (
    model: Module,
    state: { readonly params: Params; readonly buffers: Params },
    _data: LearnData,
    h: BayesByBackpropHyper,
  ): NetworkSteps<BayesPredictChannels> => {
    const likelihood = likelihoodOf(kind, h)
    return (x, step, forward) => ({
      'query/score': step('query/score', () => likelihood.meanOf(forward()) as Tensor<'float64'>),
      'query/predictive': step('query/predictive', () => {
        const options = { likelihood, samples: h.predictSamples, key: PREDICTIVE_KEY }
        const p = mcPredictive(model, state.params, x, options)
        return {
          mean: p.mean as Tensor<'float64'>,
          sd: p.sd as Tensor<'float64'>,
          epistemic: p.epistemic as Tensor<'float64'>,
        }
      }),
    })
  }
}

function bayesByBackpropTrainer<A, F>(kind: 'regressor' | 'classifier'): BayesByBackpropEstimator<A, F> {
  const completed = (changes: Partial<BayesByBackpropHyper>): BayesByBackpropHyper => ({
    ...BAYES_BY_BACKPROP_DEFAULTS,
    ...changes,
    estimator: completeOption(bayesEstimators, changes.estimator ?? BAYES_BY_BACKPROP_DEFAULTS.estimator),
    optimiser: completeOption(optimisers, changes.optimiser ?? BAYES_BY_BACKPROP_DEFAULTS.optimiser),
  })
  const curves = kind === 'classifier' ? CLASSIFIER_TRAINER_FIT : REGRESSOR_TRAINER_FIT
  return observableTrainer<BayesByBackpropHyper, BayesByBackpropPath, BayesByBackpropVerbs, A, F, BayesPredictChannels>(
    {
      channels: { fit: { ...curves, ...BAYES_FIT } as unknown as ChannelTable<F>, predict: BAYES_PREDICT },
      query: bayesQuery(kind),
      update: (h, changes) => completed({ ...h, ...changes }),
      name: kind === 'regressor' ? 'bayes-by-backprop-regressor' : 'bayes-by-backprop-classifier',
      kind,
      defaults: BAYES_BY_BACKPROP_DEFAULTS,
      hyperSpace: (h) =>
        dict({
          estimator: bayesEstimators.space,
          optimiser: optimisers.space,
          priorScale: real(0.01, 100, { log: true, default: h.priorScale, label: 'prior scale' }),
          initialScale: real(1e-3, 1, { log: true, default: h.initialScale, label: 'initial posterior scale' }),
          klWeight: real(0, 10, { default: h.klWeight, label: 'KL weight' }),
          learningRate: real(1e-4, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
          predictSamples: int(2, 1000, { default: h.predictSamples, label: 'predictive draws' }),
        }),
      model: (data, h, key) => build(kind, data, h, key),
      objective: (h) => meanNll(likelihoodOf(kind, h)),
      penalty: (h, data, model) =>
        klPenalty(model, { dataSize: asTensor(data.x).shape[0] ?? 1, klWeight: klWeightOf(h) }),
      optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
      settings: (h) => ({
        learningRate: h.learningRate,
        epochs: h.epochs,
        ...(h.schedule === undefined ? {} : { schedule: h.schedule }),
        ...(h.steps === undefined ? {} : { steps: h.steps }),
        ...(h.batchSize === undefined ? {} : { batchSize: h.batchSize }),
        ...(h.clipNorm === undefined ? {} : { clipNorm: h.clipNorm }),
      }),
      metrics: (h) =>
        kind === 'classifier'
          ? {
              accuracy: (p, t) => {
                const k = p.shape[1] ?? 1
                const f = toFlat(p)
                const y = toFlat(t)
                let hits = 0
                for (let i = 0; i < y.length; i++) {
                  let best = 0
                  for (let c = 1; c < k; c++) if ((f[i * k + c] as number) > (f[i * k + best] as number)) best = c
                  if (best === y[i]) hits++
                }
                return hits / Math.max(1, y.length)
              },
            }
          : {
              rmse: (p, t) => {
                const f = toFlat(likelihoodOf(kind, h).meanOf(p))
                const y = toFlat(t)
                return Math.sqrt(f.reduce((s, v, i) => s + (v - (y[i] ?? 0)) ** 2, 0) / Math.max(1, f.length))
              },
            },
      verbs: (model, state, data, h) =>
        verbsOf(kind, model, state, data, h) as BayesByBackpropVerbs & Record<string, unknown>,
      contract: (data, h): Contract<TrainState, BayesByBackpropPath> => {
        const model = build(kind, data, h, makeKey(0))
        const likelihood = likelihoodOf(kind, h)
        const x = asTensor(data.x) as Value
        const y = asTensor(data.y ?? [0]) as Value
        const n = asTensor(data.x).shape[0] ?? 1
        const weight = klWeightOf(h)
        const terms = (s: TrainState): { readonly nll: number; readonly kl: number } => {
          let nll = 0
          for (let d = 0; d < h.probeDraws; d++)
            nll += item(
              bayesianElbo(model, s.params, { x, y }, { likelihood, dataSize: n, key: foldIn(makeKey(s.step), d) }).nll,
            )
          return { nll: nll / h.probeDraws, kl: item(networkKl(model, s.params)) }
        }
        const out: Record<string, ReturnType<typeof derived<TrainState>>> = {
          'bnn/kl': derived<TrainState>({
            description: 'the KL divergence from the posterior to the prior, in nats (closed form)',
            compute: (s) => item(networkKl(model, s.params)),
          }),
          'bnn/nll': derived<TrainState>({
            description: 'the data term: the negative log-likelihood of the training set at weight draws, averaged',
            cost: 'dear',
            compute: (s) => terms(s).nll,
          }),
          'bnn/elbo': derived<TrainState>({
            description: 'the evidence lower bound of the training set (data term and KL at weight 1)',
            cost: 'dear',
            compute: (s) => {
              const t = terms(s)
              return -(t.nll + t.kl)
            },
          }),
          'bnn/klWeight': derived<TrainState>({
            description: 'the weight of the KL term at this step (annealing)',
            compute: (s) => weight(s.step),
          }),
          'bnn/posteriorScale': derived<TrainState>({
            description: 'the mean posterior standard deviation over all weights and biases',
            compute: (s) => meanScale(model, s.params),
          }),
          'bnn/noise': derived<TrainState>({
            description: 'the observation noise standard deviation (the known value, or the learned one, per output)',
            compute: (s) => {
              if (kind !== 'regressor') return null
              if (h.noise !== undefined) return h.noise
              const v = likelihood.noiseVariance(model.apply(s.params, x, { train: false }))
              return Array.from(toFlat(mean(v, 0))).map((q) => Math.sqrt(q)) as Json
            },
          }),
        }
        if (kind === 'regressor' && (asTensor(data.x).shape[1] ?? 1) === 1) {
          const lo = minOf(toFlat(x))
          const hi = maxOf(toFlat(x))
          const pad = 0.25 * (hi - lo)
          const grid = reshape(linspace(lo - pad, hi + pad, h.gridPoints), [h.gridPoints, 1])
          out['bnn/predictive'] = derived<TrainState>({
            description:
              'the predictive mean and standard deviations (total, epistemic) on a grid over the input range',
            cost: 'dear',
            compute: (s) => {
              const p = mcPredictive(model, s.params, grid, {
                likelihood,
                samples: h.gridDraws,
                key: foldIn(makeKey(s.step), 99),
              })
              return {
                x: Array.from(toFlat(grid)),
                mean: Array.from(toFlat(p.mean)),
                sd: Array.from(toFlat(p.sd)),
                epistemicSd: Array.from(toFlat(p.epistemic)).map(Math.sqrt),
              }
            },
          })
        }
        return out as unknown as Contract<TrainState, BayesByBackpropPath>
      },
    },
    completed({}),
  )
}

/**
 * A Bayesian neural network for regression trained by Bayes by Backprop: mean-field Gaussian posterior over every weight
 * and bias, the negative ELBO per row as the objective, a Gaussian likelihood with a known (`noise`) or a learned noise.
 * `fit(data)` trains `bayesianMlp([d, ...hidden, outputs])`; `with(...)` changes any hyperparameter, the forward estimator
 * and the optimiser included. The fitted value predicts by the posterior mean (`predict`) and by Monte Carlo
 * (`predictive`, with the epistemic and aleatoric variances).
 *
 * @concept bayesian-neural-networks
 * @index estimator Bayes by Backprop regression network: mean-field weights, ELBO, local reparameterisation or flipout.
 * @example
 * ```ts
 * import { bayesByBackpropRegressor } from 'omai-engine/networks'
 * import { key } from 'omai-engine/random'
 * import { linspace, mul, reshape } from 'omai-engine/tensor'
 * const t = linspace(-1, 1, 20)
 * const x = reshape(t, [20, 1])
 * const y = mul(t, 2)
 * const fit = bayesByBackpropRegressor({ hidden: [], noise: 0.1, epochs: 20 }).fit({ x, y }, { key: key(1) })
 * fit.predictive([[0.5]], { samples: 4 }).mean.shape // => [1, 1]
 * ```
 */
export const bayesByBackpropRegressor: EstimatorFactory<BayesByBackpropEstimator> = estimatorFactory(
  bayesByBackpropTrainer('regressor'),
  {
    hidden: 'any',
    activation: ['relu', 'tanh', 'gelu', 'silu'],
    estimator: 'any',
    priorScale: 'number',
    initialScale: 'number',
    parameterisation: ['log', 'softplus'],
    noise: 'number',
    initialNoise: 'number',
    klWeight: 'number',
    klWarmup: 'number',
    predictSamples: 'number',
    optimiser: 'any',
    learningRate: 'number',
    schedule: 'any',
    epochs: 'number',
    steps: 'number',
    batchSize: 'number',
    clipNorm: 'number',
    probeDraws: 'number',
    gridPoints: 'number',
    gridDraws: 'number',
  },
)

/**
 * A Bayesian neural network classifier trained by Bayes by Backprop: a logit per class, a categorical likelihood. The
 * fitted value's `predictProba` is the average of the softmax over weight draws.
 *
 * @concept bayesian-neural-networks
 * @index estimator Bayes by Backprop classification network: mean-field weights, categorical ELBO.
 * @example
 * ```ts
 * import { bayesByBackpropClassifier } from 'omai-engine/networks'
 * bayesByBackpropClassifier().name // => 'bayes-by-backprop-classifier'
 * ```
 */
export const bayesByBackpropClassifier: EstimatorFactory<BayesByBackpropClassifierEstimator> = estimatorFactory(
  bayesByBackpropTrainer('classifier'),
  {
    hidden: 'any',
    activation: ['relu', 'tanh', 'gelu', 'silu'],
    estimator: 'any',
    priorScale: 'number',
    initialScale: 'number',
    parameterisation: ['log', 'softplus'],
    noise: 'number',
    initialNoise: 'number',
    klWeight: 'number',
    klWarmup: 'number',
    predictSamples: 'number',
    optimiser: 'any',
    learningRate: 'number',
    schedule: 'any',
    epochs: 'number',
    steps: 'number',
    batchSize: 'number',
    clipNorm: 'number',
    probeDraws: 'number',
    gridPoints: 'number',
    gridDraws: 'number',
  },
)
