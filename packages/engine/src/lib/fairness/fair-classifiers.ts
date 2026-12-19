/**
 * Fair classifiers trained with fairness in the objective or the constraints, on numeric features: the prejudice
 * remover (Kamishima et al., 2012), adversarial debiasing (Zhang, Lemoine and Mitchell, 2018), fairness-constrained
 * logistic regression (Zafar et al., 2017), the meta fair classifier for the statistical rate (Celis et al., 2019) and
 * GerryFair's fictitious play against rich subgroups (Kearns et al., 2018), each as AIF360 offers them.
 *
 * @index function Classifiers trained with a fairness term or constraint.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, maxOf, minOf, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { lstsq } from '../numerics/linalg/index.ts'
import { lbfgs, slsqp } from '../optim/index.ts'
import { foldIn, type Key, normal } from '../random/index.ts'
import {
  abs,
  add,
  fromStorage,
  log,
  matmul,
  mean,
  mul,
  reshape,
  sigmoid,
  sliceAxis,
  softplus,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  toMatrix,
  toVector,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  traceGrid,
  traceTarget,
} from '../trace/index.ts'
import { richSubgroupAudit } from './intersectional.ts'

/** Rows as a matrix tensor with a leading column of ones (the intercept). */
function design(
  name: string,
  x: readonly (readonly number[])[],
): { readonly t: Tensor; readonly n: number; readonly d: number } {
  const n = x.length
  const d = (x[0]?.length ?? 0) + 1
  if (n === 0) throw new OmaiError('value', `${name}: needs at least one row`)
  const data = new Float64Array(n * d)
  for (let i = 0; i < n; i++) {
    data[i * d] = 1
    const row = x[i] ?? []
    if (row.length !== d - 1) throw new OmaiError('shape', `${name}: rows differ in length`)
    for (let j = 1; j < d; j++) data[i * d + j] = row[j - 1] ?? 0
  }
  return { t: fromStorage(data, [n, d], 'float64'), n, d }
}

const column = (v: readonly number[]): Tensor => fromStorage(Float64Array.from(v), [v.length, 1], 'float64')

/** Mean binary cross-entropy of logits, by softplus: log(1 + e^z) - y z. */
function logisticLoss(logits: Value, y: Tensor): Value {
  return mean(sub(softplus(logits), mul(y, logits)))
}

/** A linear model's decision: P(positive) = sigmoid(intercept + w.x). */
export interface LinearClassifier {
  readonly intercept: number
  readonly weights: readonly number[]
}

/**
 * The positive-class probabilities of a linear classifier.
 *
 * @param model - Its intercept and weights.
 * @param x - Rows `[n, d]`.
 * @returns P(positive) for each row.
 * @example
 * ```ts
 * import { linearProbabilities } from 'omai-engine/fairness'
 * linearProbabilities({ intercept: 0, weights: [1] }, [[0]]) // => [0.5]
 * ```
 */
export function linearProbabilities(model: LinearClassifier, x: TensorLike): number[] {
  const xRows = toMatrix(x, 'linearProbabilities')
  return xRows.map(
    (row) => 1 / (1 + Math.exp(-(model.intercept + row.reduce((s, v, j) => s + v * (model.weights[j] ?? 0), 0)))),
  )
}

/** Options of {@link prejudiceRemover}. */
export interface PrejudiceRemoverOptions {
  /** The weight of the prejudice index (default 1, AIF360's eta). */
  readonly eta?: number
  /** The L2 penalty on the weights (default 1e-2). */
  readonly l2?: number
  readonly maxIterations?: number
}

/** A fitted prejudice remover: one linear classifier per group, and the prejudice index it reached. */
export interface PrejudiceRemover {
  readonly models: readonly LinearClassifier[]
  /** The prejudice index (mutual information between decision and group, as estimated from the probabilities). */
  readonly prejudiceIndex: number
  readonly loss: number
}

/**
 * The prejudice remover (Kamishima, Akaho, Asoh and Sakuma, 2012; AIF360's `PrejudiceRemover`): logistic regression,
 * one per group, fitted by L-BFGS to the log loss plus `eta` times the prejudice index, the mutual information between
 * the predicted label and the group estimated from the predicted probabilities, `sum_i sum_y P(y | x_i) log(P(y | s_i) /
 * P(y))`. Larger `eta` trades accuracy for independence of the decision from the group.
 *
 * @param x - Features `[n, d]` (without the protected attribute; the group picks the model).
 * @param labels - Binary labels `[n]`.
 * @param groups - Group indices `[n]`.
 * @param options - eta, the L2 penalty and the iteration cap.
 * @returns The per-group models, the prejudice index and the loss.
 * @concept algorithmic-fairness
 * @index function The prejudice remover.
 * @example
 * ```ts
 * import { prejudiceRemover } from 'omai-engine/fairness'
 * const x = [[0], [1], [2], [3], [1], [2], [3], [4]]
 * const loose = prejudiceRemover(x, [0, 0, 1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1], { eta: 0 })
 * const tight = prejudiceRemover(x, [0, 0, 1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1], { eta: 25 })
 * tight.prejudiceIndex < loose.prejudiceIndex // => true
 * ```
 */
export function prejudiceRemover(
  x: TensorLike,
  labels: readonly number[],
  groups: TensorLike,
  options: PrejudiceRemoverOptions & TraceTarget = {},
): PrejudiceRemover {
  const groupsFlat = toVector(groups, 'prejudiceRemover')
  const xRows = toMatrix(x, 'prejudiceRemover')
  const { t: X, n, d } = design('prejudiceRemover', xRows)
  if (labels.length !== n || groupsFlat.length !== n)
    throw new OmaiError('shape', 'prejudiceRemover: one label and group per row')
  const k = maxOf(groupsFlat) + 1
  const eta = options.eta ?? 1
  const l2 = options.l2 ?? 1e-2
  const onehot = new Float64Array(n * k)
  const counts = new Array<number>(k).fill(0)
  for (const [i, g] of groupsFlat.entries()) {
    onehot[i * k + g] = 1
    counts[g] = (counts[g] ?? 0) + 1
  }
  const G = fromStorage(onehot, [n, k], 'float64')
  const Gt = fromStorage(
    Float64Array.from(
      { length: k * n },
      (_, j) => (onehot[(j % n) * k + Math.floor(j / n)] ?? 0) / Math.max(1, counts[Math.floor(j / n)] ?? 0),
    ),
    [k, n],
    'float64',
  )
  const y = column(labels.map((v) => (v === 1 ? 1 : 0)))
  const parts = (p: Value): { logits: Value; pi: Value } => {
    const W = reshape(p, [k, d])
    // Each row's logit under its own group's model: sum_j X[i, j] W[g_i, j].
    const logits = reshape(sum(mul(X, matmul(G, W)), 1), [n, 1])
    const prob = sigmoid(logits)
    const byGroup = matmul(Gt, prob) // [k, 1]: each group's mean probability
    const own = matmul(G, byGroup) // [n, 1]
    const all = mean(prob)
    const eps = 1e-12
    const pi = mean(
      add(
        mul(prob, sub(log(add(own, eps)), log(add(all, eps)))),
        mul(sub(1, prob), sub(log(add(sub(1, own), eps)), log(add(sub(1, all), eps)))),
      ),
    )
    return { logits, pi }
  }
  const objective = (p: Value): Value => {
    const { logits, pi } = parts(p)
    return add(add(logisticLoss(logits, y), mul(pi, eta)), mul(sum(square(p)), l2 / 2))
  }
  const r = lbfgs(objective, fromStorage(new Float64Array(k * d), [k * d], 'float64'), {
    gradTol: 1e-8,
    maxIterations: options.maxIterations ?? 500,
    ...traceTarget(options),
  })
  const w = toFlat(r.x as Tensor)
  const { pi } = parts(r.x as Tensor)
  return {
    models: Array.from({ length: k }, (_, g) => ({
      intercept: w[g * d] ?? 0,
      weights: Array.from({ length: d - 1 }, (_, j) => w[g * d + j + 1] ?? 0),
    })),
    prejudiceIndex: toFlat(pi as Tensor)[0] ?? Number.NaN,
    loss: r.fun,
  }
}

/** Options of {@link adversarialDebiasing}. */
export interface AdversarialDebiasingOptions {
  /** The adversary's weight in the predictor's update (default 1, AIF360's adversary_loss_weight is 0.1). */
  readonly adversaryWeight?: number
  /** `demographicParity` (the adversary sees the logit) or `equalisedOdds` (it also sees the label). Default the first. */
  readonly constraint?: 'demographicParity' | 'equalisedOdds'
  /** Full-batch gradient steps (default 500). */
  readonly steps?: number
  /** The predictor's step size (default 0.05). */
  readonly learningRate?: number
  /** The adversary's step size (default 1) and its steps per predictor step (default 5), so it keeps up. */
  readonly adversaryLearningRate?: number
  readonly adversarySteps?: number
  readonly key?: Key
}

/** One recorded step of {@link adversarialDebiasing}. */
export interface AdversarialStep {
  readonly step: number
  readonly predictorLoss: number
  readonly adversaryLoss: number
}

/** A classifier trained against an adversary, and the training's history. */
export interface AdversarialDebiasing {
  readonly model: LinearClassifier
  /** The adversary's final weights (on its inputs, then its intercept). */
  readonly adversary: readonly number[]
  readonly steps: readonly AdversarialStep[]
}

/**
 * The state of {@link adversarialDebiasingAlgorithm}: both players' weights, the largest change of a predictor weight in
 * the last step and the losses of the steps so far.
 */
export interface AdversarialDebiasingState {
  /** The predictor's weights `[d, 1]`, the intercept first. */
  readonly weights: Tensor
  /** The adversary's weights: on its inputs, then its intercept and the scale of the logit it sees. */
  readonly adversary: Tensor
  readonly change: number
  readonly steps: readonly AdversarialStep[]
}

/** What {@link adversarialDebiasingAlgorithm} writes. */
export interface AdversarialDebiasingChannels {
  readonly predictorLoss: RealSteps
  readonly adversaryLoss: RealSteps
  readonly change: RealSteps
  readonly weights: TensorSteps<'float64'>
  readonly adversary: TensorSteps<'float64'>
}

/**
 * The channels of {@link adversarialDebiasingAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { adversarialDebiasingChannels } from 'omai-engine/fairness'
 * Object.keys(adversarialDebiasingChannels).length // => 5
 * ```
 */
export const adversarialDebiasingChannels: ChannelTable<AdversarialDebiasingChannels> = {
  predictorLoss: stepChannels.real('the logistic loss of the predictor before its step', 'lower'),
  adversaryLoss: stepChannels.real('the logistic loss of the adversary after its steps', 'lower'),
  change: stepChannels.real('the largest change of a predictor weight in the step'),
  weights: stepChannels.float64('the predictor: its intercept, then its weights', 'weights'),
  adversary: stepChannels.float64(
    'the adversary: its input weights, its intercept and the scale of the logit',
    'weights',
  ),
}

/**
 * {@link adversarialDebiasing} as a stepped algorithm: each step gives the adversary its descent steps and then moves the
 * predictor once. It records the two losses, the largest change of a predictor weight and both players' weights, and ends
 * `diverged` when a loss or a weight leaves the finite numbers.
 *
 * @param x - Features `[n, d]`.
 * @param labels - Binary labels `[n]`.
 * @param groups - Group indices `[n]` (0 the privileged group).
 * @param options - The adversary's weight, constraint, steps, step size and key.
 * @returns The algorithm, `steps` steps (default 500).
 * @throws OmaiError `shape` when labels or groups differ in length from the rows.
 * @concept algorithmic-fairness
 * @index algorithm Debias a classifier against an adversary.
 * @example
 * ```ts
 * import { adversarialDebiasingAlgorithm } from 'omai-engine/fairness'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0, 0], [1, 0], [2, 0], [3, 0], [1, 1], [2, 1], [3, 1], [4, 1]]
 * const a = adversarialDebiasingAlgorithm(x, [0, 0, 1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1])
 * runAlgorithm(a, { maxSteps: 3 }).state.steps.length // => 3
 * ```
 */
export function adversarialDebiasingAlgorithm(
  x: TensorLike,
  labels: readonly number[],
  groups: TensorLike,
  options: AdversarialDebiasingOptions = {},
): Algorithm<AdversarialDebiasingState, keyof AdversarialDebiasingChannels> {
  const groupsFlat = toVector(groups, 'adversarialDebiasingAlgorithm')
  const xRows = toMatrix(x, 'adversarialDebiasingAlgorithm')
  const { t: X, n, d } = design('adversarialDebiasing', xRows)
  if (labels.length !== n || groupsFlat.length !== n)
    throw new OmaiError('shape', 'adversarialDebiasing: one label and group per row')
  const eo = options.constraint === 'equalisedOdds'
  const alpha = options.adversaryWeight ?? 1
  const lr = options.learningRate ?? 0.05
  const lrA = options.adversaryLearningRate ?? 1
  const inner = options.adversarySteps ?? 5
  const total = options.steps ?? 500
  const y = column(labels.map((v) => (v === 1 ? 1 : 0)))
  const z = column(groupsFlat.map((g) => (g === 0 ? 0 : 1)))
  const yv = labels.map((v) => (v === 1 ? 1 : 0))
  const k = resolveKey(options, 'adversarialDebiasingAlgorithm')
  // The adversary's inputs: s = sigmoid((1 + |c|) logit), and for equalised odds s y and s (1 - y); then an intercept.
  const m = eo ? 3 : 1
  const Y = fromStorage(Float64Array.from(yv), [n, 1], 'float64')
  const adversaryLogits = (weights: Value, adv: Value): Value => {
    const logits = matmul(X, weights)
    const c = sliceAxis(adv, 0, m + 1, m + 2)
    const s = sigmoid(mul(add(1, abs(c)), logits))
    const inputs = eo ? [s, mul(s, Y), mul(s, sub(1, Y))] : [s]
    const ws = sliceAxis(adv, 0, 0, m)
    let out: Value = mul(sliceAxis(adv, 0, m, m + 1), 1)
    for (const [j, inp] of inputs.entries()) out = add(out, mul(inp, sliceAxis(ws, 0, j, j + 1)))
    return out
  }
  const predictorLoss = valueAndGrad((weights: Value) => logisticLoss(matmul(X, weights), y))
  return {
    name: 'adversarial-debiasing',
    config: {
      constraint: options.constraint ?? 'demographicParity',
      adversaryWeight: alpha,
      learningRate: lr,
      adversaryLearningRate: lrA,
      adversarySteps: inner,
      steps: total,
    } as Json,
    schema: channels({
      metrics: {
        predictorLoss: { description: adversarialDebiasingChannels.predictorLoss.description, direction: 'lower' },
        adversaryLoss: { description: adversarialDebiasingChannels.adversaryLoss.description, direction: 'lower' },
        change: { description: adversarialDebiasingChannels.change.description, quantity: 'change' },
      },
      tensors: {
        weights: { role: 'param', description: adversarialDebiasingChannels.weights.description, shape: [d] },
        adversary: {
          role: 'param',
          description: adversarialDebiasingChannels.adversary.description,
          shape: [m + 2],
        },
      },
    }),
    init: () => ({
      weights: fromStorage(
        Float64Array.from(toFlat(normal(foldIn(k, 0), [d])), (v) => 0.01 * v),
        [d, 1],
        'float64',
      ),
      adversary: fromStorage(new Float64Array(m + 2), [m + 2, 1], 'float64'),
      change: 0,
      steps: [],
    }),
    step: (state) => {
      const w = state.weights
      const adversaryOnU = valueAndGrad((adv: Value) => logisticLoss(adversaryLogits(w, adv), z))
      let u = state.adversary
      let a = adversaryOnU(u)
      for (let s = 0; s < inner; s++) {
        u = sub(u, mul(a.grad as Value, lrA)) as Tensor
        a = adversaryOnU(u)
      }
      const p = predictorLoss(w)
      const q = valueAndGrad((weights: Value) => logisticLoss(adversaryLogits(weights, u), z))(w)
      const gp = toFlat(p.grad as Tensor)
      const ga = toFlat(q.grad as Tensor)
      const na = ga.reduce((s, v) => s + v * v, 0)
      const dot = gp.reduce((s, v, j) => s + v * (ga[j] ?? 0), 0)
      // Zhang et al.: remove the predictor gradient's projection on the adversary's, and push against the adversary;
      // with no adversary weight, plain logistic regression.
      const project = alpha > 0 && na > 0 ? dot / na : 0
      const update = gp.map((v, j) => v - project * (ga[j] ?? 0) - alpha * (ga[j] ?? 0))
      return {
        weights: fromStorage(
          Float64Array.from(toFlat(w), (v, j) => v - lr * (update[j] ?? 0)),
          [d, 1],
          'float64',
        ),
        adversary: u,
        change: maxOf(update.map((v) => Math.abs(lr * v))),
        steps: [
          ...state.steps,
          {
            step: state.steps.length + 1,
            predictorLoss: toFlat(p.value as Tensor)[0] ?? Number.NaN,
            adversaryLoss: toFlat(a.value as Tensor)[0] ?? Number.NaN,
          },
        ],
      }
    },
    done: (s) => {
      const last = s.steps[s.steps.length - 1]
      return (
        divergedIfNotFinite(last?.predictorLoss ?? 0, last?.adversaryLoss ?? 0, s.change) ??
        (s.steps.length >= total ? 'completed' : undefined)
      )
    },
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'a loss or a weight is not finite' : `${total} gradient steps done`,
    observe: (s): ObservationOf<AdversarialDebiasingChannels> => {
      const last = s.steps[s.steps.length - 1]
      return {
        metrics:
          last === undefined
            ? {}
            : { predictorLoss: last.predictorLoss, adversaryLoss: last.adversaryLoss, change: s.change },
        tensors: {
          weights: { role: 'param', value: toFlat(s.weights), shape: [d] },
          adversary: { role: 'param', value: toFlat(s.adversary), shape: [m + 2] },
        },
      }
    },
  }
}

/**
 * Adversarial debiasing (Zhang, Lemoine and Mitchell, 2018; AIF360's `AdversarialDebiasing`): a logistic predictor
 * trained against a logistic adversary that tries to recover the group (binary: the privileged group 0 against the
 * rest) from the predictor's output (and, for equalised odds, the label). Each step the adversary descends its loss and
 * the predictor descends its own loss with its gradient's component along the adversary's removed, minus the
 * adversary's gradient times `adversaryWeight` (Zhang et al.'s projection), so the predictor learns what the adversary
 * cannot use. With `adversaryWeight` 0 the predictor trains alone (plain logistic regression), for comparison.
 *
 * @param x - Features `[n, d]`.
 * @param labels - Binary labels `[n]`.
 * @param groups - Group indices `[n]` (0 the privileged group).
 * @param options - The adversary's weight, constraint, steps, step size and key.
 * @returns The predictor, the adversary and the losses over training.
 * @concept algorithmic-fairness
 * @index function Adversarial debiasing.
 * @example
 * ```ts
 * import { adversarialDebiasing } from 'omai-engine/fairness'
 * const x = [[0, 0], [1, 0], [2, 0], [3, 0], [1, 1], [2, 1], [3, 1], [4, 1]]
 * const r = adversarialDebiasing(x, [0, 0, 1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1], { steps: 50 })
 * r.steps.length // => 50
 * ```
 */
export function adversarialDebiasing(
  x: TensorLike,
  labels: readonly number[],
  groups: TensorLike,
  options: AdversarialDebiasingOptions & TraceTarget = {},
): AdversarialDebiasing {
  const groupsFlat = toVector(groups, 'adversarialDebiasing')
  const xRows = toMatrix(x, 'adversarialDebiasing')
  const { state } = runAlgorithm(adversarialDebiasingAlgorithm(xRows, labels, groupsFlat, options), {
    maxSteps: Math.max(0, options.steps ?? 500),
    seed: 0,
    ...traceTarget(options),
  })
  const wf = toFlat(state.weights)
  return {
    model: { intercept: wf[0] ?? 0, weights: Array.from(wf.slice(1)) },
    adversary: Array.from(toFlat(state.adversary)),
    steps: state.steps,
  }
}

/** Options of {@link fairConstrainedLogistic}. */
export interface FairConstrainedOptions {
  /** The bound on the covariance between the group and the decision boundary's signed distance (default 0). */
  readonly covariance?: number
  /** The L2 penalty on the weights (default 1e-3). */
  readonly l2?: number
  readonly maxIterations?: number
}

/** A fairness-constrained logistic regression and its decision-boundary covariance with the group. */
export interface FairConstrainedLogistic {
  readonly model: LinearClassifier
  /** cov(group, intercept + w.x) at the solution. */
  readonly covariance: number
  /** The same for the unconstrained fit. */
  readonly unconstrainedCovariance: number
  readonly loss: number
}

/**
 * Fairness-constrained logistic regression (Zafar, Valera, Gomez-Rodriguez and Gummadi, 2017): minimise the log loss
 * subject to |cov(z, d(x))| <= c, where z is the (binary) group and d(x) = intercept + w.x the signed distance to the
 * decision boundary, a convex proxy for disparate impact; solved by SLSQP. c = 0 asks for a boundary uncorrelated with
 * the group.
 *
 * @param x - Features `[n, d]` (without the protected attribute).
 * @param labels - Binary labels `[n]`.
 * @param groups - Group indices `[n]` (0 the privileged group; others pooled).
 * @param options - The covariance bound, L2 penalty and iteration cap.
 * @returns The model and its covariance with the group, constrained and not.
 * @concept algorithmic-fairness
 * @example
 * ```ts
 * import { fairConstrainedLogistic } from 'omai-engine/fairness'
 * const x = [[0], [1], [2], [3], [1], [2], [3], [4]]
 * const r = fairConstrainedLogistic(x, [0, 0, 1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1])
 * Math.abs(r.covariance) < 1e-6 // => true
 * ```
 */
export function fairConstrainedLogistic(
  x: TensorLike,
  labels: readonly number[],
  groups: TensorLike,
  options: FairConstrainedOptions & TraceTarget = {},
): FairConstrainedLogistic {
  const groupsFlat = toVector(groups, 'fairConstrainedLogistic')
  const xRows = toMatrix(x, 'fairConstrainedLogistic')
  const { t: X, n, d } = design('fairConstrainedLogistic', xRows)
  if (labels.length !== n || groupsFlat.length !== n)
    throw new OmaiError('shape', 'fairConstrainedLogistic: one label and group per row')
  const y = column(labels.map((v) => (v === 1 ? 1 : 0)))
  const zs = groupsFlat.map((g) => (g === 0 ? 0 : 1))
  const zbar = zs.reduce((s: number, v) => s + v, 0) / n
  const zc = fromStorage(
    Float64Array.from(zs, (v) => (v - zbar) / n),
    [1, n],
    'float64',
  )
  const l2 = options.l2 ?? 1e-3
  const c = options.covariance ?? 0
  const loss = (p: Value): Value => add(logisticLoss(matmul(X, reshape(p, [d, 1])), y), mul(sum(square(p)), l2 / 2))
  const cov = (p: Value): Value => reshape(matmul(zc, matmul(X, reshape(p, [d, 1]))), [1])
  const x0 = fromStorage(new Float64Array(d), [d], 'float64')
  // Both solvers write to the caller's tape, the unconstrained fit first and then the constrained one.
  const trace = traceTarget(options)
  const free = lbfgs(loss, x0, { gradTol: 1e-9, maxIterations: options.maxIterations ?? 500, ...trace })
  const r = slsqp(loss, free.x as Tensor, {
    constraints: [
      { type: 'ineq', fun: (p: Value) => sub(c, cov(p)) },
      { type: 'ineq', fun: (p: Value) => add(c, cov(p)) },
    ],
    maxIterations: options.maxIterations ?? 500,
    ...trace,
  })
  const w = toFlat(r.x as Tensor)
  return {
    model: { intercept: w[0] ?? 0, weights: Array.from({ length: d - 1 }, (_, j) => w[j + 1] ?? 0) },
    covariance: toFlat(cov(r.x as Tensor) as Tensor)[0] ?? Number.NaN,
    unconstrainedCovariance: toFlat(cov(free.x as Tensor) as Tensor)[0] ?? Number.NaN,
    loss: r.fun,
  }
}

/** Options of {@link metaFairClassifier}. */
export interface MetaFairOptions {
  /** The smallest allowed ratio of the lowest to the highest group selection rate (default 0.8, AIF360's tau). */
  readonly tau?: number
  /** Candidate lowest selection rates searched (default 201). */
  readonly grid?: number
}

/** The meta fair classifier's per-group thresholds on the posterior. */
export interface MetaFair {
  /** Each group's threshold: a row is selected when its posterior is at least it. */
  readonly thresholds: readonly number[]
  readonly selectionRates: readonly number[]
  /** The selection-rate ratio reached (min over max). */
  readonly ratio: number
  /** The expected accuracy under the posteriors. */
  readonly expectedAccuracy: number
}

/**
 * The meta fair classifier for the statistical rate (Celis, Huang, Keswani and Vishnoi, 2019; AIF360's
 * `MetaFairClassifier` with the statistical-rate metric): from estimated posteriors P(y = 1 | x, group), the classifier
 * maximising expected accuracy subject to the smallest group selection rate being at least `tau` times the largest.
 * Celis et al. show the optimum thresholds the posterior per group; this searches the band of selection rates
 * [r, r / tau] on a grid of r, giving each group the selection nearest its own optimum within the band (each group's
 * expected accuracy is unimodal in how many of its highest posteriors it selects).
 *
 * @param posteriors - P(y = 1 | x) for each row `[n]` (from any calibrated classifier).
 * @param groups - Group indices `[n]`.
 * @param options - tau and the grid size.
 * @returns Each group's threshold and selection rate, the ratio and the expected accuracy.
 * @concept algorithmic-fairness
 * @example
 * ```ts
 * import { metaFairClassifier } from 'omai-engine/fairness'
 * const r = metaFairClassifier([0.9, 0.8, 0.7, 0.3, 0.6, 0.4, 0.2, 0.1], [0, 0, 0, 0, 1, 1, 1, 1], { tau: 1 })
 * r.selectionRates // => [0.5, 0.5]
 * ```
 */
export function metaFairClassifier(
  posteriors: TensorLike,
  groups: TensorLike,
  options: MetaFairOptions & TraceTarget = {},
): MetaFair {
  const groupsFlat = toVector(groups, 'metaFairClassifier')
  const posteriorsFlat = toVector(posteriors, 'metaFairClassifier')
  if (posteriorsFlat.length !== groupsFlat.length) throw new OmaiError('shape', 'metaFairClassifier: one group per row')
  const tau = options.tau ?? 0.8
  if (!(tau > 0 && tau <= 1)) throw new OmaiError('value', 'metaFairClassifier: tau is in (0, 1]')
  const k = maxOf(groupsFlat) + 1
  const n = posteriorsFlat.length
  // Each group's posteriors, highest first, and the expected accuracy gain of selecting its top j: sum of (2 eta - 1).
  const sorted = Array.from({ length: k }, (_, g) =>
    posteriorsFlat.filter((_, i) => groupsFlat[i] === g).sort((a, b) => b - a),
  )
  const gains = sorted.map((s) => {
    const out = [0]
    for (const p of s) out.push((out[out.length - 1] ?? 0) + 2 * p - 1)
    return out
  })
  const best = gains.map((gain) => gain.indexOf(maxOf(gain)))
  const baseline = posteriorsFlat.reduce((s, p) => s + (1 - p), 0)
  const steps = options.grid ?? 201
  const search = (): { choice: number[]; rate: number[]; accuracy: number[] } => {
    let choice: number[] = best
    let value = Number.NEGATIVE_INFINITY
    const rate: number[] = []
    const accuracy: number[] = []
    for (let a = 0; a < steps; a++) {
      const r = a / (steps - 1)
      const hi = Math.min(1, r / tau)
      const counts = sorted.map((s, g) => {
        const size = s.length
        if (size === 0) return 0
        const lo = Math.ceil(r * size - 1e-9)
        const top = Math.floor(hi * size + 1e-9)
        if (lo > top) return -1
        return Math.min(top, Math.max(lo, best[g] ?? 0))
      })
      if (counts.some((c) => c < 0)) continue
      const v = counts.reduce((s, c, g) => s + (gains[g]?.[c] ?? 0), 0)
      rate.push(r)
      accuracy.push((baseline + v) / n)
      if (v > value + 1e-12) {
        value = v
        choice = counts
      }
    }
    return { choice, rate, accuracy }
  }
  const { choice } = traceGrid(
    'meta-fair-classifier',
    options,
    {
      lowestRate: { description: 'the lowest selection rate of the band searched' },
      expectedAccuracy: {
        description: 'the expected accuracy of the best selection within the band',
        direction: 'higher',
        quantity: 'objective',
      },
    },
    search,
    (s) => ({ lowestRate: s.rate, expectedAccuracy: s.accuracy }),
  )
  const rates = choice.map((c, g) => c / Math.max(1, sorted[g]?.length ?? 0))
  return {
    thresholds: choice.map((c, g) => (c === 0 ? Number.POSITIVE_INFINITY : (sorted[g]?.[c - 1] ?? 0))),
    selectionRates: rates,
    ratio: maxOf(rates) === 0 ? 1 : minOf(rates) / maxOf(rates),
    expectedAccuracy: (baseline + choice.reduce((s, c, g) => s + (gains[g]?.[c] ?? 0), 0)) / n,
  }
}

/** Options of {@link gerryFairClassifier}. */
export interface GerryFairOptions {
  /** The error rate kept fair over rich subgroups (default false positives). */
  readonly rate?: 'falsePositive' | 'falseNegative'
  /** The Lagrangian bound on the auditor's multipliers (default 10, AIF360's C). */
  readonly C?: number
  /** The unfairness tolerated, below which the auditor's group costs nothing (default 0.01). */
  readonly gamma?: number
  /** Rounds of fictitious play (default 10, AIF360's max_iters). */
  readonly iterations?: number
}

/** One round of {@link gerryFairClassifier}. */
export interface GerryFairStep {
  readonly iteration: number
  /** The error of the average classifier so far. */
  readonly error: number
  /** The weighted disparity of the worst rich subgroup the auditor found against it. */
  readonly violation: number
}

/** The randomised classifier of GerryFair: an average of linear cost-sensitive classifiers. */
export interface GerryFair {
  /** Each round's classifier: predict 1 where `cost1 . [1, x] < cost0 . [1, x]`. */
  readonly classifiers: readonly { readonly cost0: readonly number[]; readonly cost1: readonly number[] }[]
  /** P(positive decision) for each training row (the average of the classifiers). */
  readonly decisions: readonly number[]
  readonly steps: readonly GerryFairStep[]
}

/**
 * The state of {@link gerryFairAlgorithm}: the costs the learner answers next, the classifiers and history so far and
 * the average classifier's decisions on the training rows.
 */
export interface GerryFairState {
  readonly costs0: readonly number[]
  readonly costs1: readonly number[]
  readonly classifiers: GerryFair['classifiers']
  readonly decisions: readonly number[]
  readonly steps: readonly GerryFairStep[]
}

/** What {@link gerryFairAlgorithm} writes. */
export interface GerryFairChannels {
  readonly error: RealSteps
  readonly violation: RealSteps
  readonly decisions: TensorSteps<'float64'>
  readonly cost0: TensorSteps<'float64'>
  readonly cost1: TensorSteps<'float64'>
}

/**
 * The channels of {@link gerryFairAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { gerryFairChannels } from 'omai-engine/fairness'
 * Object.keys(gerryFairChannels) // => ['error', 'violation', 'decisions', 'cost0', 'cost1']
 * ```
 */
export const gerryFairChannels: ChannelTable<GerryFairChannels> = {
  error: stepChannels.real('the error of the average classifier', 'lower'),
  violation: stepChannels.real('the weighted disparity of the worst rich subgroup', 'lower'),
  decisions: stepChannels.float64('P(positive) of the average classifier, by row', 'rows'),
  cost0: stepChannels.float64('the regression of the cost of deciding 0', 'weights'),
  cost1: stepChannels.float64('the regression of the cost of deciding 1', 'weights'),
}

/**
 * {@link gerryFairClassifier} as a stepped algorithm: each step is one round of fictitious play, the learner's best
 * response to the costs and then the auditor's charge. It records the error of the average classifier, the weighted
 * disparity of the worst subgroup, the round's two cost regressions and the average decisions, and ends `diverged` when
 * the error or the disparity leaves the finite numbers.
 *
 * @param x - All features `[n, d]`.
 * @param protectedFeatures - The protected features `[n, p]` the subgroups are defined on.
 * @param labels - Binary labels `[n]`.
 * @param options - The rate, C, gamma and rounds.
 * @returns The algorithm, `iterations - 1` steps.
 * @throws OmaiError `shape` when the inputs differ in length.
 * @concept algorithmic-fairness
 * @index algorithm Fictitious play against rich subgroups.
 * @example
 * ```ts
 * import { gerryFairAlgorithm } from 'omai-engine/fairness'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0, 0], [1, 0], [2, 0], [3, 0], [0, 1], [1, 1], [2, 1], [3, 1]]
 * const a = gerryFairAlgorithm(x, x.map((r) => [r[1] ?? 0]), [0, 0, 1, 1, 0, 1, 1, 1], { iterations: 4 })
 * runAlgorithm(a, { maxSteps: 10 }).state.steps.length // => 3
 * ```
 */
export function gerryFairAlgorithm(
  x: TensorLike,
  protectedFeatures: TensorLike,
  labels: readonly number[],
  options: GerryFairOptions = {},
): Algorithm<GerryFairState, keyof GerryFairChannels> {
  const protectedFeaturesRows = toMatrix(protectedFeatures, 'gerryFairAlgorithm')
  const xRows = toMatrix(x, 'gerryFairAlgorithm')
  const n = xRows.length
  if (protectedFeaturesRows.length !== n || labels.length !== n)
    throw new OmaiError('shape', 'gerryFairClassifier: one protected row and label per row')
  const rate = options.rate ?? 'falsePositive'
  const C = options.C ?? 10
  const gamma = options.gamma ?? 0.01
  const iterations = options.iterations ?? 10
  const y = labels.map((v) => (v === 1 ? 1 : 0))
  const fp = rate === 'falsePositive'
  // The audited class: negatives for false positives, positives for false negatives.
  const audited = y.map((v) => (fp ? v === 0 : v === 1))
  const designRows = xRows.map((row) => [1, ...row])
  const width = designRows[0]?.length ?? 1
  const fit = (target: readonly number[]): number[] =>
    toFlat(
      lstsq(
        designRows,
        target.map((v) => [v]),
      ) as never,
    ) as number[]
  const score = (beta: readonly number[], row: readonly number[]): number =>
    row.reduce((s, v, j) => s + v * (beta[j] ?? 0), 0)
  return {
    name: 'gerry-fair',
    config: { rate, C, gamma, iterations },
    schema: channels({
      metrics: {
        error: { description: gerryFairChannels.error.description, direction: 'lower', quantity: 'objective' },
        violation: { description: gerryFairChannels.violation.description, direction: 'lower' },
      },
      tensors: {
        decisions: { role: 'output', description: gerryFairChannels.decisions.description, shape: [n] },
        cost0: { role: 'param', description: gerryFairChannels.cost0.description, shape: [width] },
        cost1: { role: 'param', description: gerryFairChannels.cost1.description, shape: [width] },
      },
    }),
    // AIF360's initial costs: predicting the wrong class costs 1/n.
    init: () => ({
      costs0: y.map((v) => (fp ? 0 : (2 * v - 1) / n)),
      costs1: y.map((v) => (fp ? -(2 * v - 1) / n : 0)),
      classifiers: [],
      decisions: y.map(() => 0),
      steps: [],
    }),
    step: (s) => {
      const t = s.steps.length + 1
      const c0 = s.costs0
      const c1 = s.costs1
      const cost0 = fit(c0)
      const cost1 = fit(c1)
      const h = designRows.map((row) => (score(cost1, row) < score(cost0, row) ? 1 : 0))
      const predictions = s.decisions.map((p, i) => ((t - 1) / t) * p + (h[i] ?? 0) / t)
      const error = predictions.reduce((acc, p, i) => acc + Math.abs(p - (y[i] ?? 0)), 0) / n
      const group = richSubgroupAudit(protectedFeaturesRows, y, predictions, { rate })
      // Charge the audited rows by their membership of the subgroup, against its weight among them.
      const m = audited.filter(Boolean).length
      const inside = protectedFeaturesRows.filter((_, i) => audited[i] === true && group.members[i] === 1).length
      const weight = m === 0 ? 0 : inside / m
      const charge = group.weightedDisparity < gamma ? 0 : 1
      const next = y.map((_, i) => {
        if (audited[i] !== true) return -1 / n
        const extra = charge * (1 / n) * group.sign * C * (1 / t) * (weight - (group.members[i] ?? 0))
        const old = (fp ? c1[i] : c0[i]) ?? 0
        return (old - 1 / n) * ((t - 1) / t) + extra + 1 / n
      })
      return {
        costs0: fp ? c0 : next,
        costs1: fp ? next : c1,
        classifiers: [...s.classifiers, { cost0, cost1 }],
        decisions: predictions,
        steps: [...s.steps, { iteration: t, error, violation: group.weightedDisparity }],
      }
    },
    done: (s) => {
      const last = s.steps[s.steps.length - 1]
      return (
        divergedIfNotFinite(last?.error ?? 0, last?.violation ?? 0) ??
        (s.steps.length >= iterations - 1 ? 'completed' : undefined)
      )
    },
    reason: (s, _t, status) =>
      status === 'diverged'
        ? 'the error or the violation is not finite'
        : `${s.steps.length} rounds of fictitious play done`,
    observe: (s): ObservationOf<GerryFairChannels> => {
      const last = s.steps[s.steps.length - 1]
      const latest = s.classifiers[s.classifiers.length - 1]
      if (last === undefined || latest === undefined) return {}
      return {
        metrics: { error: last.error, violation: last.violation },
        tensors: {
          decisions: { role: 'output', value: s.decisions, shape: [n] },
          cost0: { role: 'param', value: latest.cost0, shape: [width] },
          cost1: { role: 'param', value: latest.cost1, shape: [width] },
        },
      }
    },
  }
}

/**
 * GerryFair (Kearns, Neel, Roth and Wu, 2018; AIF360's `GerryFairClassifier`): fictitious play between a learner, who
 * best-responds to the current costs by cost-sensitive classification (two linear regressions of the costs of predicting
 * 0 and 1 on the features), and an auditor, who finds the rich subgroup (a linear threshold of the protected features)
 * with the largest weighted false-positive (or false-negative) disparity against the learner's average classifier and
 * charges its members. The result is the average of the learner's classifiers, fair to every linearly defined subgroup
 * up to `gamma`. Unlike AIF360's `update_costs`, which charges every row the first group member's indicator (its index
 * is reset inside the loop), each row is charged by its own membership, as in the paper.
 *
 * @param x - All features `[n, d]`.
 * @param protectedFeatures - The protected features `[n, p]` the subgroups are defined on.
 * @param labels - Binary labels `[n]`.
 * @param options - The rate, C, gamma and rounds.
 * @returns The classifiers, the average decisions and the history.
 * @concept algorithmic-fairness
 * @example
 * ```ts
 * import { gerryFairClassifier } from 'omai-engine/fairness'
 * const x = [[0, 0], [1, 0], [2, 0], [3, 0], [0, 1], [1, 1], [2, 1], [3, 1]]
 * const r = gerryFairClassifier(x, x.map((r) => [r[1] ?? 0]), [0, 0, 1, 1, 0, 1, 1, 1], { iterations: 4 })
 * r.steps.length // => 3
 * ```
 */
export function gerryFairClassifier(
  x: TensorLike,
  protectedFeatures: TensorLike,
  labels: readonly number[],
  options: GerryFairOptions & TraceTarget = {},
): GerryFair {
  const protectedFeaturesRows = toMatrix(protectedFeatures, 'gerryFairClassifier')
  const xRows = toMatrix(x, 'gerryFairClassifier')
  const { state } = runAlgorithm(gerryFairAlgorithm(xRows, protectedFeaturesRows, labels, options), {
    maxSteps: Math.max(0, Math.ceil((options.iterations ?? 10) - 1)),
    seed: 0,
    ...traceTarget(options),
  })
  return { classifiers: state.classifiers, decisions: state.decisions, steps: state.steps }
}
