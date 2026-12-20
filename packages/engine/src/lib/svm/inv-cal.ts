/**
 * Inverse calibration (Rüping 2010): learning a binary classifier from the class proportions of bags. Each bag becomes
 * one super-instance, the mean of its rows in the kernel's feature space, whose target is the log odds of its
 * proportion; an epsilon-insensitive support vector regression is fitted to these, with a tube that is wider where the
 * proportion is near 0 or 1, so that each tube is the same width in probability. The class probability of a row is the
 * logistic function of the fitted value.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  type ClassifierAnswers,
  fromView,
  type LearnData,
  matrixView,
  type NoChannels,
  observable,
  type PredictChain,
} from '../estimator/index.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { marginRecord } from '../exposition/index.ts'
import { type ExpansionPredictChannels, expansionSteps } from '../kernel-methods/index.ts'
import {
  type Kernel,
  type KernelChoice,
  kernelMatrix,
  kernelSpace,
  type PairwiseKernelMetric,
  type ResolvedKernel,
  resolveKernel,
} from '../kernels/index.ts'
import type { BagData } from '../learn/weak-supervision.ts'
import { accuracyScore } from '../metrics/index.ts'
import type { Key } from '../random/index.ts'
import { dict, real } from '../space/index.ts'
import {
  asTensor,
  bincount,
  cast,
  clip,
  div,
  fromStorage,
  full,
  greater,
  item,
  log,
  matmul,
  min,
  mul,
  nonzero,
  notEqual,
  oneHot,
  sigmoid,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  take,
  toArray,
  toFlat,
  transpose,
  where,
} from '../tensor/index.ts'
import { type Contract, defineContract, derived, probe, scalar } from '../trace/index.ts'
import { type Dual, type RegressionRun, regressionAlgorithm, svrDual } from './_dual.ts'
import { INV_CAL_FIT, SVR_PREDICT, type SvmEstimator, type SvmProbes, type SvrFitChannels } from './channels.ts'
import type { SvmPath } from './classifier.ts'

/** The hyperparameters of {@link invCal}. */
export interface InvCalHyper {
  readonly C: number
  /** The half-width of each bag's tube in probability: in log odds it is `epsilon / (p (1 - p))`. */
  readonly epsilon: number
  /** Proportions are kept this far from 0 and 1, where the log odds are infinite. */
  readonly clip: number
  readonly kernel: PairwiseKernelMetric | Kernel
  readonly gamma: number | 'scale' | 'auto'
  readonly degree: number
  readonly coef0: number
  readonly tol: number
  readonly selection: 'second-order' | 'first-order'
  readonly maxIterations: number
}

/** The fitted parameters of {@link invCal}: plain JSON. */
export type InvCalParams = {
  readonly kernel: ResolvedKernel
  /** The rows of the support bags, over which the kernel expansion runs. */
  readonly vectors: number[][]
  /** The weight of each of those rows: its bag's coefficient divided by the size of the bag. */
  readonly coef: number[]
  readonly intercept: number
  /** alpha - alpha* of every bag. */
  readonly bagCoef: number[]
  /** The log odds of each bag's (clipped) proportion, the regression targets. */
  readonly targets: number[]
  /** The half-width of each bag's tube, in log odds. */
  readonly tubes: number[]
}

/** What a fitted inverse calibration offers. */
export interface InvCalVerbs {
  readonly predict: (x: TensorLike) => Tensor
  /** The probability of the two classes `[queries, 2]`. */
  readonly predictProba: (x: TensorLike) => Tensor
  /** The fitted log odds of each query. */
  readonly decisionFunction: (x: TensorLike) => Tensor
  /** The accuracy on rows with their labels. */
  readonly score: (data: LearnData) => number
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
}

const WHO = 'invCal'

/** The bags of a dataset: the membership `[bags, n]` (each row of a bag 1 over its size), targets and tubes. */
function bagsOf(
  data: LearnData,
  h: InvCalHyper,
): {
  readonly n: number
  readonly d: number
  readonly bags: readonly number[]
  readonly sizes: Tensor
  readonly targets: Tensor
  readonly tubes: Tensor
} {
  const m = matrixView(data.x, WHO)
  const { bags, proportions } = data as Partial<BagData>
  if (bags === undefined || proportions === undefined)
    throw new OmaiError('value', `${WHO}: needs bag ids and the proportions of each bag (use bagData)`)
  if (bags.length !== m.n) throw new OmaiError('shape', `${WHO}: ${m.n} rows but ${bags.length} bag ids`)
  if (proportions.some((p) => p.length !== 2))
    throw new OmaiError('value', `${WHO}: is binary, each bag needs two proportions`)
  if (!(h.clip > 0 && h.clip < 0.5)) throw new OmaiError('value', `${WHO}: clip must lie in (0, 0.5)`)
  const B = proportions.length
  if (!bags.every((b) => Number.isInteger(b) && b >= 0 && b < B))
    throw new OmaiError('value', `${WHO}: every bag id needs proportions`)
  const sizes = bincount(asTensor(bags, 'int32'), B) as Tensor
  if ((item(min(sizes)) as number) === 0) throw new OmaiError('value', `${WHO}: every bag needs at least one row`)
  const share = clip(take(asTensor(proportions), 1, 1), h.clip, 1 - h.clip) as Tensor
  return {
    n: m.n,
    d: m.d,
    bags,
    sizes,
    targets: log(div(share, sub(1, share))) as Tensor,
    tubes: div(h.epsilon, mul(share, sub(1, share))) as Tensor,
  }
}

/** The mean kernel between bags `[bags, bags]`: the membership, each row of a bag one over its size, on both sides. */
function bagGram(K: Tensor, bags: readonly number[], sizes: Tensor): Tensor {
  const member = div(oneHot(asTensor(bags, 'int32'), sizes.shape[0] as number), sizes) as Tensor
  return matmul(matmul(transpose(member), K), member) as Tensor
}

function invCalChain(p: InvCalParams, h: InvCalHyper): Chain<ClassifierAnswers, ExpansionPredictChannels> {
  const expansion = {
    who: WHO,
    options: h,
    kernel: p.kernel,
    d: p.vectors[0]?.length,
    centres: p.vectors,
    coef: p.coef,
    intercept: [p.intercept],
  }
  return (x, step) => {
    const e = expansionSteps(x, step, expansion, false)
    const score = step('query/score', () => fromStorage(e.values(), [e.rows().n], 'float64') as Tensor<'float64'>)
    return {
      answers: {
        predicted: step('predicted', () => cast(where(greater(score(), 0), 1, 0), 'float64') as Tensor),
        proba: step('proba', () => {
          const one = asTensor(sigmoid(score())) as Tensor
          return stack([asTensor(sub(1, one)) as Tensor, one], 1) as Tensor
        }),
      },
      channels: { 'query/kernel': e.kernel, 'query/support': e.support, 'query/score': score },
    }
  }
}

/**
 * Learning from label proportions by inverse calibration: support vector regression from the mean of each bag to the log
 * odds of its proportion of class 1, the tube of a bag `epsilon / (p (1 - p))` wide. Data is {@link bagData} with two
 * proportions per bag. One SMO working pair per step over twice as many variables as there are bags, so the same
 * channels as `svr` can be watched: the dual, the gap, the violation, the support bags and the dual variables; a query
 * reports its kernel values with the rows of the support bags, what each adds and the log odds.
 *
 * @reference S. Rüping, SVM classifier estimation from group probabilities, ICML 2010.
 * @index estimator Learning from label proportions by inverse calibration.
 * @example
 * ```ts
 * import { bagData } from 'omai-engine/learn'
 * import { invCal } from 'omai-engine/svm'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[-2], [-1.8], [-2.1], [2], [-1.9], [1.9], [2.2], [2.1]]
 * const data = bagData(x, [0, 0, 0, 0, 1, 1, 1, 1], { proportions: [[0.75, 0.25], [0.25, 0.75]] })
 * const fitted = invCal({ kernel: 'linear', epsilon: 0 }).fit(data)
 * toFlat(fitted.predict([[-3], [3]])) // => [0, 1]
 * ```
 */
export const invCal: EstimatorFactory<
  SvmEstimator<
    InvCalHyper,
    RegressionRun,
    InvCalParams,
    InvCalVerbs,
    SvrFitChannels,
    ExpansionPredictChannels,
    ClassifierAnswers,
    SvmPath | 'solver/pair',
    SvmProbes<RegressionRun, InvCalHyper>
  >
> = estimatorFactory(
  observable<
    InvCalHyper,
    RegressionRun,
    InvCalParams,
    InvCalVerbs,
    SvmPath | 'solver/pair',
    ClassifierAnswers,
    SvrFitChannels,
    ExpansionPredictChannels,
    NoChannels,
    NoChannels,
    never,
    SvmProbes<RegressionRun, InvCalHyper>
  >({
    name: 'svm/invCal',
    kind: 'classifier',
    defaults: {
      C: 1,
      epsilon: 0.05,
      clip: 0.01,
      kernel: 'rbf',
      gamma: 'scale',
      degree: 3,
      coef0: 0,
      tol: 1e-3,
      selection: 'second-order',
      maxIterations: 200_000,
    },
    hyperSpace: (h) =>
      dict({
        C: real(1e-2, 1e3, { log: true, default: Math.min(Math.max(h.C, 1e-2), 1e3), label: 'C' }),
        epsilon: real(0, 0.3, { default: Math.min(Math.max(h.epsilon, 0), 0.3), label: 'tube in probability' }),
        ...kernelSpace(h),
      }),
    algorithm: (data, h) => {
      const { bags, sizes, targets, tubes } = bagsOf(data, h)
      const kernel = resolveKernel(h as KernelChoice, data.x)
      let dual: Dual | undefined
      const dualOf = (_key?: Key): Dual => {
        const n = bags.length
        const gram = bagGram(fromStorage(kernelMatrix(h, kernel, data.x), [n, n], 'float64'), bags, sizes)
        dual ??= svrDual(gram, targets, full([sizes.shape[0] as number], h.C), tubes, {
          tol: h.tol,
          selection: h.selection,
        })
        return dual
      }
      const config = {
        C: h.C,
        epsilon: h.epsilon,
        clip: h.clip,
        kernel: kernel.kernel,
        gamma: kernel.gamma,
        bags: sizes.shape[0] as number,
      }
      return regressionAlgorithm<SvmPath | 'solver/pair'>('inv-cal', config, dualOf, false, h.tol)
    },
    maxSteps: (h) => h.maxIterations,
    params: (s, data, h) => {
      const m = matrixView(data.x, WHO)
      const { bags, sizes, targets, tubes } = bagsOf(data, h)
      const bagOf = asTensor(bags, 'int32')
      // Each row carries its bag's coefficient, shared among the rows of the bag.
      const perRow = take(asTensor(s.live.coef), bagOf, 0)
      const rows = nonzero(notEqual(perRow, 0))[0] as Tensor
      return {
        kernel: resolveKernel(h as KernelChoice, data.x),
        vectors: toArray(take(fromView(m), rows, 0)) as number[][],
        coef: toFlat(take(div(perRow, take(sizes, bagOf, 0)), rows, 0)),
        intercept: -s.live.rho,
        bagCoef: s.live.coef,
        targets: toArray(targets) as number[],
        tubes: toArray(tubes) as number[],
      }
    },
    channels: { fit: INV_CAL_FIT, predict: SVR_PREDICT },
    chain: invCalChain,
    verbs: (p, _h, chain: (x: TensorLike) => PredictChain<ClassifierAnswers, ExpansionPredictChannels>) => {
      const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
      return {
        predict,
        predictProba: (x) => chain(x).answers.proba(),
        decisionFunction: (x) => chain(x).channels['query/score'](),
        score: (data) => accuracyScore(toFlat(asTensor(data.y ?? [])), toFlat(predict(data.x))).estimate.value,
        classes: [0, 1],
        nFeaturesIn: p.vectors[0]?.length ?? 0,
      }
    },
    contract: (): Partial<Contract<RegressionRun, SvmPath | 'solver/pair'>> =>
      defineContract({
        'smo/alphaChanged': scalar({
          description: 'the change of the two dual variables updated in the step, |da_i| + |da_j|',
        }),
        'solver/rho': derived<RegressionRun>({
          description: "libsvm's rho",
          compute: (s) => s.live.rho,
        }),
      }),
    probes: {
      'model/support-vectors': probe({
        description: 'the support bags of the tube so far: coefficients, intercept and the residual of every bag',
        compute: (s: RegressionRun) => {
          const coef = asTensor(s.live.coef)
          const support = nonzero(notEqual(coef, 0))[0] as Tensor
          return marginRecord({
            support: toFlat(support),
            dualCoefficients: toFlat(take(coef, support, 0)),
            intercept: -s.live.rho,
            margins: s.residuals,
          })
        },
      }),
    },
  }),
  {
    C: 'number',
    epsilon: 'number',
    clip: 'number',
    kernel: 'any',
    gamma: 'any',
    degree: 'number',
    coef0: 'number',
    tol: 'number',
    selection: ['second-order', 'first-order'],
    maxIterations: 'number',
  },
)
