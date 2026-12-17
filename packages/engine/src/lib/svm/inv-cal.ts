/**
 * Inverse calibration (Rüping 2010): learning a binary classifier from the class proportions of bags. Each bag becomes
 * one super-instance, the mean of its rows in the kernel's feature space, whose target is the log odds of its
 * proportion; an epsilon-insensitive support vector regression is fitted to these, with a tube that is wider where the
 * proportion is near 0 or 1, so that each tube is the same width in probability. The class probability of a row is the
 * logistic function of the fitted value.
 */

import { OmaiError } from '../base/index.ts'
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
import {
  type BagData,
  type Chain,
  type ClassifierAnswers,
  type LearnData,
  matrixView,
  observable,
  type PredictChain,
} from '../learn/index.ts'
import { accuracyScore } from '../metrics/index.ts'
import type { Key } from '../random/index.ts'
import { dict, real } from '../space/index.ts'
import {
  asTensor,
  fromStorage,
  matmul,
  sigmoid,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  toFlat,
  transpose,
} from '../tensor/index.ts'
import { type Contract, defineContract, derived, scalar } from '../trace/index.ts'
import { type Dual, type RegressionRun, regressionAlgorithm, svrDual } from './_dual.ts'
import { INV_CAL_FIT, SVR_PREDICT, type SvmEstimator, type SvrFitChannels } from './channels.ts'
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
  readonly maxIter: number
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
  readonly sizes: Float64Array
  readonly targets: Float64Array
  readonly tubes: Float64Array
} {
  const m = matrixView(data.x, WHO)
  const { bags, proportions } = data as Partial<BagData>
  if (bags === undefined || proportions === undefined)
    throw new OmaiError('value', `${WHO}: needs bag ids and the proportions of each bag (use bagData)`)
  if (bags.length !== m.n) throw new OmaiError('shape', `${WHO}: ${m.n} rows but ${bags.length} bag ids`)
  if (proportions.some((p) => p.length !== 2))
    throw new OmaiError('value', `${WHO}: is binary, each bag needs two proportions`)
  if (!(h.clip > 0 && h.clip < 0.5)) throw new OmaiError('value', `${WHO}: clip must lie in (0, 0.5)`)
  const sizes = new Float64Array(proportions.length)
  for (const b of bags) {
    if (!(b >= 0 && b < sizes.length)) throw new OmaiError('value', `${WHO}: bag ${b} has no proportions`)
    sizes[b] = (sizes[b] as number) + 1
  }
  if (sizes.some((s) => s === 0)) throw new OmaiError('value', `${WHO}: every bag needs at least one row`)
  const share = Float64Array.from(proportions, (p) => Math.min(Math.max(p[1] as number, h.clip), 1 - h.clip))
  return {
    n: m.n,
    d: m.d,
    bags,
    sizes,
    targets: share.map((p) => Math.log(p / (1 - p))),
    tubes: share.map((p) => h.epsilon / (p * (1 - p))),
  }
}

/** The mean kernel between bags `[bags, bags]`, row-major. */
function bagGram(K: Float64Array, bags: readonly number[], sizes: Float64Array): Float64Array {
  const n = bags.length
  const B = sizes.length
  const member = new Float64Array(B * n)
  for (const [i, b] of bags.entries()) member[b * n + i] = 1 / (sizes[b] as number)
  const M = fromStorage(member, [B, n], 'float64')
  return Float64Array.from(toFlat(matmul(matmul(M, fromStorage(K, [n, n], 'float64')), transpose(M))))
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
        predicted: step('predicted', () =>
          fromStorage(
            Float64Array.from(toFlat(score()), (f) => (f > 0 ? 1 : 0)),
            [e.rows().n],
            'float64',
          ),
        ),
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
 * const fitted = invCal.with({ kernel: 'linear', epsilon: 0 }).fit(data)
 * toFlat(fitted.predict([[-3], [3]])) // => [0, 1]
 * ```
 */
export const invCal: SvmEstimator<
  InvCalHyper,
  RegressionRun,
  InvCalParams,
  InvCalVerbs,
  SvrFitChannels,
  ExpansionPredictChannels,
  ClassifierAnswers,
  SvmPath | 'solver/pair'
> = observable<
  InvCalHyper,
  RegressionRun,
  InvCalParams,
  InvCalVerbs,
  SvmPath | 'solver/pair',
  ClassifierAnswers,
  SvrFitChannels,
  ExpansionPredictChannels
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
    maxIter: 200_000,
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
      dual ??= svrDual(
        bagGram(kernelMatrix(h, kernel, data.x), bags, sizes),
        targets,
        new Float64Array(sizes.length).fill(h.C),
        tubes,
        { tol: h.tol, selection: h.selection },
      )
      return dual
    }
    const config = {
      C: h.C,
      epsilon: h.epsilon,
      clip: h.clip,
      kernel: kernel.kernel,
      gamma: kernel.gamma,
      bags: sizes.length,
    }
    return regressionAlgorithm<SvmPath | 'solver/pair'>('inv-cal', config, dualOf, false, h.tol)
  },
  maxSteps: (h) => h.maxIter,
  params: (s, data, h) => {
    const m = matrixView(data.x, WHO)
    const { bags, sizes, targets, tubes } = bagsOf(data, h)
    const rows = bags.flatMap((b, i) => (s.live.coef[b] === 0 ? [] : [i]))
    return {
      kernel: resolveKernel(h as KernelChoice, data.x),
      vectors: rows.map((i) => Array.from(m.data.subarray(i * m.d, (i + 1) * m.d))),
      coef: rows.map((i) => {
        const b = bags[i] as number
        return (s.live.coef[b] as number) / (sizes[b] as number)
      }),
      intercept: -s.live.rho,
      bagCoef: s.live.coef,
      targets: toFlat(fromStorage(targets, [targets.length], 'float64')),
      tubes: toFlat(fromStorage(tubes, [tubes.length], 'float64')),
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
  contract: () =>
    defineContract({
      'smo/alphaChanged': scalar({
        description: 'the change of the two dual variables updated in the step, |da_i| + |da_j|',
      }),
      'model/support-vectors': derived<RegressionRun>({
        description: 'the support bags of the tube so far: coefficients, intercept and the residual of every bag',
        compute: (s) => {
          const support: number[] = []
          const dualCoefficients: number[] = []
          for (const [i, c] of s.live.coef.entries())
            if (c !== 0) {
              support.push(i)
              dualCoefficients.push(c)
            }
          return marginRecord({ support, dualCoefficients, intercept: -s.live.rho, margins: s.residuals })
        },
      }),
    }) as unknown as Contract<RegressionRun, SvmPath | 'solver/pair'>,
})
