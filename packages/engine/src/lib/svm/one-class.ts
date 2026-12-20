/**
 * Novelty detection by support vector machines as estimators on the iterative base: the one-class machine (scikit-learn's
 * `OneClassSVM`, libsvm's ONE_CLASS), which separates the data from the origin in feature space with nu bounding the
 * fraction of outliers, and the support vector data description (Tax and Duin), the smallest enclosing ball in feature
 * space with a penalty C on points outside it. Both solve their duals with the library's SMO, one working pair per step;
 * with a kernel of constant diagonal (the RBF) they are the same machine. The solver of the SVDD is a slot (`solver`,
 * see `svddSolvers`): SMO by default; with `loss: 'squaredSlack'` (the L2-SVDD of the core vector machines) the primal
 * is smooth and any solver of `smoothSolvers` minimises it. The one-class machine is SMO-only: its nu form has no
 * standard smooth variant (a squared slack would trade nu, the bound on the outlier fraction, for a penalty C, which is
 * the squared-slack SVDD).
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  type LearnData,
  matrixView,
  type NoChannels,
  observable,
  type PredictChain,
  type RegressorAnswers,
} from '../estimator/index.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { marginRecord } from '../exposition/index.ts'
import { expansionSteps } from '../kernel-methods/index.ts'
import {
  type Kernel,
  type KernelChoice,
  kernelMatrix,
  kernelSpace,
  type PairwiseKernelMetric,
  type ResolvedKernel,
  resolveKernel,
} from '../kernels/index.ts'
import { type SmoState, solverConfigOf } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import { key as makeKey } from '../random/index.ts'
import { choice, dict, real, type SpaceValue } from '../space/index.ts'
import { fromStorage, type Tensor, type TensorLike } from '../tensor/index.ts'
import { type Algorithm, type Contract, channelSchema, defineContract, derived, probe, scalar } from '../trace/index.ts'
import {
  type Dual,
  dualReason,
  dualStatus,
  type EndedState,
  oneClassDual,
  plainNumbers,
  svddDual,
  toLive,
} from './_dual.ts'
import {
  checkSmoothSolver,
  type SvddLoss,
  squaredSvddDualFor,
  squaredSvddPrimal,
  svddSolvers,
} from './_squared-slack.ts'
import {
  NOVELTY_PREDICT,
  type NoveltyPredictChannels,
  noveltySolverChannels,
  SMO_FIT,
  type SmoFitChannels,
  type SvmEstimator,
  type SvmProbes,
} from './channels.ts'
import type { SvmPath } from './classifier.ts'

export { type SvddLoss, svddSolvers } from './_squared-slack.ts'

/** The hyperparameters shared by {@link oneClassSvm} and {@link svdd}. */
export interface NoveltyHyper {
  readonly kernel: PairwiseKernelMetric | Kernel
  readonly gamma: number | 'scale' | 'auto'
  readonly degree: number
  readonly coef0: number
  readonly tol: number
  readonly selection: 'second-order' | 'first-order'
  readonly maxIterations: number
}

/** The hyperparameters of {@link oneClassSvm}. */
export interface OneClassHyper extends NoveltyHyper {
  /** An upper bound on the fraction of training points outside the region and a lower bound on the support fraction, in (0, 1]. */
  readonly nu: number
}

/** The hyperparameters of {@link svdd}. */
export interface SvddHyper extends NoveltyHyper {
  /** The penalty on points outside the ball, at least 1 / n; 1 is the hard ball (every point inside). */
  readonly C: number
  /** `slack` (Tax and Duin's linear slack) or `squaredSlack` (the L2-SVDD, whose primal is smooth; C need only be positive). */
  readonly loss: SvddLoss
  /**
   * How the ball is fitted: a value of `svddSolvers.space`. `smo` (default) solves the dual and reaches either loss;
   * with `loss: 'squaredSlack'` every solver of `smoothSolvers` minimises the primal over the centre's kernel expansion
   * and the squared radius.
   */
  readonly solver: SpaceValue
}

/** The fitted parameters of a novelty detector: plain JSON. */
export type NoveltyParams = {
  readonly kernel: ResolvedKernel
  /** The support vectors: training rows with a nonzero coefficient. */
  readonly vectors: number[][]
  readonly supportIndex: number[]
  /** The dual coefficient of each support vector. */
  readonly coef: number[]
  readonly rho: number
  /** The squared radius of the ball (SVDD only). */
  readonly radiusSquared: number | null
}

/** What a fitted novelty detector offers. */
export interface NoveltyVerbs {
  /** +1 for points inside the learnt region, -1 for outliers. */
  readonly predict: (x: TensorLike) => Tensor
  /** The signed score `[m]`, positive inside the region. */
  readonly decisionFunction: (x: TensorLike) => Tensor
  readonly nFeaturesIn: number
}

/** The state of the novelty detectors. */
export interface NoveltyState {
  readonly smo: SmoState
  readonly live: { readonly coef: number[]; readonly rho: number }
  /** The score of each training row at `smo`. */
  readonly scores: number[]
}

type Hyper = NoveltyHyper & {
  readonly nu?: number
  readonly C?: number
  readonly loss?: SvddLoss
  readonly solver?: SpaceValue
}

const WHO = 'novelty'

function prepare(
  data: LearnData,
  h: Hyper,
  svdd: boolean,
): { kernel: ResolvedKernel; dualOf: (key?: Key) => Dual; n: number } {
  const m = matrixView(data.x, WHO)
  const kernel = resolveKernel(h as KernelChoice, data.x)
  const options = { tol: h.tol, selection: h.selection }
  if (svdd) {
    const C = h.C ?? 1
    const squared = h.loss === 'squaredSlack'
    if (squared ? !(C > 0) : !(C * m.n >= 1 - 1e-12))
      throw new OmaiError('domain', `svdd: C must be at least ${squared ? '0' : `1/n = ${1 / m.n}`}, got ${C}`)
    const solver = h.solver ?? solverConfigOf(svddSolvers, { kind: 'smo' })
    checkSmoothSolver('svdd', { kind: svddSolvers.modeOf(solver).name }, squared, 'slack', 'squaredSlack')
    let dual: Dual | undefined
    const dualOf = (key: Key = makeKey(0)): Dual => {
      if (dual === undefined) {
        // The Gram matrix is made when the dual is first asked for: an algorithm built for its contract never asks.
        const K = kernelMatrix(h, kernel, data.x)
        dual = squared ? squaredSvddDualFor(squaredSvddPrimal(K, C, options), solver, key) : svddDual(K, C, options)
      }
      return dual
    }
    return { kernel, n: m.n, dualOf }
  }
  const nu = h.nu ?? 0.5
  if (!(nu > 0 && nu <= 1)) throw new OmaiError('domain', `oneClassSvm: nu must be in (0, 1], got ${nu}`)
  let dual: Dual | undefined
  return {
    kernel,
    n: m.n,
    dualOf: () => {
      dual ??= oneClassDual(kernelMatrix(h, kernel, data.x), nu, options)
      return dual
    },
  }
}

const snapshot = (dual: Dual, smo: SmoState): NoveltyState => {
  return { smo, live: toLive(dual.expansion(smo)), scores: plainNumbers(dual.margins(smo)) }
}

/**
 * The query chain of a novelty detector: the kernel values with the support vectors, what each adds and the score, the sum
 * less `rho` (one class) or twice the sum less the query's kernel with itself and `rho` (data description).
 */
function noveltyChain(p: NoveltyParams, h: Hyper, svdd: boolean): Chain<RegressorAnswers, NoveltyPredictChannels> {
  const expansion = {
    who: WHO,
    options: h,
    kernel: p.kernel,
    d: p.vectors[0]?.length,
    centres: p.vectors,
    coef: p.coef,
    intercept: [0],
  }
  return (x, step) => {
    const e = expansionSteps(x, step, expansion, false)
    const self = step('kernel/self', () => {
      const m = e.rows()
      return Float64Array.from({ length: m.n }, (_, i) => {
        const row = Array.from(m.data.subarray(i * m.d, (i + 1) * m.d))
        return kernelMatrix(h, p.kernel, [row], [row])[0] ?? 0
      })
    })
    const score = step('score', () => {
      // The SVDD score R^2 - |phi(x) - centre|^2 = 2 sum a_j K(x_j, x) - K(x, x) - rho.
      const sums = e.values()
      const of = svdd ? self() : undefined
      const out = Float64Array.from(sums, (s, i) => (of === undefined ? s - p.rho : 2 * s - (of[i] ?? 0) - p.rho))
      return fromStorage(out, [out.length], 'float64') as Tensor<'float64'>
    })
    return {
      answers: {
        predicted: step('predicted', () =>
          fromStorage(
            Float64Array.from(score().data, (v) => (v > 0 ? 1 : -1)),
            [e.rows().n],
            'float64',
          ),
        ),
      },
      channels: {
        'query/kernel': e.kernel,
        'query/support': e.support,
        'query/score': step('query/score', () => score()),
        'query/self': step('query/self', () =>
          svdd ? (fromStorage(self(), [e.rows().n], 'float64') as Tensor<'float64'>) : null,
        ),
      },
    }
  }
}

/** The estimator over one of the two duals. */
function noveltyEstimator<H extends Hyper>(
  name: string,
  svdd: boolean,
  defaults: H,
  knob: (h: H) => ReturnType<typeof dict>['spaces'],
): SvmEstimator<
  H,
  NoveltyState,
  NoveltyParams,
  NoveltyVerbs,
  SmoFitChannels,
  NoveltyPredictChannels,
  RegressorAnswers,
  SvmPath | 'solver/pair',
  SvmProbes<NoveltyState, H>
> {
  return observable<
    H,
    NoveltyState,
    NoveltyParams,
    NoveltyVerbs,
    SvmPath | 'solver/pair',
    RegressorAnswers,
    SmoFitChannels,
    NoveltyPredictChannels,
    NoChannels,
    NoChannels,
    never,
    SvmProbes<NoveltyState, H>
  >({
    name,
    kind: 'outlier',
    defaults,
    hyperSpace: (h) => dict({ ...knob(h), ...kernelSpace(h) }),
    algorithm: (data, h): Algorithm<NoveltyState, SvmPath | 'solver/pair'> => {
      const { kernel, dualOf } = prepare(data, h, svdd)
      // The one-class machine has no solver slot; the SVDD's is SMO when nothing is chosen.
      const smooth = svdd && h.solver !== undefined && svddSolvers.modeOf(h.solver).name !== 'smo'
      return {
        name: svdd ? 'svdd' : 'one-class-svm',
        config: {
          ...(svdd ? { C: h.C ?? 1, loss: h.loss ?? 'slack', solver: h.solver ?? 'smo' } : { nu: h.nu ?? 0.5 }),
          kernel: kernel.kernel,
          gamma: kernel.gamma,
          tol: h.tol,
        },
        schema: channelSchema(noveltySolverChannels(smooth), { omit: smooth ? ['pair'] : ['objective'] }),
        init: (key) => snapshot(dualOf(key), dualOf(key).algorithm.init(key)),
        step: (s, ctx) => {
          const dual = dualOf(ctx.key)
          const smo = dual.algorithm.step(s.smo, ctx)
          if (smo.pair !== undefined) {
            const [i, j] = smo.pair
            ctx.log(
              'smo/alphaChanged',
              Math.abs((smo.alpha[i] ?? 0) - (s.smo.alpha[i] ?? 0)) +
                Math.abs((smo.alpha[j] ?? 0) - (s.smo.alpha[j] ?? 0)),
            )
          }
          return snapshot(dual, smo)
        },
        done: (s) => dualStatus(s.smo),
        reason: (s, _t, status) => dualReason(s.smo, status, h.tol),
        observe: (s) => ({
          metrics: {
            ...(smooth ? { objective: (s.smo as EndedState).objective ?? 0 } : {}),
            dual: dualOf().dual(s.smo),
            gap: dualOf().gap(s.smo),
            ...(Number.isFinite(s.smo.violation) ? { violation: s.smo.violation } : {}),
            support: s.smo.alpha.reduce((c, v) => c + (v > 0 ? 1 : 0), 0),
          },
          tensors: { alphas: { role: 'param', value: s.smo.alpha } },
          ...(s.smo.pair === undefined
            ? {}
            : { messages: [{ kind: 'pair', payload: [s.smo.pair[0], s.smo.pair[1]] }] }),
        }),
      }
    },
    maxSteps: (h) => h.maxIterations,
    params: (s, data, h) => {
      const m = matrixView(data.x, WHO)
      const supportIndex = s.live.coef.flatMap((c, i) => (c > 0 ? [i] : []))
      const coef = supportIndex.map((i) => s.live.coef[i] ?? 0)
      // The squared radius is a^T K a - rho, with the quadratic form over the support vectors.
      let radiusSquared: number | null = null
      if (svdd) {
        const kernel = resolveKernel(h as KernelChoice, data.x)
        const vectors = supportIndex.map((i) => Array.from(m.data.subarray(i * m.d, (i + 1) * m.d)))
        const Ks = kernelMatrix(h, kernel, vectors)
        let q = 0
        for (let a = 0; a < coef.length; a++)
          for (let b = 0; b < coef.length; b++) q += (coef[a] ?? 0) * (coef[b] ?? 0) * (Ks[a * coef.length + b] ?? 0)
        radiusSquared = q - s.live.rho
      }
      return {
        kernel: resolveKernel(h as KernelChoice, data.x),
        vectors: supportIndex.map((i) => Array.from(m.data.subarray(i * m.d, (i + 1) * m.d))),
        supportIndex,
        coef,
        rho: s.live.rho,
        radiusSquared,
      }
    },
    channels: { fit: SMO_FIT, predict: NOVELTY_PREDICT },
    chain: (p, h) => noveltyChain(p, h, svdd),
    verbs: (p, _h, chain: (x: TensorLike) => PredictChain<RegressorAnswers, NoveltyPredictChannels>) => ({
      decisionFunction: (x) => chain(x).channels['query/score'](),
      predict: (x) => chain(x).answers.predicted(),
      nFeaturesIn: p.vectors[0]?.length ?? 0,
    }),
    contract: (): Partial<Contract<NoveltyState, SvmPath | 'solver/pair'>> =>
      defineContract({
        'smo/alphaChanged': scalar({
          description: 'the change of the two dual variables updated in the step, |da_i| + |da_j|',
        }),
        'solver/rho': derived<NoveltyState>({
          description: "libsvm's rho",
          compute: (s) => s.live.rho,
        }),
      }),
    probes: {
      'model/support-vectors': probe({
        description: 'the support vectors so far, their coefficients, the offset and the score of every training row',
        compute: (s: NoveltyState) => {
          const support: number[] = []
          const dualCoefficients: number[] = []
          s.live.coef.forEach((c, i) => {
            if (c > 0) {
              support.push(i)
              dualCoefficients.push(c)
            }
          })
          return marginRecord({ support, dualCoefficients, intercept: -s.live.rho, margins: s.scores })
        },
      }),
    },
  })
}

const base: NoveltyHyper = {
  kernel: 'rbf',
  gamma: 'scale',
  degree: 3,
  coef0: 0,
  tol: 1e-3,
  selection: 'second-order',
  maxIterations: 200_000,
}

/**
 * The one-class support vector machine (scikit-learn `OneClassSVM`): the region of feature space holding most of the
 * data, from the dual min 1/2 a^T K a with sum a = nu n and 0 <= a <= 1. `decisionFunction` is positive inside the
 * region; at most a fraction nu of the training points fall outside it.
 *
 * It solves its dual by SMO only: the nu form has no standard smooth variant (a squared slack replaces nu, the bound on the
 * outlier fraction, by a penalty C, which is the squared-slack {@link svdd}, the same machine for a kernel of constant
 * diagonal), so there is no `solver` slot here.
 *
 * @concept support-vector-machines
 * @reference B. Schoelkopf et al., Estimating the support of a high-dimensional distribution (2001).
 * @index estimator One-class SVM for novelty detection.
 * @example
 * ```ts
 * import { oneClassSvm } from 'omai-engine/svm'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [0.1], [-0.1], [0.2], [-0.2], [0.05]]
 * toFlat(oneClassSvm({ nu: 0.2, gamma: 1 }).fit({ x }).predict([[0], [10]])) // => [1, -1]
 * ```
 */
export const oneClassSvm: EstimatorFactory<
  SvmEstimator<
    OneClassHyper,
    NoveltyState,
    NoveltyParams,
    NoveltyVerbs,
    SmoFitChannels,
    NoveltyPredictChannels,
    RegressorAnswers,
    SvmPath | 'solver/pair',
    SvmProbes<NoveltyState, OneClassHyper>
  >
> = estimatorFactory(
  noveltyEstimator<OneClassHyper>('svm/one-class', false, { ...base, nu: 0.5 } as OneClassHyper, (h) => ({
    nu: real(0.01, 1, { default: Math.min(Math.max(h.nu, 0.01), 1), label: 'nu' }),
  })),
  {
    nu: 'number',
    kernel: 'any',
    gamma: 'any',
    degree: 'number',
    coef0: 'number',
    tol: 'number',
    selection: ['second-order', 'first-order'],
    maxIterations: 'number',
  },
)

/**
 * The support vector data description (Tax and Duin): the smallest ball in feature space enclosing the data up to a
 * penalty C on points outside it. `decisionFunction` is R^2 minus the squared distance to the centre, positive inside.
 * `loss: 'squaredSlack'` is the L2-SVDD, whose primal is smooth: every solver of `smoothSolvers` (the `solver`
 * hyperparameter, from `svddSolvers`) minimises it, and `smo` (default) solves its dual; the linear slack admits `smo` only.
 *
 * @concept support-vector-machines
 * @reference D. Tax and R. Duin, Support vector data description (2004).
 * @index estimator Support vector data description for novelty detection.
 * @example
 * ```ts
 * import { svdd } from 'omai-engine/svm'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [0.1], [-0.1], [0.2], [-0.2], [0.05]]
 * toFlat(svdd({ C: 0.5, gamma: 1 }).fit({ x }).predict([[0], [10]])) // => [1, -1]
 * ```
 */
export const svdd: EstimatorFactory<
  SvmEstimator<
    SvddHyper,
    NoveltyState,
    NoveltyParams,
    NoveltyVerbs,
    SmoFitChannels,
    NoveltyPredictChannels,
    RegressorAnswers,
    SvmPath | 'solver/pair',
    SvmProbes<NoveltyState, SvddHyper>
  >
> = estimatorFactory(
  noveltyEstimator<SvddHyper>(
    'svm/svdd',
    true,
    { ...base, C: 1, loss: 'slack', solver: solverConfigOf(svddSolvers, { kind: 'smo' }) } as SvddHyper,
    (h) => ({
      loss: choice(['slack', 'squaredSlack'] as const, { default: h.loss, label: 'loss' }),
      solver: svddSolvers.space,
      C: real(0.01, 1, { log: true, default: Math.min(Math.max(h.C, 0.01), 1), label: 'C' }),
    }),
  ),
  {
    C: 'number',
    loss: ['slack', 'squaredSlack'],
    solver: 'any',
    kernel: 'any',
    gamma: 'any',
    degree: 'number',
    coef0: 'number',
    tol: 'number',
    selection: ['second-order', 'first-order'],
    maxIterations: 'number',
  },
)
