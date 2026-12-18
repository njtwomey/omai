/**
 * Support vector regression (scikit-learn's `SVR` and `NuSVR`, libsvm's epsilon-SVR and nu-SVR) as estimators on the
 * iterative base: the epsilon-insensitive tube around the fit, whose width is given (epsilon) or found (nu), solved by
 * the library's SMO over the 2n variables of the dual one working pair per step. The fitted model is the kernel
 * expansion over the support vectors, the points on or outside the tube. The solver is a slot (`solver`, see
 * `svrSolvers`): SMO by default; with `loss: 'squaredEpsilonInsensitive'` the primal is smooth and any solver of
 * `smoothSolvers` minimises it.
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
  type Chain,
  type LearnData,
  matrixView,
  observable,
  type PredictChain,
  type RegressorAnswers,
  sampleWeightsOf,
  targetVector,
} from '../learn/index.ts'
import { type SmoState, solverConfigOf } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import { key as makeKey } from '../random/index.ts'
import { choice, dict, real, type SpaceValue } from '../space/index.ts'
import { asTensor, fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type Contract,
  channels,
  defineContract,
  derived,
  scalar,
  stateFromJson,
  stateToJson,
} from '../trace/index.ts'
import {
  type Dual,
  dualMetrics,
  dualReason,
  dualStatus,
  type EndedState,
  nuSvrDual,
  plainNumbers,
  svrDual,
  toLive,
} from './_dual.ts'
import { checkSmoothSolver, type SvrLoss, squaredSvrDualFor, squaredSvrPrimal, svrSolvers } from './_squared-slack.ts'
import { SVR_FIT, SVR_PREDICT, type SvmEstimator, type SvrFitChannels } from './channels.ts'
import type { SvmPath } from './classifier.ts'

export { type SvrLoss, svrSolvers } from './_squared-slack.ts'

/** The hyperparameters of {@link svr}. */
export interface SvrHyper {
  /** `epsilon` (a given tube width) or `nu` (the width found, nu bounding the points outside it). */
  readonly form: 'epsilon' | 'nu'
  readonly C: number
  /** The half-width of the tube of the epsilon form. */
  readonly epsilon: number
  /** The nu of the nu form, in (0, 1]. */
  readonly nu: number
  readonly kernel: PairwiseKernelMetric | Kernel
  readonly gamma: number | 'scale' | 'auto'
  readonly degree: number
  readonly coef0: number
  readonly tol: number
  readonly selection: 'second-order' | 'first-order'
  readonly maxIter: number
  /** `epsilonInsensitive` (libsvm's) or `squaredEpsilonInsensitive` (the L2-loss SVR, whose primal is smooth; the epsilon form only). */
  readonly loss: SvrLoss
  /**
   * How the model is fitted: a value of `svrSolvers.space`. `smo` (default) is libsvm's dual solver and reaches either
   * loss; with `loss: 'squaredEpsilonInsensitive'` every solver of `smoothSolvers` minimises the primal over the kernel
   * expansion.
   */
  readonly solver: SpaceValue
}

/** The fitted parameters of {@link svr}: plain JSON. */
export type SvrParams = {
  readonly kernel: ResolvedKernel
  /** The support vectors: training rows with a nonzero coefficient. */
  readonly vectors: number[][]
  /** The training row of each support vector (`support_`). */
  readonly supportIndex: number[]
  /** alpha - alpha* of each support vector (`dual_coef_`). */
  readonly coef: number[]
  readonly intercept: number
  /** The half-width of the tube. */
  readonly tube: number
}

/** What a fitted SVR offers. */
export interface SvrVerbs {
  readonly predict: (x: TensorLike) => Tensor
  /** The coefficient of determination on a labelled dataset. */
  readonly score: (data: LearnData) => number
  readonly nFeaturesIn: number
}

/** The state of {@link svr}. */
export interface SvrState {
  readonly smo: SmoState
  /** alpha - alpha* over the training rows, and rho, at `smo`. */
  readonly live: { readonly coef: number[]; readonly rho: number }
  /** The residuals `t_i - f(x_i)` at `smo`. */
  readonly residuals: number[]
  readonly tube: number
}

const WHO = 'svr'

function prepare(
  data: LearnData,
  h: SvrHyper,
): {
  readonly n: number
  readonly kernel: ResolvedKernel
  readonly t: Float64Array
  dualOf(key?: Key): Dual
} {
  const m = matrixView(data.x, WHO)
  const t = targetVector(data.y ?? [], WHO, m.n)
  if (h.form === 'nu' && data.weights !== undefined)
    throw new OmaiError('value', `${WHO}: sample weights are not supported by the nu form`)
  const squared = h.loss === 'squaredEpsilonInsensitive'
  if (squared && h.form === 'nu')
    throw new OmaiError(
      'value',
      `${WHO}: the squared epsilon-insensitive loss is an epsilon form (the nu form has no squared dual)`,
    )
  checkSmoothSolver(
    WHO,
    { kind: svrSolvers.modeOf(h.solver).name },
    squared,
    'epsilon-insensitive',
    'squaredEpsilonInsensitive',
  )
  const kernel = resolveKernel(h as KernelChoice, data.x)
  const w = sampleWeightsOf(data.weights, m.n, WHO)
  const options = { tol: h.tol, selection: h.selection }
  let dual: Dual | undefined
  const dualOf = (key: Key = makeKey(0)): Dual => {
    if (dual === undefined) {
      // The Gram matrix is made here, when the dual is first asked for: an algorithm built for its contract never asks.
      const K = kernelMatrix(h, kernel, data.x)
      const C = w.map((v) => v * h.C)
      dual = squared
        ? squaredSvrDualFor(squaredSvrPrimal(K, t, C, h.epsilon, options), h.solver, key)
        : h.form === 'nu'
          ? nuSvrDual(K, t, h.C, h.nu, options)
          : svrDual(K, t, C, h.epsilon, options)
    }
    return dual
  }
  return { n: m.n, kernel, t, dualOf }
}

const snapshot = (dual: Dual, smo: SmoState): Pick<SvrState, 'smo' | 'live' | 'residuals' | 'tube'> => ({
  smo,
  live: toLive(dual.expansion(smo)),
  residuals: plainNumbers(dual.margins(smo)),
  tube: dual.tube?.(smo) ?? 0,
})

/** The query chain of a support vector regression: the kernel values with the support vectors, what each adds and their sum. */
function svrChain(p: SvrParams, h: SvrHyper): Chain<RegressorAnswers, ExpansionPredictChannels> {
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
      answers: { predicted: step('predicted', () => score()) },
      channels: { 'query/kernel': e.kernel, 'query/support': e.support, 'query/score': score },
    }
  }
}

/**
 * Support vector regression (scikit-learn `SVR`, libsvm's epsilon-SVR; `form: 'nu'` is `NuSVR`). One SMO working pair
 * per step on the dual over (alpha, alpha*). With the channels switched on (`withObservables`), `solver/dual` rises,
 * `solver/gap` falls to zero and `smo/alphaChanged` says how far the pair moved; a query reports the kernel values and
 * what each support vector adds. A session's `model/support-vectors` is the tube so far, with each point's residual. The fitted
 * value's parameters hold the support vectors, their coefficients, the intercept and the tube width.
 *
 * The solver is a hyperparameter (`solver`, from `svrSolvers`): `smo` (default) solves the dual and reaches both losses;
 * `loss: 'squaredEpsilonInsensitive'` (the L2-loss SVR, epsilon form) has a smooth primal over the kernel-expansion
 * coefficients and the intercept, which every solver of `smoothSolvers` minimises. The epsilon-insensitive loss is not
 * smooth, so a smooth solver with it throws.
 *
 * @concept support-vector-machines
 * @reference A. J. Smola and B. Schoelkopf, A tutorial on support vector regression (2004).
 * @index estimator Support vector regression.
 * @example
 * ```ts
 * import { svr } from 'omai-engine/svm'
 * import { toFlat } from 'omai-engine/tensor'
 * const fitted = svr.with({ kernel: 'linear', C: 100, epsilon: 0.01 }).fit({ x: [[0], [1], [2], [3]], y: [1, 3, 5, 7] })
 * toFlat(fitted.predict([[4]])).map((v) => Math.round(v * 10) / 10) // => [9]
 * ```
 */
export const svr: SvmEstimator<
  SvrHyper,
  SvrState,
  SvrParams,
  SvrVerbs,
  SvrFitChannels,
  ExpansionPredictChannels,
  RegressorAnswers,
  SvmPath | 'solver/pair'
> = observable<
  SvrHyper,
  SvrState,
  SvrParams,
  SvrVerbs,
  SvmPath | 'solver/pair',
  RegressorAnswers,
  SvrFitChannels,
  ExpansionPredictChannels
>({
  name: 'svm/svr',
  kind: 'regressor',
  defaults: {
    form: 'epsilon',
    C: 1,
    epsilon: 0.1,
    nu: 0.5,
    kernel: 'rbf',
    gamma: 'scale',
    degree: 3,
    coef0: 0,
    tol: 1e-3,
    selection: 'second-order',
    maxIter: 200_000,
    loss: 'epsilonInsensitive',
    solver: solverConfigOf(svrSolvers, { kind: 'smo' }),
  },
  hyperSpace: (h) =>
    dict({
      loss: choice(['epsilonInsensitive', 'squaredEpsilonInsensitive'] as const, { default: h.loss, label: 'loss' }),
      solver: svrSolvers.space,
      C: real(1e-2, 1e3, { log: true, default: Math.min(Math.max(h.C, 1e-2), 1e3), label: 'C' }),
      ...(h.form === 'epsilon'
        ? { epsilon: real(0, 2, { default: Math.min(Math.max(h.epsilon, 0), 2), label: 'tube half-width' }) }
        : { nu: real(0.01, 1, { default: Math.min(Math.max(h.nu, 0.01), 1), label: 'nu' }) }),
      ...kernelSpace(h),
    }),
  algorithm: (data, h): Algorithm<SvrState, SvmPath | 'solver/pair'> => {
    const { kernel, dualOf } = prepare(data, h)
    const smooth = svrSolvers.modeOf(h.solver).name !== 'smo'
    return {
      name: 'svr',
      config: {
        form: h.form,
        C: h.C,
        epsilon: h.epsilon,
        nu: h.nu,
        kernel: kernel.kernel,
        gamma: kernel.gamma,
        loss: h.loss,
        solver: h.solver,
      },
      schema: channels({
        metrics: {
          ...dualMetrics(smooth),
          support: { description: 'the support vectors (variables of the 2n with alpha > 0)' },
          tube: { description: 'the half-width of the tube (given, or found by the nu form)' },
        },
        tensors: { alphas: { role: 'param', description: 'the dual variables (alpha, alpha*)', shape: ['variables'] } },
        ...(smooth
          ? {}
          : { messages: { pair: { description: 'the working pair (i, j) of the step, as variables of the 2n' } } }),
      }),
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
          support: s.live.coef.reduce((c, v) => c + (v !== 0 ? 1 : 0), 0),
          tube: s.tube,
        },
        tensors: { alphas: { role: 'param', value: s.smo.alpha } },
        ...(s.smo.pair === undefined ? {} : { messages: [{ kind: 'pair', payload: [s.smo.pair[0], s.smo.pair[1]] }] }),
      }),
      serialise: (s) => stateToJson(s),
      deserialise: (j) => stateFromJson(j) as SvrState,
    }
  },
  maxSteps: (h) => h.maxIter,
  params: (s, data, h) => {
    const m = matrixView(data.x, WHO)
    const supportIndex = s.live.coef.flatMap((c, i) => (c !== 0 ? [i] : []))
    return {
      kernel: resolveKernel(h as KernelChoice, data.x),
      vectors: supportIndex.map((i) => Array.from(m.data.subarray(i * m.d, (i + 1) * m.d))),
      supportIndex,
      coef: supportIndex.map((i) => s.live.coef[i] ?? 0),
      intercept: -s.live.rho,
      tube: s.tube,
    }
  },
  channels: { fit: SVR_FIT, predict: SVR_PREDICT },
  chain: svrChain,
  verbs: (p, _h, chain: (x: TensorLike) => PredictChain<RegressorAnswers, ExpansionPredictChannels>) => {
    const d = p.vectors[0]?.length ?? 0
    const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
    return {
      predict,
      score: (data) => {
        const truth = toFlat(asTensor(data.y ?? []))
        const fit = toFlat(predict(data.x))
        const mean = truth.reduce((a, b) => a + b, 0) / Math.max(1, truth.length)
        let rss = 0
        let tss = 0
        truth.forEach((v, i) => {
          rss += (v - (fit[i] ?? 0)) ** 2
          tss += (v - mean) ** 2
        })
        return tss === 0 ? 0 : 1 - rss / tss
      },
      nFeaturesIn: d,
    }
  },
  contract: () =>
    defineContract({
      'smo/alphaChanged': scalar({
        description: 'the change of the two dual variables updated in the step, |da_i| + |da_j|',
      }),
      'solver/rho': derived<SvrState>({
        description: "libsvm's rho",
        compute: (s) => s.live.rho,
      }),
      'model/support-vectors': derived<SvrState>({
        description:
          'the support vectors of the tube so far: coefficients, intercept and the residual of every training row',
        compute: (s) => {
          const support: number[] = []
          const dualCoefficients: number[] = []
          s.live.coef.forEach((c, i) => {
            if (c !== 0) {
              support.push(i)
              dualCoefficients.push(c)
            }
          })
          return marginRecord({ support, dualCoefficients, intercept: -s.live.rho, margins: s.residuals })
        },
      }),
    }) as unknown as Contract<SvrState, SvmPath | 'solver/pair'>,
})

/**
 * The nu form of {@link svr} (scikit-learn's `NuSVR`): the tube width is found, nu bounding the fraction of points
 * outside it above and the fraction of support vectors below.
 *
 * @index estimator nu-support vector regression.
 * @example
 * ```ts
 * import { nuSvr } from 'omai-engine/svm'
 * nuSvr.fit({ x: [[0], [1], [2], [3]], y: [1, 3, 5, 7] }).params.tube >= 0 // => true
 * ```
 */
export const nuSvr: SvmEstimator<
  SvrHyper,
  SvrState,
  SvrParams,
  SvrVerbs,
  SvrFitChannels,
  ExpansionPredictChannels,
  RegressorAnswers,
  SvmPath | 'solver/pair'
> = svr.with({ form: 'nu' })
