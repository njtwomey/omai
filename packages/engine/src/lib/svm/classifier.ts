/**
 * Support vector classification (scikit-learn's `SVC` and `NuSVC`, libsvm's C-SVC and nu-SVC) as estimators on the
 * iterative base: the maximum-margin classifier in a kernel's feature space, found by the library's sequential minimal
 * optimisation with one working-pair update per step, one-versus-one for more than two classes (the pairs solved in
 * turn) and Platt-scaled probabilities with pairwise coupling as a last step. The fitted model is the kernel expansion
 * over the support vectors, so the model at any step of the dual is available. The solver is a slot (`solver`, see
 * `svcSolvers`): SMO by default; with `loss: 'squaredHinge'` the primal is smooth and any solver of `smoothSolvers`
 * minimises it.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  cachedByData,
  encodeLabels,
  type LearnData,
  type ModelProbeContext,
  matrixView,
  type NoChannels,
  observable,
  type PredictChain,
  sampleWeightsOf,
} from '../estimator/index.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { marginRecord } from '../exposition/index.ts'
import {
  type Kernel,
  type KernelChoice,
  kernelMatrix,
  kernelSpace,
  type PairwiseKernelMetric,
  type ResolvedKernel,
  resolveKernel,
} from '../kernels/index.ts'
import { plattScaling } from '../learn/calibration.ts'
import { type SmoState, nuSvcDual as solveNuSvc, solverConfigOf, svcDual as solveSvc } from '../optim/index.ts'
import { foldIn, type Key, key as makeKey, permutation } from '../random/index.ts'
import { choice, dict, real, type SpaceValue } from '../space/index.ts'
import { asTensor, fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type Contract,
  channelSchema,
  defineContract,
  derived,
  probe,
  type RunStatus,
  type StopReason,
  scalar,
} from '../trace/index.ts'
import {
  cSvcDual,
  type Dual,
  dualReason,
  dualStatus,
  type EndedState,
  nuSvcDual,
  plainNumbers,
  submatrix,
  toLive,
} from './_dual.ts'
import {
  checkSolver,
  type SvcLoss,
  solveSquaredSvc,
  squaredDualFor,
  squaredHingePrimal,
  svcSolvers,
} from './_squared.ts'
import {
  SVC_FIT,
  SVC_PREDICT,
  type SvcAnswers,
  type SvcFitChannels,
  type SvcPredictChannels,
  type SvmEstimator,
  type SvmProbes,
  svcSolverChannels,
} from './channels.ts'
import { pairwiseCoupling } from './probability.ts'

export { type SvcLoss, svcSolvers } from './_squared.ts'

/** The hyperparameters of {@link svc}. */
export interface SvcHyper {
  /** `c` (the penalty C) or `nu` (a bound on margin errors and support vectors). */
  readonly form: 'c' | 'nu'
  /** The penalty of the C form (scikit-learn's C). */
  readonly C: number
  /** The nu of the nu form, in (0, 1]. */
  readonly nu: number
  readonly kernel: PairwiseKernelMetric | Kernel
  readonly gamma: number | 'scale' | 'auto'
  readonly degree: number
  readonly coef0: number
  /** The solver's tolerance on the KKT violation (libsvm's eps, default 1e-3). */
  readonly tol: number
  readonly selection: 'second-order' | 'first-order'
  /** The most steps (SMO pair updates over all the pairs of classes) a fit may take. */
  readonly maxIterations: number
  /** Fit Platt probabilities by internal cross-validation as a last step (the C form only needs it for `predictProba`). */
  readonly probability: boolean
  /** The folds of the cross-validation behind the probabilities. */
  readonly folds: number
  /** Per-class multipliers of C (by label), or `balanced` (n / (k n_c)). */
  readonly classWeight: 'balanced' | Readonly<Record<number, number>> | null
  /** The shape of `decisionFunction` for more than two classes: scikit-learn's `ovr` transform of the votes, or the raw `ovo` pairs. */
  readonly decisionShape: 'ovr' | 'ovo'
  /** `hinge` (the C-SVC) or `squaredHinge` (the L2-loss SVM, whose primal is smooth; the C form only). */
  readonly loss: SvcLoss
  /**
   * How a pair is fitted: a value of `svcSolvers.space`. `smo` (default) is libsvm's dual solver and reaches either
   * loss; with `loss: 'squaredHinge'` every solver of `smoothSolvers` minimises the primal over the kernel expansion.
   */
  readonly solver: SpaceValue
}

/**
 * The paths the support vector machines (`svc`, `svr`, `oneClassSvm`, `svdd`) log beside the base's: the change of the
 * working pair and the model so far (the SMO's own channels are the base's `solver/...`).
 *
 * @example
 * ```ts
 * import type { SvmPath } from 'omai-engine/svm'
 * const path: SvmPath = 'smo/alphaChanged'
 * path // => 'smo/alphaChanged'
 * ```
 */
export type SvmPath = 'smo/alphaChanged' | 'model/support-vectors'

/** One machine of the one-versus-one decomposition. */
export type SvcPair = {
  /** The class index (into `classes`) that decision values above zero vote for. */
  readonly positive: number
  readonly negative: number
  /** The rows of the pair's problem: the training rows of `negative`/`positive` in libsvm's order. */
  readonly rows: number[]
  /** Positions of the pair's support vectors among `vectors`. */
  readonly support: number[]
  /** The expansion coefficients (y_i alpha_i), one per support vector. */
  readonly coef: number[]
  readonly intercept: number
  /** Platt's a and b: P(positive) = 1 / (1 + exp(a f + b)), when probabilities were fitted. */
  readonly platt: { readonly a: number; readonly b: number } | null
}

/** The fitted parameters of {@link svc}: plain JSON. */
export type SvcParams = {
  readonly classes: number[]
  readonly kernel: ResolvedKernel
  /** The support vectors (rows of the training data), ordered by class and then by row (scikit-learn's order). */
  readonly vectors: number[][]
  /** The training row of each support vector (`support_`). */
  readonly supportIndex: number[]
  /** The number of support vectors of each class (`n_support_`). */
  readonly nSupport: number[]
  readonly pairs: SvcPair[]
}

/** What a fitted SVC offers. */
export interface SvcVerbs {
  readonly predict: (x: TensorLike) => Tensor
  /** `[m]` for two classes (positive for the second class); `[m, k]` votes plus confidences (`ovr`) or `[m, k (k - 1) / 2]` pairs (`ovo`). */
  readonly decisionFunction: (x: TensorLike) => Tensor
  /** Present when the probabilities were fitted. */
  readonly predictProba?: (x: TensorLike) => Tensor
  /** The mean accuracy on a labelled dataset. */
  readonly score: (data: LearnData) => number
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
}

/** A solved pair, kept in the state. */
export type PairSolution = { readonly coef: number[]; readonly rho: number; readonly iterations: number }

/** The state of {@link svc}: the pair being solved, the pairs solved, and the probabilities once fitted. */
export interface SvcState {
  readonly phase: 'fit' | 'calibrate' | 'done'
  /** The pair being solved (the last one once all are). */
  readonly current: number
  readonly smo: SmoState
  /** The expansion of `smo`: coefficients over the pair's rows, and rho. */
  readonly live: { readonly coef: number[]; readonly rho: number }
  /** The margins `y_i f(x_i)` of the pair's rows at `smo`. */
  readonly margins: number[]
  readonly solved: PairSolution[]
  readonly platt: ({ readonly a: number; readonly b: number } | null)[]
  /** The verdict and the words of a smooth solver that stopped a pair short of its optimum. */
  readonly ended?: RunStatus
  readonly why?: string | StopReason
}

/** How bad a pair's verdict is, to keep the worst: a failed solver over one that stalled, a diverged one over both. */
const gravity = (status: RunStatus | undefined): number =>
  status === 'diverged' ? 3 : status === 'failed' ? 2 : status === 'completed' ? 1 : 0

/** The layout of a fit: classes, the pairs of the decomposition with their rows, the resolved kernel. */
interface Layout {
  readonly n: number
  readonly d: number
  readonly x: Float64Array
  readonly classes: readonly number[]
  readonly codes: Int32Array
  readonly pairs: { readonly positive: number; readonly negative: number; readonly rows: number[] }[]
  readonly kernel: ResolvedKernel
}

const WHO = 'svc'

function layoutOf(data: LearnData, h: SvcHyper): Layout {
  const m = matrixView(data.x, WHO)
  const { classes, codes } = encodeLabels(data.y ?? [], WHO, m.n)
  if (classes.length < 2) throw new OmaiError('value', `${WHO}: needs at least two classes`)
  const members = classes.map((_, c) => Array.from(codes).flatMap((v, i) => (v === c ? [i] : [])))
  const pairs: Layout['pairs'] = []
  for (let a = 0; a < classes.length; a++) {
    for (let b = a + 1; b < classes.length; b++) {
      const rows = [...(members[a] ?? []), ...(members[b] ?? [])]
      // Two classes: scikit-learn's convention, decision values above zero favour the second class.
      pairs.push(classes.length === 2 ? { positive: 1, negative: 0, rows } : { positive: a, negative: b, rows })
    }
  }
  return { n: m.n, d: m.d, x: m.data, classes, codes, pairs, kernel: resolveKernel(h as KernelChoice, data.x) }
}

/** The layout of a fit, made once per data and hyperparameters (the probes read it at every call). */
const layoutOnce = cachedByData(layoutOf)

function penalties(data: LearnData, h: SvcHyper, layout: Layout): Float64Array {
  const w = sampleWeightsOf(data.weights, layout.n, WHO)
  const counts = layout.classes.map((_, c) => layout.codes.reduce((s, v) => s + (v === c ? 1 : 0), 0))
  return Float64Array.from({ length: layout.n }, (_, i) => {
    const c = layout.codes[i] ?? 0
    let weight = 1
    if (h.classWeight === 'balanced') weight = layout.n / (layout.classes.length * (counts[c] ?? 1))
    else if (h.classWeight !== null) weight = h.classWeight[layout.classes[c] ?? 0] ?? 1
    return h.C * weight * (w[i] ?? 1)
  })
}

/**
 * The pair's decision values on held-out rows by a sub-fit on the rest (libsvm's cross-validation for Platt). `K` is the
 * Gram matrix of all the samples (row stride `stride`) and `rows` the rows of the pair, so no copy of the pair's matrix is made.
 */
function crossValidated(
  K: Float64Array,
  stride: number,
  rows: readonly number[],
  y: Float64Array,
  C: Float64Array,
  h: SvcHyper,
  order: readonly number[],
): Float64Array {
  const m = y.length
  const dec = new Float64Array(m)
  const k = Math.max(2, Math.min(h.folds, m))
  for (let f = 0; f < k; f++) {
    const held = order.filter((_, pos) => pos % k === f)
    const train = order.filter((_, pos) => pos % k !== f)
    const ys = Float64Array.from(train, (i) => y[i] ?? 1)
    const positives = ys.reduce((s, v) => s + (v > 0 ? 1 : 0), 0)
    if (positives === 0 || positives === ys.length) {
      for (const i of held) dec[i] = positives === 0 ? -1 : 1
      continue
    }
    const raw = submatrix(
      K,
      stride,
      train.map((pos) => rows[pos] ?? 0),
    )
    const sub = fromStorage(raw, [train.length, train.length], 'float64')
    const options = { tol: h.tol, selection: h.selection }
    const r =
      h.loss === 'squaredHinge'
        ? solveSquaredSvc(
            raw,
            ys,
            Float64Array.from(train, (i) => C[i] ?? 0),
            options,
          )
        : h.form === 'nu'
          ? solveNuSvc(sub, ys, Math.min(h.nu, (2 * Math.min(positives, ys.length - positives)) / ys.length), options)
          : solveSvc(
              sub,
              ys,
              Float64Array.from(train, (i) => C[i] ?? 0),
              options,
            )
    const coef = toFlat(r.coef)
    for (const i of held) {
      let s = r.bias
      for (let t = 0; t < train.length; t++)
        s += (coef[t] ?? 0) * (K[(rows[i] ?? 0) * stride + (rows[train[t] ?? 0] ?? 0)] ?? 0)
      dec[i] = s
    }
  }
  return dec
}

/** Whether any pair carries a Platt map. */
const probabilistic = (p: SvcParams): boolean => p.pairs.length > 0 && p.pairs.every((pair) => pair.platt !== null)

function paramsOf(state: SvcState, data: LearnData, h: SvcHyper): SvcParams {
  const layout = layoutOf(data, h)
  const solutions = layout.pairs.map((pair, k) => {
    const s = state.solved[k]
    if (s !== undefined) return s.coef
    if (k === state.current) return state.live.coef
    return new Array<number>(pair.rows.length).fill(0)
  })
  const rhos = layout.pairs.map((_, k) => state.solved[k]?.rho ?? (k === state.current ? state.live.rho : 0))
  // A row is a support vector if any pair gives it a coefficient; vectors are ordered by class, then by row.
  const isSupport = new Uint8Array(layout.n)
  layout.pairs.forEach((pair, k) => {
    pair.rows.forEach((row, t) => {
      if ((solutions[k]?.[t] ?? 0) !== 0) isSupport[row] = 1
    })
  })
  const supportIndex: number[] = []
  const nSupport = layout.classes.map(() => 0)
  layout.classes.forEach((_, c) => {
    for (let i = 0; i < layout.n; i++) {
      if (isSupport[i] === 1 && layout.codes[i] === c) {
        supportIndex.push(i)
        nSupport[c] = (nSupport[c] ?? 0) + 1
      }
    }
  })
  const position = new Map(supportIndex.map((row, t) => [row, t]))
  const pairs = layout.pairs.map((pair, k): SvcPair => {
    const support: number[] = []
    const coef: number[] = []
    pair.rows.forEach((row, t) => {
      const c = solutions[k]?.[t] ?? 0
      if (c !== 0) {
        support.push(position.get(row) ?? 0)
        coef.push(c)
      }
    })
    return { ...pair, support, coef, intercept: -(rhos[k] ?? 0), platt: state.platt[k] ?? null }
  })
  return {
    classes: [...layout.classes],
    kernel: layout.kernel,
    vectors: supportIndex.map((row) => Array.from(layout.x.subarray(row * layout.d, (row + 1) * layout.d))),
    supportIndex,
    nSupport,
    pairs,
  }
}

const vector = (v: ArrayLike<number>): Tensor => fromStorage(Float64Array.from(v), [v.length], 'float64')

/**
 * The query chain of a support vector classifier: the kernel values with the support vectors, the decision value of every
 * pair of classes (summed over the pair's own support), the votes and, with Platt maps, the probabilities.
 */
function svcChain(p: SvcParams, h: SvcHyper): Chain<SvcAnswers, SvcPredictChannels> {
  const k = p.classes.length
  const d = p.vectors[0]?.length ?? 0
  const nv = p.vectors.length
  const pairs = p.pairs.length
  return (x, step) => {
    const rows = step('rows', () => matrixView(x, WHO, d > 0 ? { nFeatures: d } : {}))
    const cross = step('kernel', () => {
      rows()
      return nv === 0 ? new Float64Array(0) : kernelMatrix(h, p.kernel, x, p.vectors)
    })
    const scores = step('score', () => {
      const m = rows().n
      const K = cross()
      const f = new Float64Array(m * pairs)
      for (let s = 0; s < pairs; s++) {
        const pair = p.pairs[s] as SvcPair
        for (let i = 0; i < m; i++) {
          let v = pair.intercept
          if (nv > 0)
            for (let t = 0; t < pair.support.length; t++)
              v += (pair.coef[t] ?? 0) * (K[i * nv + (pair.support[t] ?? 0)] ?? 0)
          f[i * pairs + s] = v
        }
      }
      return f
    })
    const votes = step('votes', () => {
      const m = rows().n
      const f = scores()
      const v = new Float64Array(m * k)
      const confidence = new Float64Array(m * k)
      p.pairs.forEach((pair, s) => {
        for (let i = 0; i < m; i++) {
          const dec = f[i * pairs + s] ?? 0
          const winner = dec > 0 ? pair.positive : pair.negative
          v[i * k + winner] = (v[i * k + winner] ?? 0) + 1
          confidence[i * k + pair.positive] = (confidence[i * k + pair.positive] ?? 0) + dec
          confidence[i * k + pair.negative] = (confidence[i * k + pair.negative] ?? 0) - dec
        }
      })
      return { v, confidence }
    })
    const predicted = step('predicted', () => {
      const m = rows().n
      const { v } = votes()
      return vector(
        Float64Array.from({ length: m }, (_, i) => {
          let best = 0
          for (let c = 1; c < k; c++) if ((v[i * k + c] ?? 0) > (v[i * k + best] ?? 0)) best = c
          return p.classes[best] ?? 0
        }),
      )
    })
    const fitted = probabilistic(p)
    const pairwise = step('pairwise', () => {
      const f = scores()
      return Float64Array.from(f, (v, at) => {
        const platt = p.pairs[at % pairs]?.platt ?? { a: -1, b: 0 }
        const z = platt.a * v + platt.b
        const q = z >= 0 ? Math.exp(-z) / (1 + Math.exp(-z)) : 1 / (1 + Math.exp(z))
        return Math.min(Math.max(q, 1e-7), 1 - 1e-7)
      })
    })
    const proba = step('proba', () => {
      const m = rows().n
      const q = pairwise()
      const out = new Float64Array(m * k)
      for (let i = 0; i < m; i++) {
        const r = Array.from({ length: k }, () => new Array<number>(k).fill(0))
        p.pairs.forEach((pair, s) => {
          const clipped = q[i * pairs + s] ?? 0
          ;(r[pair.positive] as number[])[pair.negative] = clipped
          ;(r[pair.negative] as number[])[pair.positive] = 1 - clipped
        })
        const probs = k === 2 ? [r[0]?.[1] ?? 0.5, r[1]?.[0] ?? 0.5] : pairwiseCoupling(r)
        for (let c = 0; c < k; c++) out[i * k + c] = probs[c] ?? 0
      }
      return fromStorage(out, [m, k], 'float64')
    })
    const matrix = (values: Float64Array, columns: number): Tensor<'float64'> =>
      fromStorage(values, [rows().n, columns], 'float64') as Tensor<'float64'>
    return {
      answers: { predicted, ...(fitted ? { proba } : {}) },
      channels: {
        'query/kernel': step('query/kernel', () => matrix(cross(), nv)),
        'query/support': step('query/support', () => {
          const m = rows().n
          const K = cross()
          const out = new Float64Array(m * nv * pairs)
          p.pairs.forEach((pair, s) => {
            for (let i = 0; i < m; i++)
              for (let t = 0; t < pair.support.length; t++) {
                const at = pair.support[t] ?? 0
                out[(i * nv + at) * pairs + s] = (pair.coef[t] ?? 0) * (K[i * nv + at] ?? 0)
              }
          })
          return fromStorage(out, [m, nv, pairs], 'float64') as Tensor<'float64'>
        }),
        'query/score': step('query/score', () => matrix(scores(), pairs)),
        'query/votes': step('query/votes', () => matrix(votes().v, k)),
        'query/pairwise': step('query/pairwise', () => (fitted ? matrix(pairwise(), pairs) : null)),
      },
    }
  }
}

function verbsOf(
  p: SvcParams,
  h: SvcHyper,
  chain: (x: TensorLike) => PredictChain<SvcAnswers, SvcPredictChannels>,
): SvcVerbs {
  const k = p.classes.length
  const d = p.vectors[0]?.length ?? 0
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  return {
    predict,
    decisionFunction: (x) => {
      const chained = chain(x)
      const score = chained.channels['query/score']()
      const m = score.shape[0] ?? 0
      if (k === 2) return vector(toFlat(score))
      if (h.decisionShape === 'ovo') return score
      const votes = toFlat(chained.channels['query/votes']())
      const confidence = new Float64Array(m * k)
      const f = toFlat(score)
      p.pairs.forEach((pair, s) => {
        for (let i = 0; i < m; i++) {
          const dec = f[i * p.pairs.length + s] ?? 0
          confidence[i * k + pair.positive] = (confidence[i * k + pair.positive] ?? 0) + dec
          confidence[i * k + pair.negative] = (confidence[i * k + pair.negative] ?? 0) - dec
        }
      })
      return fromStorage(
        Float64Array.from(votes, (vote, idx) => {
          const c = confidence[idx] ?? 0
          return vote + c / (3 * (Math.abs(c) + 1))
        }),
        [m, k],
        'float64',
      )
    },
    score: (data) => {
      const predicted = toFlat(predict(data.x))
      const truth = toFlat(asTensor(data.y ?? []))
      return predicted.reduce((s, v, i) => s + (v === truth[i] ? 1 : 0), 0) / Math.max(1, predicted.length)
    },
    ...(probabilistic(p)
      ? { predictProba: (x: TensorLike): Tensor => (chain(x).answers.proba as () => Tensor)() }
      : {}),
    classes: p.classes,
    nFeaturesIn: d,
  }
}

/** Everything the algorithm needs from the data, built once: the layout, the Gram matrix, the penalties and the duals. */
function prepare(
  data: LearnData,
  h: SvcHyper,
): {
  readonly layout: Layout
  /** The Gram matrix of the samples, computed when first asked for (an algorithm built only for its contract never asks). */
  gram(): Float64Array
  readonly C: Float64Array
  dualOf(k: number, key?: Key): Dual
} {
  const layout = layoutOf(data, h)
  if (h.form === 'nu' && data.weights !== undefined)
    throw new OmaiError('value', `${WHO}: sample weights are not supported by the nu form`)
  if (h.loss === 'squaredHinge' && h.form === 'nu')
    throw new OmaiError('value', `${WHO}: the squared hinge is a C form (the nu form has no squared-hinge dual)`)
  checkSolver(WHO, { kind: svcSolvers.modeOf(h.solver).name }, h.loss)
  let K: Float64Array | undefined
  const gram = (): Float64Array => {
    K ??= kernelMatrix(h, layout.kernel, data.x)
    return K
  }
  const C = penalties(data, h, layout)
  const options = { tol: h.tol, selection: h.selection }
  const duals = new Map<number, Dual>()
  const dualOf = (k: number, key: Key = makeKey(0)): Dual => {
    let dual = duals.get(k)
    if (dual === undefined) {
      const pair = layout.pairs[k] as Layout['pairs'][number]
      const y = Float64Array.from(pair.rows, (i) => (layout.codes[i] === pair.positive ? 1 : -1))
      const Cp = Float64Array.from(pair.rows, (i) => C[i] ?? 0)
      // The SMO duals read the pair's rows of the Gram matrix in place; the squared hinge's primal reads its matrix whole.
      dual =
        h.loss === 'squaredHinge'
          ? squaredDualFor(squaredHingePrimal(submatrix(gram(), layout.n, pair.rows), y, Cp, options), h.solver, key)
          : h.form === 'nu'
            ? nuSvcDual(gram(), y, h.nu, options, pair.rows)
            : cSvcDual(gram(), y, Cp, options, pair.rows)
      duals.set(k, dual)
    }
    return dual
  }
  return { layout, gram, C, dualOf }
}

/**
 * Support vector classification (scikit-learn `SVC`, libsvm's C-SVC; `form: 'nu'` is `NuSVC`). The dual is solved by
 * the library's SMO, one working-pair update per step. With the channels switched on (`withObservables`), `solver/dual`
 * rises and `solver/gap` falls to zero, `smo/alphaChanged` says how far the pair moved and `solver/pair` names it; a
 * query reports the kernel values, what each support vector adds, the pairs' decision values and votes. A session's
 * `model/support-vectors` is the model so far. More than two
 * classes are solved one pair at a time (one-versus-one); `probability: true` adds a last step fitting Platt maps by
 * internal cross-validation. The fitted value's parameters hold the support vectors, their dual coefficients and the
 * intercepts, so it predicts by the kernel expansion alone.
 *
 * @concept support-vector-machines
 * @reference C.-C. Chang and C.-J. Lin, LIBSVM: a library for support vector machines (2011).
 * @index estimator Support vector classifier by SMO over any kernel.
 * @example
 * ```ts
 * import { svc } from 'omai-engine/svm'
 * import { toFlat } from 'omai-engine/tensor'
 * const fitted = svc({ kernel: 'linear', C: 10 }).fit({ x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] })
 * toFlat(fitted.predict([[0.2], [2.8]])) // => [0, 1]
 * fitted.params.nSupport // => [1, 1]
 * ```
 */
export const svc: EstimatorFactory<
  SvmEstimator<
    SvcHyper,
    SvcState,
    SvcParams,
    SvcVerbs,
    SvcFitChannels,
    SvcPredictChannels,
    SvcAnswers,
    SvmPath,
    SvmProbes<SvcState, SvcHyper>
  >
> = estimatorFactory(
  observable<
    SvcHyper,
    SvcState,
    SvcParams,
    SvcVerbs,
    SvmPath,
    SvcAnswers,
    SvcFitChannels,
    SvcPredictChannels,
    NoChannels,
    NoChannels,
    never,
    SvmProbes<SvcState, SvcHyper>
  >({
    name: 'svm/svc',
    kind: 'classifier',
    defaults: {
      form: 'c',
      C: 1,
      nu: 0.5,
      kernel: 'rbf',
      gamma: 'scale',
      degree: 3,
      coef0: 0,
      tol: 1e-3,
      selection: 'second-order',
      maxIterations: 200_000,
      probability: false,
      folds: 5,
      classWeight: null,
      decisionShape: 'ovr',
      loss: 'hinge',
      solver: solverConfigOf(svcSolvers, { kind: 'smo' }),
    },
    hyperSpace: (h) =>
      dict({
        loss: choice(['hinge', 'squaredHinge'] as const, { default: h.loss, label: 'loss' }),
        solver: svcSolvers.space,
        ...(h.form === 'c'
          ? { C: real(1e-2, 1e3, { log: true, default: Math.min(Math.max(h.C, 1e-2), 1e3), label: 'C' }) }
          : { nu: real(0.01, 1, { default: Math.min(Math.max(h.nu, 0.01), 1), label: 'nu' }) }),
        ...kernelSpace(h),
      }),
    algorithm: (data, h): Algorithm<SvcState, SvmPath> => {
      const { layout, gram, C, dualOf } = prepare(data, h)
      const pairCount = layout.pairs.length
      const smooth = svcSolvers.modeOf(h.solver).name !== 'smo'
      const start = (k: number, key: Key): Pick<SvcState, 'smo' | 'live' | 'margins'> => {
        const dual = dualOf(k, key)
        const smo = dual.algorithm.init(key)
        return { smo, live: toLive(dual.expansion(smo)), margins: plainNumbers(dual.margins(smo)) }
      }
      return {
        name: 'svc',
        config: {
          form: h.form,
          C: h.C,
          nu: h.nu,
          kernel: layout.kernel.kernel,
          gamma: layout.kernel.gamma,
          tol: h.tol,
          loss: h.loss,
          solver: h.solver,
        },
        schema: channelSchema(svcSolverChannels(smooth), { omit: smooth ? ['pair'] : ['objective'] }),
        init: (key) => ({
          phase: 'fit',
          current: 0,
          ...start(0, key),
          solved: [],
          platt: layout.pairs.map(() => null),
        }),
        step: (s, ctx) => {
          if (s.phase === 'calibrate') {
            const platt = layout.pairs.map((pair, k) => {
              const y = Float64Array.from(pair.rows, (i) => (layout.codes[i] === pair.positive ? 1 : -1))
              const order = Array.from(permutation(foldIn(ctx.key, k), pair.rows.length).data)
              const dec = crossValidated(
                gram(),
                layout.n,
                pair.rows,
                y,
                Float64Array.from(pair.rows, (i) => C[i] ?? 0),
                h,
                order,
              )
              return plattScaling(
                dec,
                y.map((v) => (v > 0 ? 1 : 0)),
              ).params
            })
            return { ...s, phase: 'done', platt }
          }
          const dual = dualOf(s.current, ctx.key)
          const before = s.smo
          const smo = dual.algorithm.step(before, ctx)
          if (smo.pair !== undefined) {
            const [i, j] = smo.pair
            ctx.log(
              'smo/alphaChanged',
              Math.abs((smo.alpha[i] ?? 0) - (before.alpha[i] ?? 0)) +
                Math.abs((smo.alpha[j] ?? 0) - (before.alpha[j] ?? 0)),
            )
          }
          const live = toLive(dual.expansion(smo))
          const margins = plainNumbers(dual.margins(smo))
          const status = dualStatus(smo)
          if (status === undefined) return { ...s, smo, live, margins }
          // A pair that did not converge says why. The pairs do not depend on one another, so one whose solver failed (a line
          // search at the limit of precision) or diverged leaves the rest to be solved, and the run ends with the worst.
          const why = status === 'converged' ? undefined : dualReason(smo, status, h.tol)
          const ending = why === undefined || gravity(s.ended) > gravity(status) ? {} : { ended: status, why }
          const solved = [...s.solved, { coef: live.coef, rho: live.rho, iterations: smo.iterations }]
          if (s.current + 1 < pairCount)
            return { ...s, ...ending, current: s.current + 1, ...start(s.current + 1, ctx.key), solved }
          return { ...s, ...ending, smo, live, margins, solved, phase: h.probability ? 'calibrate' : 'done' }
        },
        done: (s) => (s.phase === 'done' ? (s.ended ?? 'converged') : undefined),
        reason: (s, _t, status) => {
          if (s.why !== undefined) return s.why
          if (status !== 'converged') return undefined
          return pairCount === 1
            ? dualReason(s.smo, status, h.tol)
            : `every one of the ${pairCount} pairs of classes solved to tolerance ${h.tol}`
        },
        observe: (s) => {
          const dual = dualOf(s.current)
          const pair = layout.pairs[s.current] as Layout['pairs'][number]
          return {
            metrics: {
              ...(smooth ? { objective: (s.smo as EndedState).objective ?? 0 } : {}),
              dual: dual.dual(s.smo),
              gap: dual.gap(s.smo),
              ...(Number.isFinite(s.smo.violation) ? { violation: s.smo.violation } : {}),
              support: s.smo.alpha.reduce((c, v) => c + (v > 0 ? 1 : 0), 0),
            },
            tensors: { alphas: { role: 'param', value: s.smo.alpha } },
            ...(s.smo.pair === undefined
              ? {}
              : {
                  messages: [
                    {
                      kind: 'pair',
                      payload: {
                        i: pair.rows[s.smo.pair[0]] ?? 0,
                        j: pair.rows[s.smo.pair[1]] ?? 0,
                        positive: layout.classes[pair.positive] ?? 0,
                        negative: layout.classes[pair.negative] ?? 0,
                      },
                    },
                  ],
                }),
          }
        },
      }
    },
    maxSteps: (h) => h.maxIterations,
    params: paramsOf,
    channels: { fit: SVC_FIT, predict: SVC_PREDICT },
    chain: svcChain,
    verbs: verbsOf,
    contract: (): Partial<Contract<SvcState, SvmPath>> =>
      defineContract({
        'smo/alphaChanged': scalar({
          description: 'the change of the two dual variables updated in the step, |da_i| + |da_j|',
        }),
        'solver/rho': derived<SvcState>({
          description: "libsvm's rho of the pair being solved",
          compute: (s) => s.live.rho,
        }),
      }),
    probes: {
      'model/support-vectors': probe({
        description:
          'the support vectors, dual coefficients, intercept and margins of the pair being solved (the whole model for two classes)',
        compute: (s: SvcState, _args, ctx: ModelProbeContext<SvcState, SvcHyper>) => {
          const pair = layoutOnce(ctx.data, ctx.hyper).pairs[s.current] as Layout['pairs'][number]
          const support: number[] = []
          const dualCoefficients: number[] = []
          pair.rows.forEach((row, t) => {
            const c = s.live.coef[t] ?? 0
            if (c !== 0) {
              support.push(row)
              dualCoefficients.push(c)
            }
          })
          return marginRecord({ support, dualCoefficients, intercept: -s.live.rho, margins: s.margins })
        },
      }),
    },
  }),
  {
    form: ['nu', 'c'],
    C: 'number',
    nu: 'number',
    kernel: 'any',
    gamma: 'any',
    degree: 'number',
    coef0: 'number',
    tol: 'number',
    selection: ['second-order', 'first-order'],
    maxIterations: 'number',
    probability: 'boolean',
    folds: 'number',
    classWeight: 'any',
    decisionShape: ['ovr', 'ovo'],
    loss: ['hinge', 'squaredHinge'],
    solver: 'any',
  },
)

/**
 * The nu form of {@link svc} (scikit-learn's `NuSVC`).
 *
 * @index estimator nu-support vector classification.
 * @example
 * ```ts
 * import { nuSvc } from 'omai-engine/svm'
 * nuSvc().fit({ x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] }).classes // => [0, 1]
 * ```
 */
export const nuSvc: EstimatorFactory<
  SvmEstimator<
    SvcHyper,
    SvcState,
    SvcParams,
    SvcVerbs,
    SvcFitChannels,
    SvcPredictChannels,
    SvcAnswers,
    SvmPath,
    SvmProbes<SvcState, SvcHyper>
  >
> = estimatorFactory(svc({ form: 'nu' }), {
  form: ['nu', 'c'],
  C: 'number',
  nu: 'number',
  kernel: 'any',
  gamma: 'any',
  degree: 'number',
  coef0: 'number',
  tol: 'number',
  selection: ['second-order', 'first-order'],
  maxIterations: 'number',
  probability: 'boolean',
  folds: 'number',
  classWeight: 'any',
  decisionShape: ['ovr', 'ovo'],
  loss: ['hinge', 'squaredHinge'],
  solver: 'any',
})
