/**
 * The low-rank fit behind LoRA's rank and scale choices: a target change of a weight matrix is fitted by the product of
 * two thin factors scaled by s, s B A, on half the squared Frobenius error, by gradient descent or Adam, from LoRA's start
 * (B zero and A random, so the change begins at nothing) or PiSSA's (the best rank-r approximation of the target, so it
 * begins at the floor). The Eckart-Young floor, half the sum of the squared singular values beyond the rank, is what no
 * rank-r product can go below, and the singular values of s B A at checkpoints show which directions of the target the
 * update has learnt, and how fast: the scale alpha / r makes learning slower as the rank grows, alpha / sqrt(r) does not.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import { eigvalsh, qr, svd } from '../numerics/linalg/index.ts'
import { adam, applyUpdates, globalNorm, sgd } from '../optim/index.ts'
import { foldIn, type Key, key as keyOf, uniform } from '../random/index.ts'
import {
  asTensor,
  flip,
  item,
  matmul,
  maximum,
  mul,
  primalOf,
  sign,
  sliceAxis,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'

const WHO = 'lowRankFit'

/** Options of {@link lowRankFit} and {@link lowRankFitAlgorithm}. */
export interface LowRankFitOptions {
  /** The rank r of the product. */
  readonly rank: number
  /** The scale s of the product: `'inverse'` is alpha / r (LoRA), `'inverse-sqrt'` is alpha / sqrt(r) (rank-stabilised). Default `'inverse'`. */
  readonly scale?: 'inverse' | 'inverse-sqrt'
  /** The alpha of the scale (default 1). */
  readonly alpha?: number
  /** Gradient descent or Adam (default `'adam'`). */
  readonly optimiser?: 'sgd' | 'adam'
  /** The step size (default 0.01). */
  readonly learningRate?: number
  /** The number of updates (default 200). */
  readonly steps?: number
  /**
   * The start: `'lora'` (default; B zero, A uniform on plus or minus 1 / sqrt(n)), `'pissa'` (the top r singular triples of
   * the target, split evenly between the two factors) or the factors themselves, `a` of shape `[r, n]` and `b` of shape `[m, r]`.
   */
  readonly init?: 'lora' | 'pissa' | { readonly a: TensorLike; readonly b: TensorLike }
  /** The steps between records of the singular values of the product (default 10; the last step is always recorded). */
  readonly every?: number
}

type Settings = Required<Omit<LowRankFitOptions, 'init'>> & { readonly init: NonNullable<LowRankFitOptions['init']> }

const DEFAULTS = {
  scale: 'inverse',
  alpha: 1,
  optimiser: 'adam',
  learningRate: 0.01,
  steps: 200,
  init: 'lora',
  every: 10,
} as const

/** The two factors that are trained. */
interface Factors {
  a: Value
  b: Value
}

/** The state of {@link lowRankFitAlgorithm}. */
export interface LowRankFitState {
  /** The factor A `[rank, n]`. */
  readonly a: Tensor
  /** The factor B `[m, rank]`. */
  readonly b: Tensor
  readonly optimiser: unknown
  /** The number of updates made. */
  readonly iteration: number
  /** Half the squared error of s B A, at the current factors. */
  readonly loss: number
  /** The norm of the gradient that made the last update. */
  readonly gradNorm: number
  /** The singular values of s B A, largest first, as of the last record. */
  readonly spectrum: Tensor
  /** The update at which the spectrum was recorded. */
  readonly recorded: number
}

/** What {@link lowRankFitAlgorithm} writes. */
export interface LowRankFitChannels {
  readonly loss: RealSteps
  readonly gap: RealSteps
  readonly gradNorm: RealSteps
  readonly spectrum: TensorSteps<'float64'>
}

/**
 * The channels of {@link lowRankFitAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { lowRankFitChannels } from 'omai-engine/nn'
 * Object.keys(lowRankFitChannels) // => ['loss', 'gap', 'gradNorm', 'spectrum']
 * ```
 */
export const lowRankFitChannels: ChannelTable<LowRankFitChannels> = {
  loss: stepChannels.real('half the squared error of the scaled product against the target', 'lower'),
  gap: stepChannels.real('the loss above the Eckart-Young floor, which no product of that rank can go below', 'lower'),
  gradNorm: stepChannels.real('the norm of the gradient behind the last update', 'lower'),
  spectrum: stepChannels.float64('the singular values of the scaled product, largest first', 'rank'),
}

function settle(o: LowRankFitOptions, target: Tensor): Settings {
  const s = { ...DEFAULTS, ...o } as Settings
  if (target.shape.length !== 2) throw new OmaiError('shape', `${WHO}: the target must be a matrix`)
  const [m, n] = target.shape as [number, number]
  if (!Number.isInteger(s.rank) || s.rank < 1 || s.rank > Math.min(m, n))
    throw new OmaiError('value', `${WHO}: the rank must be an integer from 1 to ${Math.min(m, n)}, got ${s.rank}`)
  if (!(s.alpha > 0)) throw new OmaiError('value', `${WHO}: alpha must be positive`)
  if (!(s.learningRate > 0)) throw new OmaiError('value', `${WHO}: learningRate must be positive`)
  if (!Number.isInteger(s.steps) || s.steps < 0)
    throw new OmaiError('value', `${WHO}: steps must be a non-negative integer`)
  if (!Number.isInteger(s.every) || s.every < 1)
    throw new OmaiError('value', `${WHO}: every must be a positive integer`)
  return s
}

/** What both the algorithm and the function need of a fit: the scale, the floor, the start, the loss and the update. */
function prepare(targetLike: TensorLike, options: LowRankFitOptions) {
  const target = asTensor(targetLike) as Tensor
  const o = settle(options, target)
  const [m, n] = target.shape as [number, number]
  const r = o.rank
  const scale = o.scale === 'inverse' ? o.alpha / r : o.alpha / Math.sqrt(r)
  const decomposition = svd(target)
  const spectrum = decomposition.s as Tensor
  const floor = 0.5 * (item(sum(square(sliceAxis(spectrum, 0, r, spectrum.shape[0] ?? r)))) as number)
  const loss = (f: Factors): Value => mul(sum(square(sub(mul(matmul(f.b, f.a), scale), target))), 0.5)

  const start = (key: Key): Factors => {
    if (typeof o.init !== 'string') {
      const a = asTensor(o.init.a) as Tensor
      const b = asTensor(o.init.b) as Tensor
      if (a.shape.join() !== [r, n].join() || b.shape.join() !== [m, r].join())
        throw new OmaiError('shape', `${WHO}: the start must have a of shape [${r}, ${n}] and b of shape [${m}, ${r}]`)
      return { a, b }
    }
    if (o.init === 'pissa') {
      // B = U_r diag(sqrt(sigma / |s|)) sign(s), A = diag(sqrt(sigma / |s|)) V_r^T, so that s B A is the best rank-r approximation.
      const root = sqrt(mul(sliceAxis(spectrum, 0, 0, r), 1 / Math.abs(scale)))
      return {
        a: mul(sliceAxis(decomposition.vh, 0, 0, r), transpose(stack([root], 0))),
        b: mul(mul(sliceAxis(decomposition.u, 1, 0, r), root), sign(scale)),
      }
    }
    const bound = 1 / Math.sqrt(n)
    return { a: uniform(foldIn(key, 0), [r, n], { low: -bound, high: bound }), b: zeros([m, r]) }
  }

  /** The singular values of s B A from the r by r core R_B R_A^T of the QR factors of B and A^T. */
  const spectrumOf = (f: Factors): Tensor => {
    const core = matmul(qr(f.b).r, transpose(qr(transpose(f.a)).r))
    const squares = eigvalsh(matmul(transpose(core), core))
    return mul(sqrt(maximum(flip(squares, 0), 0)), Math.abs(scale)) as Tensor
  }

  const optimiser =
    o.optimiser === 'adam' ? adam({ learningRate: o.learningRate }) : sgd({ learningRate: o.learningRate })
  const gradient = valueAndGrad(loss)

  /** One update: the new factors, the gradient's norm and the optimiser's state. */
  const update = (f: Factors, state: unknown) => {
    const { grad } = gradient(f)
    const move = optimiser.update(grad, state as never, f)
    return {
      factors: applyUpdates(f, move.updates) as Factors,
      state: move.state,
      gradNorm: item(primalOf(globalNorm(grad)) as Tensor) as number,
    }
  }

  return { o, target, scale, floor, spectrum, start, loss, spectrumOf, optimiser, update }
}

/**
 * The fit of a low-rank product to a target as a traced algorithm: a step is one update of the two factors, and records the
 * loss, its distance above the Eckart-Young floor, the gradient's norm and every `every` steps the singular values of the
 * product.
 *
 * @param target - The matrix `[m, n]` to approximate (a change of a weight).
 * @param options - The rank, the scale, the optimiser, the start and the steps.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a rank outside 1 to min(m, n) or settings out of range, `shape` unless the target is a matrix.
 * @concept low-rank-adaptation
 * @index algorithm Fit a scaled low-rank product to a matrix from LoRA or PiSSA, recording the loss and the spectrum.
 * @example
 * ```ts
 * import { lowRankFitAlgorithm } from 'omai-engine/nn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // The best rank-1 approximation of diag(2, 1) leaves half of 1 squared.
 * const algorithm = lowRankFitAlgorithm([[2, 0], [0, 1]], { rank: 1, init: 'pissa', steps: 3, alpha: 1 })
 * const run = runAlgorithm(algorithm, { maxSteps: 3 })
 * Math.round(run.state.loss * 1e6) / 1e6 // => 0.5
 * ```
 */
export function lowRankFitAlgorithm(
  target: TensorLike,
  options: LowRankFitOptions,
): Algorithm<LowRankFitState, keyof LowRankFitChannels> {
  const fit = prepare(target, options)
  const { o } = fit
  return {
    name: 'low-rank-fit',
    config: {
      rank: o.rank,
      scale: o.scale,
      alpha: o.alpha,
      optimiser: o.optimiser,
      learningRate: o.learningRate,
      steps: o.steps,
      init: typeof o.init === 'string' ? o.init : 'given',
      every: o.every,
    },
    schema: channels({
      metrics: {
        loss: { description: lowRankFitChannels.loss.description, direction: 'lower', quantity: 'objective' },
        gap: { description: lowRankFitChannels.gap.description, direction: 'lower' },
        gradNorm: {
          description: lowRankFitChannels.gradNorm.description,
          direction: 'lower',
          quantity: 'stationarity',
        },
      },
      tensors: { spectrum: { role: 'output', description: lowRankFitChannels.spectrum.description, shape: ['rank'] } },
    }),
    init: (key) => {
      const f = fit.start(key)
      return {
        a: f.a as Tensor,
        b: f.b as Tensor,
        optimiser: fit.optimiser.init(f),
        iteration: 0,
        loss: item(fit.loss(f) as Tensor) as number,
        gradNorm: Number.NaN,
        spectrum: fit.spectrumOf(f),
        recorded: 0,
      }
    },
    step: (state) => {
      const next = fit.update({ a: state.a, b: state.b }, state.optimiser)
      const t = state.iteration + 1
      const record = t % o.every === 0 || t === o.steps
      return {
        a: next.factors.a as Tensor,
        b: next.factors.b as Tensor,
        optimiser: next.state,
        iteration: t,
        loss: item(fit.loss(next.factors) as Tensor) as number,
        gradNorm: next.gradNorm,
        spectrum: record ? fit.spectrumOf(next.factors) : state.spectrum,
        recorded: record ? t : state.recorded,
      }
    },
    done: (state) => divergedIfNotFinite(state.loss) ?? (state.iteration >= o.steps ? 'completed' : undefined),
    reason: (state) => (state.iteration >= o.steps ? 'the steps are used up' : undefined),
    observe: (state) => ({
      metrics: {
        loss: state.loss,
        gap: state.loss - fit.floor,
        ...(state.iteration > 0 ? { gradNorm: state.gradNorm } : {}),
      },
      tensors:
        state.recorded === state.iteration ? { spectrum: { role: 'output' as const, value: state.spectrum } } : {},
    }),
    serialise: stateToJson,
    deserialise: (j) => stateFromJson(j) as LowRankFitState,
  }
}

/** A finished fit of {@link lowRankFit}. */
export interface LowRankFit {
  /** The loss before the first update and after each, `[steps + 1]`. */
  readonly losses: Tensor
  /** The singular values of the product, largest first, at the steps that are a multiple of `every` and at the last. */
  readonly checkpoints: readonly { readonly step: number; readonly spectrum: Tensor }[]
  /** The Eckart-Young floor: half the sum of the squared singular values of the target beyond the rank. */
  readonly floor: number
  /** The scale s of the product. */
  readonly scale: number
  /** The singular values of the target, largest first. */
  readonly targetSpectrum: Tensor
  /** The factors at the end: A `[rank, n]` and B `[m, rank]`. */
  readonly factors: { readonly a: Tensor; readonly b: Tensor }
}

/**
 * Fit s B A to a target matrix and keep the whole history: the loss at every step, the singular values of the product at
 * checkpoints, the floor and the scale. The same updates as {@link lowRankFitAlgorithm}, without the tape.
 *
 * @param target - The matrix `[m, n]` to approximate.
 * @param options - The rank, scale, optimiser, start and steps.
 * @param key - The key of LoRA's random factor (default key 0).
 * @returns The fit.
 * @throws OmaiError with code `value` for a rank outside 1 to min(m, n) or settings out of range, `shape` unless the target is a matrix.
 * @concept low-rank-adaptation
 * @index function Fit a scaled low-rank product to a matrix, with the loss history, floor and spectra.
 * @example
 * ```ts
 * import { lowRankFit } from 'omai-engine/nn'
 * import { toFlat } from 'omai-engine/tensor'
 * // PiSSA starts at the best rank-1 approximation of diag(3, 2, 1), so its loss is the floor from the first step.
 * const fit = lowRankFit([[3, 0, 0], [0, 2, 0], [0, 0, 1]], { rank: 1, init: 'pissa', steps: 2, alpha: 1 })
 * fit.floor // => 2.5
 * toFlat(fit.losses).map((v) => Math.round(v * 1e6) / 1e6) // => [2.5, 2.5, 2.5]
 * ```
 */
export function lowRankFit(target: TensorLike, options: LowRankFitOptions, key: Key = keyOf(0)): LowRankFit {
  const fit = prepare(target, options)
  const { o } = fit
  let f = fit.start(key)
  let state = fit.optimiser.init(f)
  const losses: number[] = [item(fit.loss(f) as Tensor) as number]
  const checkpoints: { step: number; spectrum: Tensor }[] = [{ step: 0, spectrum: fit.spectrumOf(f) }]
  for (let t = 1; t <= o.steps; t++) {
    const next = fit.update(f, state)
    f = next.factors
    state = next.state
    losses.push(item(fit.loss(f) as Tensor) as number)
    if (t % o.every === 0 || t === o.steps) checkpoints.push({ step: t, spectrum: fit.spectrumOf(f) })
  }
  return {
    losses: tensor(losses) as Tensor,
    checkpoints,
    floor: fit.floor,
    scale: fit.scale,
    targetSpectrum: fit.spectrum,
    factors: { a: f.a as Tensor, b: f.b as Tensor },
  }
}
