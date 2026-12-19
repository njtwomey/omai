/**
 * Training callbacks in the spirit of PyTorch Lightning's hooks: loggers of gradient norms, parameter norms, full
 * tensors, learning rates and tapped activations into the run's trace, plus early stopping, best-checkpoint keeping and
 * reducing the learning rate on a plateau.
 */

import type { TabularData } from '../../data/index.ts'
import { item, norm, type Tensor, toFlat, treePaths, type Value } from '../../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  type MetricChannel,
  type RealSteps,
  type RunHandle,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorChannel,
  type TensorRole,
  valueTypes,
} from '../../trace/index.ts'
import type { Params } from '../module/module.ts'

/** One number per parameter (or tap) at each step, by name. */
export type NormSteps = Stepped<readonly Readonly<Record<string, number>>[]>

/** One tensor per parameter (or tap) at each step, by name. */
export type LeafSteps = Stepped<readonly Readonly<Record<string, Tensor<'float64'>>>[]>

/** What {@link gradNormLogger} writes. */
export interface GradNormChannels {
  readonly 'gradNorm/*': NormSteps
}

/** What {@link paramNormLogger} writes. */
export interface ParamNormChannels {
  readonly 'paramNorm/total': RealSteps
  readonly 'paramNorm/*': NormSteps
}

/** What {@link updateLogger} writes. */
export interface UpdateChannels {
  readonly 'updateNorm/total': RealSteps
  readonly 'updateNorm/*': NormSteps
  readonly 'updateRatio/*': NormSteps
  readonly clipped: CountSteps
}

/** What {@link valueLogger} writes. */
export interface ValueChannels {
  readonly 'grad/*': LeafSteps
  readonly 'param/*': LeafSteps
}

/** What {@link learningRateMonitor} writes. */
export interface LearningRateChannels {
  readonly lr: RealSteps
}

/** What {@link reduceLROnPlateau} writes. */
export interface PlateauChannels {
  readonly lr_scale: RealSteps
}

/** What {@link activationLogger} writes: the tensors, and their norms and fractions of zeros when asked for. */
export interface ActivationChannels {
  readonly 'activation/*': LeafSteps
  readonly 'activation_norm/*': NormSteps
  readonly 'activation_zeros/*': NormSteps
}

const numbers = (description: string) => stepChannel(description, valueTypes.map(valueTypes.real()))
const leaves = (description: string) => stepChannel(description, valueTypes.map(valueTypes.float64(['...'])))

/**
 * The paths the logging callbacks write, which have a computed part (a parameter's path in the network, a tap's name),
 * hence template literals: the norms (`gradNorm/<parameter>`, `paramNorm/<parameter>`, `paramNorm/total`; the global
 * gradient norm is `fit`’s own `gradNorm`), the size of the updates (`updateNorm/...`, `updateRatio/<parameter>`,
 * `clipped`), the full tensors (`grad/<parameter>`, `param/<parameter>`), the learning rate (`lr`, and `lr_scale` when
 * a plateau rule lowers it) and the tapped activations (`activation/<name>`,
 * `activation_norm/<name>`, `activation_zeros/<name>`), and the probes of `probes.ts` (`rowLoss`,
 * `gradNoise/variance`, `gradNoise/signal`, `sharpness`).
 *
 * @example
 * ```ts
 * import type { CallbackPath } from 'omai-engine/nn'
 * const path: CallbackPath = 'gradNorm/layers/0/weight'
 * path // => 'gradNorm/layers/0/weight'
 * ```
 */
export type CallbackPath =
  | `gradNorm/${string}`
  | `paramNorm/${string}`
  | `grad/${string}`
  | `param/${string}`
  | 'lr'
  | 'lr_scale'
  | `activation/${string}`
  | `activation_norm/${string}`
  | `activation_zeros/${string}`
  | 'updateNorm/total'
  | `updateNorm/${string}`
  | `updateRatio/${string}`
  | 'clipped'
  | 'rowLoss'
  | 'gradNoise/variance'
  | 'gradNoise/signal'
  | 'sharpness'

/**
 * What a training hook sees (the ideas of PyTorch Lightning's hooks, without its machinery): where training is, the
 * current parameters, and ways to log into the run's trace and to stop. The parameter is the type of the paths a
 * callback logs (`string`: any; the library's callbacks declare theirs, see {@link CallbackPath}).
 */
export interface TrainingHookContext<K extends string = string> {
  /** Optimiser updates applied so far. */
  readonly step: number
  readonly epoch: number
  /** The index of the minibatch within the epoch. */
  readonly batch: number
  readonly params: Params
  /** The rows the run is fitted to. */
  readonly data: TabularData
  /**
   * The run's own data loss (its `loss` or `objective`, without the penalty) on `rows` at `params`, the model in
   * evaluation mode with the buffers of this point of the run. It can be differentiated in `params`.
   */
  lossAt(params: Params, rows: TabularData): Value
  /** Log a scalar into the run's trace at this step (Lightning's self.log); recorded when the policy selects it. */
  log(name: K, value: number): void
  /** Log a tensor (by role) into the trace, recorded when the policy selects the name and role. */
  logTensor(name: K, role: TensorRole, value: Value): void
  /** Stop training after this hook (the run ends with status `stopped`). */
  stop(reason: string): void
  /** The factor every update is multiplied by (1 unless lowered). */
  readonly lrScale: number
  /** Set the update factor from this step on (learning-rate reduction, warm restarts by hand). */
  setLearningRateScale(scale: number): void
  /** The underlying run, for anything else (messages, child runs). */
  readonly run: RunHandle
}

/**
 * The channels a callback writes, declared with the run's own.
 *
 * @example
 * ```ts
 * import type { CallbackChannels } from 'omai-engine/nn'
 * const channels: CallbackChannels = { metrics: { lr: { description: 'learning rate' } } }
 * Object.keys(channels.metrics ?? {}) // => ['lr']
 * ```
 */
export interface CallbackChannels {
  readonly metrics?: Readonly<Record<string, MetricChannel>>
  readonly tensors?: Readonly<Record<string, TensorChannel>>
}

/**
 * A training callback: any subset of the hooks, called by `fit` in Lightning's order. Callbacks may keep their own state
 * (early stopping's patience counter, the best checkpoint). `V` is what each name it writes is read as, when it has a
 * table of them.
 *
 * @concept training-callbacks
 */
export interface Callback<K extends string = string, V = unknown> {
  readonly name: string
  /** The types of what it writes, one name per path or per family (`grad_norm/*`), for {@link fitChannels}. */
  readonly channels?: ChannelTable<V>
  /** Ask the loop to tap activations in the forward pass (delivered to `onBatchEnd`). */
  readonly tapsActivations?: boolean
  /** What the callback writes for a network of these parameters and tap names, for the run's schema. */
  declares?(model: { readonly params: Params; readonly taps: readonly string[] }): CallbackChannels
  onTrainStart?(ctx: TrainingHookContext<K>): void
  onEpochStart?(ctx: TrainingHookContext<K>): void
  onBatchStart?(ctx: TrainingHookContext<K>): void
  /** After the loss has been differentiated: the gradients by parameter path's tree. */
  onAfterBackward?(ctx: TrainingHookContext<K> & { readonly loss: number; readonly grads: Params }): void
  /**
   * Just before the updates are applied (after any clipping by the optimiser chain). `clipped`, given when the run
   * clips gradients (`clipNorm`), says whether this update's gradient was clipped.
   */
  onBeforeOptimizerStep?(
    ctx: TrainingHookContext<K> & { readonly grads: Params; readonly updates: Params; readonly clipped?: boolean },
  ): void
  /** After the update, with the loss and the activations tapped in the forward pass (when a callback asked). */
  onBatchEnd?(
    ctx: TrainingHookContext<K> & { readonly loss: number; readonly activations: ReadonlyMap<string, Value> },
  ): void
  onEpochEnd?(ctx: TrainingHookContext<K> & { readonly meanLoss: number }): void
  /** After validation, with every validation metric (always `valLoss`). */
  onValidationEnd?(ctx: TrainingHookContext<K> & { readonly metrics: Readonly<Record<string, number>> }): void
  /**
   * Whether what it does to the training depends on the validation rows (an early stop, a plateau schedule or a best
   * checkpoint that monitors a validation metric): a fit whose validation rows are held out to watch only refuses it.
   */
  readonly readsValidation?: boolean
  onTrainEnd?(ctx: TrainingHookContext<K> & { readonly status: 'completed' | 'stopped' }): void
}

/** The L2 norm of a value, as a number. */
const l2 = (v: Value): number => item(norm(v))

/** One channel for the whole and, when `each`, one per name under a prefix. */
const perName = (prefix: string, names: readonly string[], what: string, each: boolean): CallbackChannels => ({
  metrics: Object.fromEntries(
    [...(each ? names : []), 'total'].map((n) => [`${prefix}/${n}`, { description: `${what}: ${n}` }]),
  ),
})

/** Options of the logging callbacks. */
export interface LoggerOptions {
  /** Log every this many steps (default 1). */
  readonly every?: number
  /** Also log one entry per parameter tensor (default true). */
  readonly perParameter?: boolean
  /** Which parameters get their own entry, by path (default all); a total still counts every one. */
  readonly filter?: (name: string) => boolean
}

/**
 * Log the gradient norm of each parameter after each backward pass, `gradNorm/<path>` (as Lightning's `grad_norm`
 * utility). The global norm is `fit`'s own `gradNorm`. When the run's policy records the `grad` role, `fit` writes
 * the same paths itself and the callback adds nothing.
 *
 * @param options - How often to log, and which parameters.
 * @returns The callback.
 * @concept training-callbacks
 * @example
 * ```ts
 * import { gradNormLogger } from 'omai-engine/nn'
 * gradNormLogger().name // => 'gradNormLogger'
 * ```
 */
export function gradNormLogger(
  options: Pick<LoggerOptions, 'every' | 'filter'> = {},
): Callback<`gradNorm/${string}`, GradNormChannels> {
  const every = options.every ?? 1
  const shown = options.filter ?? (() => true)
  return {
    name: 'gradNormLogger',
    channels: { 'gradNorm/*': numbers('the gradient norm of each parameter') },
    declares: (m) => ({
      metrics: Object.fromEntries(
        Object.keys(treePaths(m.params))
          .filter(shown)
          .map((n) => [`gradNorm/${n}`, { description: `gradient norm of the parameter ${n}`, direction: 'lower' }]),
      ),
    }),
    onAfterBackward: (ctx) => {
      if (ctx.step % every !== 0) return
      for (const [path, g] of Object.entries(treePaths(ctx.grads))) if (shown(path)) ctx.log(`gradNorm/${path}`, l2(g))
    },
  }
}

/**
 * Log parameter norms after each step: `paramNorm/total` and `paramNorm/<path>`.
 *
 * @param options - Frequency and whether to log per parameter.
 * @returns The callback.
 * @example
 * ```ts
 * import { paramNormLogger } from 'omai-engine/nn'
 * paramNormLogger({ every: 10 }).name // => 'paramNormLogger'
 * ```
 */
export function paramNormLogger(options: LoggerOptions = {}): Callback<`paramNorm/${string}`, ParamNormChannels> {
  const every = options.every ?? 1
  const shown = options.filter ?? (() => true)
  return {
    name: 'paramNormLogger',
    channels: {
      'paramNorm/total': stepChannels.real('the global parameter norm'),
      'paramNorm/*': numbers('the norm of each parameter, and of all'),
    },
    declares: (m) =>
      perName(
        'paramNorm',
        Object.keys(treePaths(m.params)).filter(shown),
        'parameter norm',
        options.perParameter ?? true,
      ),
    onBatchEnd: (ctx) => {
      if (ctx.step % every !== 0) return
      let total = 0
      for (const [path, p] of Object.entries(treePaths(ctx.params))) {
        const n = l2(p)
        total += n * n
        if ((options.perParameter ?? true) && shown(path)) ctx.log(`paramNorm/${path}`, n)
      }
      ctx.log('paramNorm/total', Math.sqrt(total))
    },
  }
}

/**
 * Log the size of each update, after the optimiser chain: `updateNorm/<path>` and `updateRatio/<path>` (the norm of the
 * update over the norm of the parameter it changes, which a healthy run keeps small: about 1e-3 as a rule of thumb),
 * `updateNorm/total` and, when the run clips gradients (`clipNorm`), `clipped` (1 when this update's gradient was
 * clipped, else 0).
 *
 * @param options - Frequency and whether to log per parameter.
 * @returns The callback.
 * @concept training-callbacks
 * @index function A training callback logging update norms, update ratios and clipping.
 * @example
 * ```ts
 * import { updateLogger } from 'omai-engine/nn'
 * updateLogger().name // => 'updateLogger'
 * ```
 */
export function updateLogger(
  options: LoggerOptions = {},
): Callback<'updateNorm/total' | `updateNorm/${string}` | `updateRatio/${string}` | 'clipped', UpdateChannels> {
  const every = options.every ?? 1
  const each = options.perParameter ?? true
  const shown = options.filter ?? (() => true)
  return {
    name: 'updateLogger',
    channels: {
      'updateNorm/total': stepChannels.real('the global update norm'),
      'updateNorm/*': numbers('the update norm of each parameter, and of all'),
      'updateRatio/*': numbers('update norm over parameter norm'),
      clipped: stepChannels.integer('whether the gradient of this update was clipped'),
    },
    declares: (m) => {
      const names = Object.keys(treePaths(m.params)).filter(shown)
      return {
        metrics: {
          ...perName('updateNorm', names, 'update norm', each).metrics,
          ...(each
            ? Object.fromEntries(
                names.map((n) => [`updateRatio/${n}`, { description: `update norm over parameter norm: ${n}` }]),
              )
            : {}),
          clipped: { description: 'whether the gradient of this update was clipped' },
        },
      }
    },
    onBeforeOptimizerStep: (ctx) => {
      if (ctx.step % every !== 0) return
      const params = treePaths(ctx.params)
      let total = 0
      for (const [path, u] of Object.entries(treePaths(ctx.updates))) {
        const n = l2(u)
        total += n * n
        if (!each || !shown(path)) continue
        ctx.log(`updateNorm/${path}`, n)
        const size = l2(params[path] as Value)
        if (size > 0) ctx.log(`updateRatio/${path}`, n / size)
      }
      ctx.log('updateNorm/total', Math.sqrt(total))
      if (ctx.clipped !== undefined) ctx.log('clipped', ctx.clipped ? 1 : 0)
    },
  }
}

/**
 * Log the gradient and parameter tensors themselves (roles `grad` and `param`, under `grad/<path>` and `param/<path>`),
 * recorded in full or as summaries according to the run's policy.
 *
 * @param options - Frequency.
 * @returns The callback.
 * @example
 * ```ts
 * import { valueLogger } from 'omai-engine/nn'
 * valueLogger().name // => 'valueLogger'
 * ```
 */
export function valueLogger(
  options: { readonly every?: number } = {},
): Callback<`grad/${string}` | `param/${string}`, ValueChannels> {
  const every = options.every ?? 1
  return {
    name: 'valueLogger',
    channels: { 'grad/*': leaves('each gradient'), 'param/*': leaves('each parameter') },
    declares: (m) => ({
      tensors: Object.fromEntries(
        Object.keys(treePaths(m.params)).flatMap((n): [string, TensorChannel][] => [
          [`grad/${n}`, { role: 'grad', description: `the gradient of ${n}` }],
          [`param/${n}`, { role: 'param', description: `the parameter ${n}` }],
        ]),
      ),
    }),
    onAfterBackward: (ctx) => {
      if (ctx.step % every !== 0) return
      for (const [path, g] of Object.entries(treePaths(ctx.grads))) ctx.logTensor(`grad/${path}`, 'grad', g)
      for (const [path, p] of Object.entries(treePaths(ctx.params))) ctx.logTensor(`param/${path}`, 'param', p)
    },
  }
}

/**
 * Log the learning rate each step (Lightning's LearningRateMonitor), from the same schedule the optimiser uses.
 *
 * @param learningRate - A constant or the schedule (a function of the step).
 * @returns The callback.
 * @example
 * ```ts
 * import { learningRateMonitor } from 'omai-engine/nn'
 * learningRateMonitor((t) => 0.1 / (1 + t)).name // => 'learningRateMonitor'
 * ```
 */
export function learningRateMonitor(
  learningRate: number | ((step: number) => number),
): Callback<'lr', LearningRateChannels> {
  return {
    name: 'learningRateMonitor',
    channels: { lr: stepChannels.real('learning rate') },
    declares: () => ({ metrics: { lr: { description: 'learning rate' } } }),
    onBatchStart: (ctx) => ctx.log('lr', typeof learningRate === 'number' ? learningRate : learningRate(ctx.step)),
  }
}

/** Options of {@link earlyStopping}. */
export interface EarlyStoppingOptions {
  /** The quantity to watch: `valLoss` (needs validation data), `loss` (the epoch's mean training loss) or a metric. */
  readonly monitor?: string
  /** Epochs without improvement before stopping (default 3). */
  readonly patience?: number
  /** The least change that counts as an improvement (default 0). */
  readonly minDelta?: number
  /** Whether smaller (`min`, default) or larger values are better. */
  readonly mode?: 'min' | 'max'
}

/**
 * Stop when the monitored quantity has not improved for `patience` epochs (Lightning's EarlyStopping). Checked after
 * validation for validation metrics and at the end of each epoch for `loss`.
 *
 * @param options - Monitor, patience, minimum delta and mode.
 * @returns The callback, with its best value so far.
 * @concept training-callbacks
 * @example
 * ```ts
 * import { earlyStopping } from 'omai-engine/nn'
 * earlyStopping({ patience: 5 }).name // => 'earlyStopping'
 * ;[earlyStopping().readsValidation, earlyStopping({ monitor: 'loss' }).readsValidation] // => [true, false]
 * ```
 */
export function earlyStopping(options: EarlyStoppingOptions = {}): Callback<never> & { readonly best: () => number } {
  const monitor = options.monitor ?? 'valLoss'
  const patience = options.patience ?? 3
  const delta = options.minDelta ?? 0
  const sign = options.mode === 'max' ? -1 : 1
  let best = Number.POSITIVE_INFINITY
  let wait = 0
  const check = (ctx: TrainingHookContext<never>, value: number | undefined): void => {
    if (value === undefined) return
    if (sign * value < best - delta) {
      best = sign * value
      wait = 0
      return
    }
    wait += 1
    if (wait >= patience) ctx.stop(`earlyStopping: ${monitor} did not improve for ${patience} epochs`)
  }
  return {
    name: 'earlyStopping',
    readsValidation: monitor !== 'loss',
    best: () => sign * best,
    onValidationEnd: (ctx) => {
      if (monitor !== 'loss') check(ctx, ctx.metrics[monitor])
    },
    onEpochEnd: (ctx) => {
      if (monitor === 'loss') check(ctx, ctx.meanLoss)
    },
  }
}

/**
 * Keep the parameters with the best monitored value (Lightning's ModelCheckpoint with save_top_k = 1, in memory).
 *
 * @param options - The quantity to monitor (default `valLoss`; `loss` is the epoch's mean training loss) and mode.
 * @returns The callback, with `best()` returning the best value and its parameters.
 * @example
 * ```ts
 * import { bestCheckpoint } from 'omai-engine/nn'
 * bestCheckpoint().best().params // => undefined
 * ```
 */
export function bestCheckpoint(
  options: { readonly monitor?: string; readonly mode?: 'min' | 'max' } = {},
): Callback<never> & {
  readonly best: () => { readonly value: number; readonly params: Params | undefined; readonly epoch: number }
} {
  const monitor = options.monitor ?? 'valLoss'
  const sign = options.mode === 'max' ? -1 : 1
  let value = Number.POSITIVE_INFINITY
  let params: Params | undefined
  let epoch = -1
  const offer = (ctx: TrainingHookContext<never>, v: number | undefined): void => {
    if (v === undefined || !(sign * v < value)) return
    value = sign * v
    params = ctx.params
    epoch = ctx.epoch
  }
  return {
    name: 'bestCheckpoint',
    readsValidation: monitor !== 'loss',
    best: () => ({ value: sign * value, params, epoch }),
    onValidationEnd: (ctx) => {
      if (monitor !== 'loss') offer(ctx, ctx.metrics[monitor])
    },
    onEpochEnd: (ctx) => {
      if (monitor === 'loss') offer(ctx, ctx.meanLoss)
    },
  }
}

/** Options of {@link reduceLROnPlateau}. */
export interface PlateauOptions {
  /** The quantity to watch (default `valLoss`; `loss` is the epoch's mean training loss). */
  readonly monitor?: string
  readonly mode?: 'min' | 'max'
  /** Multiply the learning rate by this on a plateau (default 0.1). */
  readonly factor?: number
  /** Epochs without improvement before reducing (default 10). */
  readonly patience?: number
  /** The least relative change that counts as an improvement (default 1e-4, PyTorch's 'rel' threshold). */
  readonly threshold?: number
  /** Epochs to wait after a reduction before counting again (default 0). */
  readonly cooldown?: number
  /** The smallest scale (default 0). */
  readonly minScale?: number
}

/**
 * Reduce the learning rate when a metric stops improving (torch.optim.lr_scheduler.ReduceLROnPlateau): after
 * `patience` epochs without a relative improvement of `threshold`, the update scale is multiplied by `factor` and
 * logged as `lr_scale`.
 *
 * @param options - Monitor, mode, factor, patience, threshold, cooldown and minimum scale.
 * @returns The callback, with the current scale.
 * @concept training-callbacks
 * @example
 * ```ts
 * import { reduceLROnPlateau } from 'omai-engine/nn'
 * reduceLROnPlateau({ patience: 2 }).scale() // => 1
 * ```
 */
export function reduceLROnPlateau(
  options: PlateauOptions = {},
): Callback<'lr_scale', PlateauChannels> & { readonly scale: () => number } {
  const monitor = options.monitor ?? 'valLoss'
  const sign = options.mode === 'max' ? -1 : 1
  const factor = options.factor ?? 0.1
  const patience = options.patience ?? 10
  const threshold = options.threshold ?? 1e-4
  const cooldown = options.cooldown ?? 0
  const minScale = options.minScale ?? 0
  let best = Number.POSITIVE_INFINITY
  let bad = 0
  let cooling = 0
  let scale = 1
  const check = (ctx: TrainingHookContext<'lr_scale'>, value: number | undefined): void => {
    if (value === undefined) return
    const v = sign * value
    // PyTorch's 'rel' mode: improvement means v < best (1 - threshold) for positive best.
    if (v < best - Math.abs(best) * threshold) {
      best = v
      bad = 0
    } else bad += 1
    if (cooling > 0) {
      cooling -= 1
      bad = 0
    }
    if (bad > patience) {
      const next = Math.max(scale * factor, minScale)
      if (next < scale) {
        scale = next
        ctx.setLearningRateScale(scale)
        ctx.log('lr_scale', scale)
      }
      cooling = cooldown
      bad = 0
    }
  }
  return {
    name: 'reduceLROnPlateau',
    readsValidation: monitor !== 'loss',
    channels: { lr_scale: stepChannels.real('the factor on the learning rate after a reduction') },
    declares: () => ({ metrics: { lr_scale: { description: 'the factor on the learning rate after a reduction' } } }),
    scale: () => scale,
    onValidationEnd: (ctx) => {
      if (monitor !== 'loss') check(ctx, ctx.metrics[monitor])
    },
    onEpochEnd: (ctx) => {
      if (monitor === 'loss') check(ctx, ctx.meanLoss)
    },
  }
}

/**
 * Log activations tapped in the forward pass (`tap(ctx, name, value)` inside modules: attention weights, hidden
 * states, and the output of every layer under `<path>.output`) as tensors with role `activation` under
 * `activation/<name>`, recorded in full or as summaries by the run's policy, and optionally their norms and their share
 * of exact zeros (the dead units of a ReLU) as metrics.
 *
 * @param options - Frequency, a name filter, whether to log norms and zero shares, whether to log the tensors
 *   themselves (default true), and `label`, the name each tap is recorded under (default its own).
 * @returns The callback.
 * @concept training-callbacks
 * @example
 * ```ts
 * import { activationLogger } from 'omai-engine/nn'
 * activationLogger().tapsActivations // => true
 * ```
 */
export function activationLogger(
  options: {
    readonly every?: number
    readonly filter?: (name: string) => boolean
    readonly norms?: boolean
    readonly zeros?: boolean
    readonly tensors?: boolean
    readonly label?: (name: string) => string
  } = {},
): Callback<`activation/${string}` | `activation_norm/${string}` | `activation_zeros/${string}`, ActivationChannels> {
  const every = options.every ?? 1
  const shown = (name: string): boolean => options.filter === undefined || options.filter(name)
  const label = options.label ?? ((name: string): string => name)
  const tensors = options.tensors ?? true
  return {
    name: 'activationLogger',
    channels: {
      'activation/*': leaves('each tapped activation'),
      'activation_norm/*': numbers('the norm of each tapped activation'),
      'activation_zeros/*': numbers('the fraction of zeros in each tapped activation'),
    },
    tapsActivations: true,
    declares: (m) => {
      const names = m.taps.filter(shown).map(label)
      const each = (prefix: string, what: string): [string, MetricChannel][] =>
        names.map((n) => [`${prefix}/${n}`, { description: `${what}: ${n}` }])
      return {
        metrics: Object.fromEntries([
          ...(options.norms === true ? each('activation_norm', 'norm of the activations') : []),
          ...(options.zeros === true ? each('activation_zeros', 'share of activations that are zero') : []),
        ]),
        tensors: Object.fromEntries(
          (tensors ? names : []).map((n) => [
            `activation/${n}`,
            { role: 'activation' as const, description: `activations: ${n}` },
          ]),
        ),
      }
    },
    onBatchEnd: (ctx) => {
      if ((ctx.step - 1) % every !== 0) return
      for (const [tapped, value] of ctx.activations) {
        if (!shown(tapped)) continue
        const name = label(tapped)
        if (tensors) ctx.logTensor(`activation/${name}`, 'activation', value)
        if (options.norms === true) ctx.log(`activation_norm/${name}`, l2(value))
        if (options.zeros === true) {
          const flat = toFlat(value)
          ctx.log(`activation_zeros/${name}`, flat.length === 0 ? 0 : flat.filter((v) => v === 0).length / flat.length)
        }
      }
    },
  }
}
