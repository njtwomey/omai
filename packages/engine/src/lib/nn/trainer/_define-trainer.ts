/**
 * The loop of the trainer base: an estimator whose fit is minibatch training of a module from `nn`, run as a session.
 * It has no channels, so it is not public and its value is not an `Estimator`: `observableTrainer` is the base a
 * particular is made with. The types of the base are in `trainer.ts`.
 */

import { type Json, OmaiError } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import { rowCount, type TabularData, take } from '../../data/index.ts'
import { fittedSession, type IterativeSessionOptions } from '../../estimator/bases/iterative.ts'
import { kindProbes } from '../../estimator/bases/kinds.ts'
import { chosenOnly, fitLogs, innerRuns } from '../../estimator/bases/observed.ts'
import { type PassedSessionOptions, passedSessionOptions } from '../../estimator/bases/session-verbs.ts'
import type { FitOptions, Fitted, FittedFacts, LearnData, Verbs } from '../../estimator/estimator.ts'
import { withInputRows } from '../../estimator/explained.ts'
import { estimatorOptions } from '../../estimator/options.ts'
import type { Exposition } from '../../exposition/index.ts'
import { type LearningRate, schedules } from '../../optim/index.ts'
import { foldIn, type Key, key as makeKey, permutation } from '../../random/index.ts'
import { type DictSpace, dict, type SpaceValue } from '../../space/index.ts'
import { asTensor, type Tensor, treePaths, type Value, zeros } from '../../tensor/index.ts'
import {
  type Algorithm,
  type Config,
  type Contract,
  dataCard,
  defineMethod,
  derived,
  event,
  Log,
  type Method,
  type Run,
  type RunHandle,
  type Session,
  type StepContext,
  type Subscription,
  scalar,
  session,
  stateFromJson,
  stateToJson,
  tensor,
  withBuildKey,
} from '../../trace/index.ts'
import type { Module, Params } from '../module/module.ts'
import { fitAlgorithm } from '../training/fit.ts'
import type { TrainState } from '../training/state.ts'
import {
  curveLogs,
  curvesOf,
  defaultMetrics,
  evaluate,
  hasOutput,
  type Metrics,
  networkVerbs,
  ownParams,
  recordLayers,
} from './_trainer.ts'
import { type Layer, layersOf } from './layers.ts'
import { checkTrainerFeatures, heldOutRows, trainerClasses, trainerRows } from './rows.ts'
import type {
  LearnStream,
  TrainerEstimator,
  TrainerFitted,
  TrainerParams,
  TrainerParticular,
  TrainerPath,
  TrainerSession,
  TrainerSettings,
} from './trainer.ts'

/** An estimator on the training loop without its observable surface. */
export type BareTrainerEstimator<H extends object, K extends string = string> = Omit<
  TrainerEstimator<H, K>,
  'channels' | 'withObservables' | 'with'
> & { with(changes: Partial<H>): BareTrainerEstimator<H, K> }

const isStream = (s: LearnData | LearnStream): s is LearnStream => 'draw' in s
const EMPTY_RUN: Run = { schema: 'omai.run/1', events: [] }

/** Everything the loop needs for one (data, hyperparameters, key), built once. */
interface Built {
  readonly model: Module
  readonly algorithm: Algorithm<TrainState, TrainerPath>
  readonly validation: TabularData | undefined
  readonly loss: (prediction: Value, target: Value) => Value
  readonly metrics: Metrics
  readonly layers: readonly Layer[]
  readonly probe: Tensor
}

/** The plan of a run, which depends on the settings and the number of rows but not on the key. */
interface Plan {
  readonly settings: TrainerSettings
  readonly batch: number
  readonly perEpoch: number
  readonly total: number
  /** Session steps: `total` minibatches, or epochs. */
  readonly steps: number
}

/**
 * The step context the training loop is given when observers watch it: what it writes under their families goes through
 * the session's log, so that it is checked, scheduled and numbered as the base's own paths are. The loop numbers what
 * its callbacks write by the step it is at after the update; the session numbers a step's record by the step itself.
 * A session step of several minibatches (an epoch) takes what was written at each: `flush` logs, once under each name,
 * the mean over the minibatches, as the loss of such a step is.
 */
function observing(
  ctx: StepContext<TrainerPath>,
  families: readonly string[],
  keep: (name: string) => boolean,
): { readonly ctx: StepContext<TrainerPath>; readonly flush: () => void } {
  const seen = new Map<string, { sum: number; count: number }>()
  const run: RunHandle = {
    ...ctx.run,
    metric: (step, name, value) => {
      if (!families.some((family) => name.startsWith(family))) ctx.run.metric(step, name, value)
      else if (keep(name) && ctx.wants(name as TrainerPath)) {
        const so = seen.get(name) ?? { sum: 0, count: 0 }
        seen.set(name, { sum: so.sum + value, count: so.count + 1 })
      }
    },
  }
  return {
    ctx: { ...ctx, run },
    flush: () => {
      for (const [name, { sum, count }] of seen) ctx.log(name as TrainerPath, sum / count)
      seen.clear()
    },
  }
}

/**
 * An estimator over the trainer base, without the observable surface.
 *
 * @param p - The particular.
 * @param hyper - Its hyperparameters (default the particular's defaults).
 * @returns The estimator, with `method` and `session` beside `fit`.
 */
export function defineTrainer<H extends object, K extends string = string>(
  p: TrainerParticular<H, K>,
  hyper: H = p.defaults,
): BareTrainerEstimator<H, K> {
  const space: DictSpace = p.hyperSpace?.(hyper) ?? dict({})
  const knobs = Object.keys(space.spaces)
  const hyperOf = (c: Config): H => ({ ...hyper, ...c }) as H
  const configOf = (h: H): Config =>
    Object.fromEntries(knobs.map((k) => [k, (h as Record<string, unknown>)[k] as SpaceValue])) as Config
  const planOf = (data: LearnData, h: H): Plan => {
    const settings = p.settings(h, data)
    const src = p.source?.(data, h) ?? data
    const stream = isStream(src)
    if (stream && (settings.steps === undefined || settings.batchSize === undefined))
      throw new OmaiError('value', `${p.name}: a stream needs settings.steps and settings.batchSize`)
    const n = stream ? (settings.steps ?? 1) * (settings.batchSize ?? 1) : (asTensor(src.x).shape[0] ?? 0)
    const rows = stream || p.validation !== undefined ? n : n - heldOutRows(n, settings.validationFraction)
    const batch = Math.min(settings.batchSize ?? rows, rows)
    const perEpoch = Math.ceil(rows / batch)
    if (settings.phases !== undefined) {
      const total = settings.phases.reduce(
        (sum, phase) => sum + ('lbfgs' in phase ? phase.steps : (phase.steps ?? (phase.epochs ?? 1) * perEpoch)),
        0,
      )
      return { settings, batch, perEpoch, total, steps: total }
    }
    const total = settings.steps ?? (settings.epochs ?? 1) * perEpoch
    return { settings, batch, perEpoch, total, steps: settings.unit === 'epoch' ? Math.ceil(total / perEpoch) : total }
  }
  const cache = new WeakMap<LearnData, Map<string, Built>>()
  const builtOf = (data: LearnData, h: H, key: Key): Built => {
    const id = `${JSON.stringify(h)}|${key.words.join(',')}`
    const forData = cache.get(data) ?? new Map<string, Built>()
    cache.set(data, forData)
    // What the particular builds without a key of its own (an nn module) takes one from the build key.
    const made = forData.get(id) ?? withBuildKey(key, () => build(data, h, key))
    forData.set(id, made)
    return made
  }
  const build = (data: LearnData, h: H, key: Key): Built => {
    const plan = planOf(data, h)
    const { settings } = plan
    const src = p.source?.(data, h) ?? data
    // Class labels become indices into the sorted labels of the rows given to `fit` (a stream's are taken as indices).
    if (!isStream(src)) checkTrainerFeatures(src.x, p.name)
    const labels = isStream(src) ? undefined : classesOf(data)
    let rows = trainerRows(p.kind, isStream(src) ? src.draw(plan.total * plan.batch, foldIn(key, 3)) : src, labels)
    let validation: TabularData | undefined
    const given = p.validation?.(data, h, foldIn(key, 4))
    if (given !== undefined) validation = trainerRows(p.kind, given, labels)
    else if ((settings.validationFraction ?? 0) > 0 && !isStream(src)) {
      const order = Array.from(permutation(foldIn(key, 4), rowCount(rows)).data)
      const cut = order.length - heldOutRows(order.length, settings.validationFraction)
      validation = take(rows, order.slice(cut))
      rows = take(rows, order.slice(0, cut))
    }
    const model = p.model(data, h, key)
    const loss = p.objective(h, data)
    const lr: LearningRate =
      settings.schedule === undefined ? settings.learningRate : schedules.make(settings.schedule)(settings.learningRate)
    const phases = settings.phases
    const observed = p.observers?.(model)
    const callbacks = [...(settings.callbacks ?? []), ...(observed?.callbacks ?? [])]
    // Under what the observers write: `updateRatio/` for the family `updateRatio/*`.
    const families = (observed?.families ?? []).map((family) => family.slice(0, -1))
    const keep = observed?.keep ?? (() => true)
    const inner = fitAlgorithm(model, rows, {
      loss,
      ...(phases === undefined
        ? { optimizer: p.optimiser(lr, h), epochs: Math.ceil(plan.total / plan.perEpoch) }
        : { phases }),
      batchSize: plan.batch,
      ...(p.penalty === undefined ? {} : { penalty: p.penalty(h, data, model) }),
      ...(settings.clipNorm === undefined ? {} : { clipNorm: settings.clipNorm }),
      ...(settings.accumulateGradients === undefined ? {} : { accumulateGradients: settings.accumulateGradients }),
      ...(callbacks.length === 0 ? {} : { callbacks }),
      ...(settings.readouts === undefined ? {} : { readouts: settings.readouts }),
    })
    const metrics = p.metrics?.(h) ?? defaultMetrics(p.kind)
    const layers = layersOf(model)
    const probe = take(
      rows,
      Array.from({ length: Math.min(settings.probeRows ?? 64, rowCount(rows)) }, (_, i) => i),
    ).x
    // The learning rate at a state: the settings' (with its schedule), or that of the current phase when it has one.
    const rateAt = (s: TrainState): number | undefined => {
      if (phases === undefined) return (typeof lr === 'number' ? lr : lr(s.updates)) * s.lrScale
      const phase = phases[s.phase?.index ?? 0]
      if (phase === undefined || 'lbfgs' in phase || phase.learningRate === undefined) return undefined
      const r = phase.learningRate
      return (typeof r === 'number' ? r : r(s.updates - (s.phase?.updates ?? 0))) * s.lrScale
    }
    const algorithm: Algorithm<TrainState, TrainerPath> = {
      ...inner,
      name: p.name,
      step: (s, ctx) => {
        // One minibatch, or the rest of the epoch; the losses of an epoch are averaged.
        const todo =
          settings.unit === 'epoch' && phases === undefined
            ? Math.min(plan.perEpoch - (s.step % plan.perEpoch), plan.total - s.step)
            : 1
        let st = s
        let sum = 0
        let used = rateAt(s)
        const watched = families.length === 0 ? undefined : observing(ctx, families, keep)
        for (let i = 0; i < todo && (i === 0 || inner.done?.(st, ctx.t) === undefined); i++) {
          used = rateAt(st)
          st = inner.step(st, watched?.ctx ?? ctx)
          sum += st.loss
        }
        watched?.flush()
        ctx.log('train/loss', todo > 1 ? sum / todo : st.loss)
        ctx.log('train/gradNorm', st.gradNorm)
        if (used !== undefined) ctx.log('train/lr', used)
        ctx.emit('train/step/end', { t: ctx.t, step: st.step })
        const epochEnded = phases === undefined ? st.step % plan.perEpoch === 0 : st.epoch > s.epoch
        if (epochEnded || st.step >= plan.total)
          ctx.emit('train/epoch/end', {
            t: ctx.t,
            epoch: phases === undefined ? Math.ceil(st.step / plan.perEpoch) : st.epoch,
          })
        recordLayers(model, layers, probe, st, ctx)
        if (validation !== undefined && ctx.wants('eval/loss')) {
          const ev = evaluate(model, validation, st, loss, metrics)
          for (const [name, v] of Object.entries(ev)) ctx.log(`eval/${name}`, v)
        }
        return st
      },
      done: (s, t) => inner.done?.(s, t) ?? (s.step >= plan.total ? 'completed' : undefined),
    }
    return { model, algorithm, validation, loss, metrics, layers, probe }
  }
  const classesOf = (data: LearnData): number[] | undefined => trainerClasses(p.kind, data, p.name)
  const fittedOf = (b: Built, state: TrainState, data: LearnData): Fitted<TrainerParams> & Verbs & FittedFacts => {
    const classes = classesOf(data)
    const y = data.y === undefined ? undefined : asTensor(data.y)
    return {
      ...networkVerbs(p.kind, b.model, state, classes),
      ...(p.verbs?.(b.model, state, data, hyper) ?? {}),
      estimator: p.name,
      kind: p.kind,
      nFeaturesIn: asTensor(data.x).shape[1] ?? 1,
      params: {
        params: stateToJson(state.params),
        buffers: stateToJson(state.buffers),
        d: asTensor(data.x).shape[1] ?? 1,
        classes: classes ?? null,
        outputs: y === undefined || y.shape.length < 2 ? null : (y.shape[1] ?? 1),
      },
    }
  }
  const contractOf = (data: LearnData, h: H, key: Key): Contract<TrainState, TrainerPath<K>> => {
    const b = builtOf(data, h, key)
    const out: Record<string, Contract<TrainState>[string]> = {
      'train/loss': scalar({
        description: 'minibatch loss (the epoch’s mean per epoch step)',
        direction: 'lower',
        quantity: 'objective',
      }),
      'train/gradNorm': scalar({ description: 'global gradient norm', quantity: 'stationarity' }),
      'train/lr': scalar({ description: 'learning rate (times the plateau scale)' }),
      'train/step/end': event({ context: { t: 'the step just finished', step: 'minibatches so far' } }),
      'train/epoch/end': event({ context: { t: 'the step just finished', epoch: 'epochs so far' } }),
    }
    if (b.validation !== undefined) {
      out['eval/loss'] = scalar({ description: 'the objective on the validation rows', direction: 'lower' })
      for (const name of Object.keys(b.metrics))
        out[`eval/${name}`] = scalar({ description: `${name} on the validation rows` })
    }
    for (const [name, r] of Object.entries(planOf(data, h).settings.readouts ?? {})) {
      const description = `the readout ${name}, at the steps it is taken`
      out[`readout/${name}`] = r.tensor === true ? tensor({ role: 'output', description }) : scalar({ description })
    }
    for (const l of b.layers) {
      // A layer of a flat network is known by its number; one further down is also said by its path.
      const layer = l.name === undefined || l.name === String(l.index) ? 'the layer' : `the layer ${l.name}`
      if (hasOutput(b.model, l))
        out[`layer/${l.index}/activations`] = tensor({
          role: 'activation',
          description: `${layer}’s output on the probe rows`,
        })
      if (Object.keys(treePaths(ownParams(b.model.params, l))).length === 0) continue
      out[`layer/${l.index}/weights`] = tensor({
        role: 'param',
        description: `${layer}’s weight (summarised unless asked in full)`,
      })
      out[`layer/${l.index}/params`] = tensor({
        role: 'param',
        description: `all of ${layer}’s parameters, flattened`,
      })
    }
    const params = (s: TrainState): Json => ({ params: stateToJson(s.params), buffers: stateToJson(s.buffers) })
    out['model/params'] = derived<TrainState>({ description: 'the network’s parameters at this step', compute: params })
    Object.assign(out, kindProbes<TrainState>(p.kind, { data, fitted: (s) => fittedOf(b, s, data) }))
    // A particular that types a channel the base already records adds its type and keeps the base's own source.
    for (const [path, source] of Object.entries(p.contract?.(data, h) ?? {}) as [
      string,
      Contract<TrainState>[string],
    ][]) {
      const own = out[path]
      out[path] =
        own !== undefined && 'declared' in source && source.declared !== undefined
          ? ({ ...own, declared: source.declared } as Contract<TrainState>[string])
          : source
    }
    // The layers and the validation metrics depend on the data, so `out` is a plain record of `TrainerPath` keys.
    return out as Contract<TrainState, TrainerPath<K>>
  }
  // What a trainer logs by default follows the paths of the contract the session is made with (a validation set adds
  // `eval/` paths, the settings' readouts `readout/` ones), so the contract that is read is the session's own.
  const defaultLogs = (known: Contract<TrainState, TrainerPath<K>>): Subscription<TrainerPath<K>> => {
    const out: Record<string, ReturnType<typeof Log>> = {}
    for (const path of ['train/loss', 'train/gradNorm', 'train/lr']) out[path] = Log()
    Object.assign(out, curveLogs(known))
    for (const path of Object.keys(known)) if (path.startsWith('readout/')) out[path] = Log()
    return out as Subscription<TrainerPath<K>>
  }
  const method = (data: LearnData): Method<TrainState, Config, TrainerPath<K>> =>
    defineMethod<TrainState, Config, TrainerPath<K>>({
      name: p.name,
      config: space,
      data: dataCard(data),
      make: (c, key) => builtOf(data, hyperOf(c), key).algorithm,
      contract: (c, key) => contractOf(data, hyperOf(c), key),
      defaults: p.logs ?? defaultLogs,
      projections: {
        curves: (run) => curvesOf(run, planOf(data, hyper).settings.unit ?? 'step'),
        ...Object.fromEntries(
          Object.entries(p.projections ?? {}).map(([n, f]) => [n, (run: Run) => f(run, data, hyper)]),
        ),
      },
    })
  const wrap = (
    data: LearnData,
    key: Key,
    s: Session<TrainState, Config, TrainerPath<K>>,
  ): TrainerSession<TrainerPath<K>> =>
    fittedSession(s, (state, config) => fittedOf(builtOf(data, hyperOf(config), foldIn(key, 7)), state, data))
  const sessionOf = (
    data: LearnData,
    options: IterativeSessionOptions<TrainerPath<K>>,
    key: Key,
  ): TrainerSession<TrainerPath<K>> => {
    const steps = options.steps ?? planOf(data, hyper).steps
    // The network the session will train, built here so that what the particular rejects (a model it cannot build) is
    // its own error, before the session's checks of the configuration; the session reads this same build.
    builtOf(data, hyper, foldIn(key, 7))
    return wrap(
      data,
      key,
      // Every option the caller gave is passed on; the base sets the configuration and fills in what was left out.
      session(method(data), {
        ...(passedSessionOptions(options) as PassedSessionOptions<TrainState, TrainerPath<K>>),
        key,
        config: configOf(hyper),
        logs: options.logs ?? (chosenOnly(options) ? 'off' : 'defaults'),
        mode: options.mode ?? 'live',
        steps,
        ...innerRuns(options),
        ...((options.timing ?? p.timing) === undefined ? {} : { timing: options.timing ?? p.timing }),
      }),
    )
  }
  /**
   * The same trainer watching the caller's held-out rows (`FitOptions.validation`) in place of its own validation data,
   * or nothing when there are none. A callback that would act on those rows is refused: the score measured on them would
   * be chosen on them too.
   */
  const watching = (data: LearnData, rows: LearnData | undefined): BareTrainerEstimator<H, K> | undefined => {
    if (rows === undefined) return undefined
    const acting = (p.settings(hyper, data).callbacks ?? []).filter((c) => c.readsValidation === true)
    if (acting.length > 0)
      throw new OmaiError(
        'value',
        `${p.name}: the validation rows are held out by the caller to watch the fit on (validateOnHeldOut), and ` +
          `${acting.map((c) => c.name).join(', ')} would act on them, so the held-out score would be chosen on the rows ` +
          'it is measured on. Watch them without that callback, or let it act on a split of the training rows ' +
          '(validationFraction) without validateOnHeldOut',
        { refused: 'validateOnHeldOut' },
      )
    return defineTrainer({ ...p, validation: () => rows }, hyper)
  }
  const fit = (data: LearnData, options: FitOptions = {}): TrainerFitted => {
    const { validation, ...rest } = options
    const other = watching(data, validation)
    if (other !== undefined) return other.fit(data, rest)
    const s = sessionOf(
      data,
      { ...options, logs: fitLogs(options), mode: 'eager', past: false } as IterativeSessionOptions<TrainerPath<K>>,
      resolveKey(options, p.name),
    )
    const run = s.run()
    const fitted = s.fittedAt(s.t)
    const records: Exposition[] = [
      ...(p.records?.(s.state, data, hyper) ?? []),
      ...[
        curvesOf(run, planOf(data, hyper).settings.unit ?? 'step'),
        ...Object.values(p.projections ?? {}).map((f) => f(run, data, hyper)),
      ].flatMap((r) => r ?? []),
    ]
    const exposition = options.explain === false ? [] : withInputRows(records, data, fitted.classes, fitted.kind)
    return { ...fitted, exposition, run }
  }
  return {
    name: p.name,
    kind: p.kind,
    hyper,
    ...(knobs.length === 0 ? {} : { hyperSpace: space }),
    fit,
    revive: (params) => {
      const j = params as TrainerParams
      const x = zeros([1, j.d])
      const y = j.classes ?? (j.outputs === null ? [0] : [Array.from({ length: j.outputs }, () => 0)])
      const data: LearnData = { x, y }
      const model = p.model(data, hyper, foldIn(makeKey(0), 7))
      const state = { params: stateFromJson(j.params) as Params, buffers: stateFromJson(j.buffers) as Params }
      return {
        ...networkVerbs(p.kind, model, state, j.classes ?? undefined),
        ...(p.verbs?.(model, state, data, hyper) ?? {}),
        estimator: p.name,
        kind: p.kind,
        params: j,
        exposition: [],
        run: EMPTY_RUN,
      }
    },
    with: (changes) => defineTrainer(p, estimatorOptions(p.name, hyper, changes)),
    method,
    session: (data, options = {}) => {
      const { validation, ...rest } = options
      const other = watching(data, validation)
      if (other !== undefined) return other.session(data, rest)
      return sessionOf(data, options, resolveKey(options, p.name))
    },
  }
}
