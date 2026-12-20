/**
 * The loop of the iterative base: an estimator whose fit is an `Algorithm` run as a session. It has no channels, so it is
 * not public and its value is not an `Estimator`: `observable` is the base a particular is made with. The types of the
 * base are in `iterative.ts`.
 */

import type { Json } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import type { Exposition } from '../../exposition/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import { complete, contains, type DictSpace, defaults, dict, type SpaceValue } from '../../space/index.ts'
import {
  type Algorithm,
  type Config,
  type Contract,
  dataCard,
  defineMethod,
  type EventSource,
  event,
  frame,
  type Method,
  message,
  probeSources,
  type Run,
  type Session,
  type Source,
  type StepContext,
  scalar,
  session,
  tensor,
  withBuildKey,
} from '../../trace/index.ts'
import type { FitOptions, Fitted, FittedFacts, LearnData, Verbs } from '../estimator.ts'
import { withInputRows } from '../explained.ts'
import { checkOptions, estimatorOptions, optionTable } from '../options.ts'
import {
  fittedSession,
  type IterativeEstimator,
  type IterativeFitted,
  type IterativeParticular,
  type IterativePath,
  type IterativeSession,
  type IterativeSessionOptions,
} from './iterative.ts'
import { kindProbes, paramsProbe } from './kinds.ts'
import { chosenOnly, fitLogs, innerRuns } from './observed.ts'
import { type PassedSessionOptions, passedSessionOptions } from './session-verbs.ts'

/** An estimator on the iterative loop without its observable surface. */
export type BareIterativeEstimator<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  K extends string = string,
> = Omit<IterativeEstimator<H, S, P, V, K>, 'channels' | 'withObservables' | 'with'> & {
  with(changes: Partial<H>): BareIterativeEstimator<H, S, P, V, K>
}

const EMPTY_RUN: Run = { schema: 'omai.run/1', events: [] }

/**
 * The hyperparameters with each knob of the space given in part completed (a solver named by its kind alone takes the
 * defaults of its other knobs), as the session completes its configuration; knobs left out stay out.
 *
 * @param hyperSpace - The particular's space of knobs, when it has one.
 * @param hyper - The hyperparameters.
 * @returns The hyperparameters, completed.
 */
export function completedHyper<H extends object>(hyperSpace: ((hyper: H) => DictSpace) | undefined, hyper: H): H {
  if (hyperSpace === undefined) return hyper
  const given = hyper as Readonly<Record<string, unknown>>
  const filled = Object.entries(hyperSpace(hyper).spaces).flatMap(([k, s]) =>
    given[k] === undefined ? [] : [[k, complete(s, given[k] as SpaceValue)] as const],
  )
  return { ...hyper, ...Object.fromEntries(filled) }
}

/**
 * An estimator over the iterative base, without the observable surface.
 *
 * @param p - The particular.
 * @param given - Its hyperparameters (default the particular's defaults); a knob given in part is completed.
 * @returns The estimator, with `method` and `session` beside `fit`.
 */
export function iterative<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  K extends string = string,
>(p: IterativeParticular<H, S, P, V, K>, given: H = p.defaults): BareIterativeEstimator<H, S, P, V, K> {
  // Declared options are checked here and kept under the estimator's own name, which `with` reads.
  if (p.options !== undefined) checkOptions(p.name, given, optionTable(p.defaults, p.options))
  const hyper = completedHyper(p.hyperSpace, given)
  const space: DictSpace = p.hyperSpace?.(hyper) ?? dict({})
  const knobs = Object.keys(space.spaces)
  const hyperOf = (c: Config): H => ({ ...hyper, ...c }) as H
  const configOf = (h: H): Config =>
    Object.fromEntries(knobs.map((k) => [k, (h as Record<string, unknown>)[k] as SpaceValue])) as Config
  const build = (params: P, h: H = hyper): Fitted<P> & V => ({
    ...p.verbs(params, h),
    estimator: p.name,
    kind: p.kind,
    params,
  })
  // The algorithm is built once per (data, hyper, key): `make` and the contract both need it.
  const cache = new WeakMap<LearnData, Map<string, Algorithm<S, K>>>()
  const algorithmOf = (data: LearnData, h: H, key: Key): Algorithm<S, K> => {
    const id = `${JSON.stringify(h)}|${key.words.join(',')}`
    let forData = cache.get(data)
    if (forData === undefined) {
      forData = new Map()
      cache.set(data, forData)
    }
    let alg = forData.get(id)
    if (alg === undefined) {
      // What the particular builds without a key of its own (an nn module) takes one from the build key.
      alg = withBuildKey(key, () => p.algorithm(data, h, key))
      forData.set(id, alg)
    }
    return alg
  }
  const contractOf = (data: LearnData, h: H, key: Key): Contract<S, IterativePath<K>> => {
    const alg = algorithmOf(data, h, key)
    const out: Record<string, Source<S> | EventSource> = {}
    const schema = alg.schema
    if (schema !== undefined) {
      for (const [name, m] of Object.entries(schema.metrics)) {
        out[`solver/${name}`] = scalar({
          from: name,
          description: m.description,
          ...(m.unit === undefined ? {} : { unit: m.unit }),
          ...(m.direction === undefined ? {} : { direction: m.direction }),
          ...(m.quantity === undefined ? {} : { quantity: m.quantity }),
        })
      }
      for (const [name, t] of Object.entries(schema.tensors)) {
        out[`solver/${name}`] = tensor({
          from: name,
          role: t.role,
          description: t.description,
          ...(t.shape === undefined ? {} : { shape: t.shape }),
        })
      }
      for (const [name, m] of Object.entries(schema.messages)) {
        out[`solver/${name}`] = message({
          from: name,
          description: m.description,
          ...(m.payload === undefined ? {} : { payload: m.payload }),
        })
      }
      if (schema.frames) out['solver/frame'] = frame({ description: 'the solver’s own picture of its state' })
    }
    out['fit/iteration/end'] = event({
      description: 'the fit finished an iteration of its algorithm',
      context: { t: 'the iteration just finished' },
    })
    const fitted = (s: S): Fitted<P> & V => build(p.params(s, data, h), h)
    Object.assign(out, probeSources({ 'model/params': paramsProbe((s: S) => p.params(s, data, h)) }, undefined, p.name))
    Object.assign(out, kindProbes<S>(p.kind, { data, fitted }))
    // A particular that types a channel the solver already records adds its type and keeps the solver's own source.
    for (const [path, source] of Object.entries(
      p.contract?.(data, h) ?? ({} as Record<string, Source<S> | EventSource>),
    )) {
      // A particular that names one of the solver's quantities as its own (`filter/mean`, the solver's
      // `solver/filter/mean`) declares the same record: it has that path alone, so that a declared path is written.
      const solved = out[`solver/${path}`]
      if (out[path] === undefined && solved !== undefined && source.kind !== 'derived' && source.kind !== 'event') {
        out[path] = { ...source, ...solved, description: source.description } as Source<S>
        delete out[`solver/${path}`]
        continue
      }
      const own = out[path]
      if (own === undefined && schema !== undefined && path.startsWith('solver/') && source.kind === 'scalar') {
        // A solver channel this configuration does not write (another solver's stop measure) keeps its type and its
        // description, not the quantity it is where it is written.
        const { quantity: _quantity, ...unwritten } = source
        out[path] = unwritten
        continue
      }
      out[path] =
        own !== undefined && 'declared' in source && source.declared !== undefined
          ? ({ ...own, declared: source.declared } as Source<S>)
          : (source as Source<S> | EventSource)
    }
    // The particular's own probes, given the data, the hyperparameters and the fitted value of a state (after its
    // contract, so that the paths keep the order they had when the probes were derived paths of the contract).
    Object.assign(out, probeSources(p.probes ?? {}, { data, hyper: h, fitted }, p.name))
    for (const path of p.undeclared ?? []) delete out[path]
    // The base's paths are computed from the algorithm's schema, so `out` is a plain record; its keys are `IterativePath<K>`.
    return out as Contract<S, IterativePath<K>>
  }
  const method = (data: LearnData): Method<S, Config, IterativePath<K>> =>
    defineMethod<S, Config, IterativePath<K>>({
      name: p.name,
      config: space,
      data: dataCard(data),
      make: (c, key) => {
        const alg = algorithmOf(data, hyperOf(c), key)
        return {
          ...alg,
          step: (s, ctx) => {
            const next = alg.step(s, ctx)
            ;(ctx as StepContext<'fit/iteration/end'>).emit('fit/iteration/end', { t: ctx.t + 1 })
            return next
          },
        }
      },
      contract: (c, key) => contractOf(data, hyperOf(c), key),
      ...(p.logs === undefined ? {} : { defaults: p.logs }),
      // The same projections a fit returns, available on a live session's tape so far.
      ...(p.projections === undefined
        ? {}
        : {
            projections: Object.fromEntries(
              Object.entries(p.projections).map(([name, f]) => [name, (run: Run) => f(run, data, hyper)]),
            ),
          }),
    })
  // The fitted value at a step is the kind's verbs over the parameters there, under the session's own configuration.
  const wrap = (
    s: Session<S, Config, IterativePath<K>>,
    data: LearnData,
  ): IterativeSession<S, P, V, IterativePath<K>> =>
    fittedSession(s, (state, config) => {
      const h = hyperOf(config)
      return build(p.params(state, data, h), h)
    })
  const sessionOf = (
    data: LearnData,
    options: IterativeSessionOptions<IterativePath<K>>,
    key: Key,
  ): IterativeSession<S, P, V, IterativePath<K>> => {
    const steps = p.maxSteps?.(hyper, data) ?? 10_000
    // A configuration outside the space is the session's error, unless the particular rejects the knobs at their defaults
    // first (a criterion the space lists but the estimator cannot use), which is its own, as it was when the method was
    // defined. Inside the space nothing is built here: the session builds the algorithm once.
    if (!contains(space, configOf(hyper))) algorithmOf(data, hyperOf(defaults(space) as Config), foldIn(key, 7))
    return wrap(
      // Every option the caller gave is passed on; the base sets the configuration and fills in what was left out. The
      // interval of checkpoints, when not given, is the session's own default over the steps the session runs.
      session(method(data), {
        ...(passedSessionOptions(options) as PassedSessionOptions<S, IterativePath<K>>),
        key,
        config: configOf(hyper),
        logs: options.logs ?? (chosenOnly(options) ? 'off' : 'defaults'),
        mode: options.mode ?? 'live',
        steps: options.steps ?? steps,
        ...innerRuns(options),
        ...((options.timing ?? p.timing) === undefined ? {} : { timing: options.timing ?? p.timing }),
      }),
      data,
    )
  }
  const fit = (data: LearnData, options: FitOptions = {}): IterativeFitted<P, V> => {
    const key = resolveKey(options, p.name)
    const n = Math.max(1, p.restarts?.count(hyper) ?? 1)
    let best: IterativeSession<S, P, V, IterativePath<K>> | undefined
    for (let r = 0; r < n; r++) {
      const s = sessionOf(
        data,
        { ...options, logs: fitLogs(options), mode: 'eager', past: false } as IterativeSessionOptions<IterativePath<K>>,
        n === 1 ? key : foldIn(key, r),
      )
      if (best === undefined || p.restarts?.better(s.state, best.state) === true) best = s
    }
    const chosen = best as IterativeSession<S, P, V, IterativePath<K>>
    const state = chosen.state
    const run = chosen.run()
    const fitted = chosen.fittedAt(chosen.t)
    const records: Exposition[] = [
      ...(p.records?.(state, data, hyper) ?? []),
      ...Object.values(p.projections ?? {}).flatMap(
        (f) => f(run, data, hyper, options.explain === false ? undefined : state) ?? [],
      ),
    ]
    const exposition = options.explain === false ? records : withInputRows(records, data, fitted.classes, fitted.kind)
    return { ...fitted, exposition, run }
  }
  return {
    name: p.name,
    kind: p.kind,
    hyper,
    ...(knobs.length === 0 ? {} : { hyperSpace: space }),
    fit,
    revive: (params) => ({ ...build(params as P), exposition: [], run: EMPTY_RUN }),
    with: (changes) => iterative(p, estimatorOptions(p.name, hyper, changes)),
    method,
    session: (data, options = {}) => sessionOf(data, options, resolveKey(options, p.name)),
  }
}
