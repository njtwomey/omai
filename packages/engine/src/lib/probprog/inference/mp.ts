/**
 * Message passing as inference methods on model specs: expectation propagation (`epSpecMethod`), variational message
 * passing (`vmpSpecMethod`) and belief propagation (`bpSpecMethod`), each its own method with the knobs of its engine
 * (schedule, granularity, damping, improper policy, tolerance, sweep cap) and the typed tape of
 * `omai-engine/message-passing` (`epContract` and `vmpContract`: per-sweep change, the evidence or bound, `message`
 * events and the marginals by variable id), plus the budget and snapshot knobs every inference method has. A bound spec
 * is compiled once to a factor graph (`toFactorGraph`: a regression on a weight vector over a plate is one plated factor,
 * other plates are expanded, ids as in `ids.ts`); a step is one sweep (or one
 * factor, or one message, by `granularity`); the state is the messages, so a run serialises, resumes, seeks and forks; and
 * `posterior(state)` reads any state as the library's `Posterior` keyed by site name, in the spec's shapes, which is what
 * an anytime snapshot shows. `check` says whether the model has a factor graph at all and why not, naming the node and
 * the reason (an opaque `custom` call, a family with no message family, a random scale, a non-affine operator), and
 * whether the method has a message rule for every operator of the graph (VMP has none for a hard comparison, `greater-than`).
 * Nothing chooses among the three: the user does, and a method that does not apply refuses with that reason. Within
 * expectation propagation `epRoute` (`ep-route.ts`) chooses how it runs a model: plain, or inside a grid over hyperparameters
 * (`ep-grid.ts`), or not at all.
 */

import { type Json, OmaiError } from '../../base/index.ts'
import {
  bpMethod,
  type CompiledGraph,
  defaultsOf,
  type EpPath,
  epAlgorithm,
  epContract,
  epDefaults,
  epMethod,
  type MpState,
  messagePassingKnobs,
  mpVerdict,
  projectionOf,
  type ScheduleKind,
  type VmpPath,
  vmpContract,
  vmpMethod,
  warmupOf,
} from '../../message-passing/index.ts'
import {
  type ChannelTable,
  type Config,
  type Contract,
  type CountSteps,
  defineContract,
  derived,
  Log,
  type ObservableMethod,
  onlyWhen,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  stepChannel,
  stepChannels,
  valueTypes,
} from '../../trace/index.ts'
import { factorGraphPosterior } from '../model/factor-graph/readback.ts'
import { factorGraphVerdict, type MessageRule } from '../model/factor-graph/verdict.ts'
import { definePosterior, type Posterior } from '../posterior.ts'
import {
  guard,
  isProgramAnalysis,
  type MethodModel,
  type ModelAnalysis,
  no,
  posteriorJson,
  prepare,
  yes,
} from './_support.ts'
import { atPower, epRunKey, epRunKnobs, epRunSettings, powerOf } from './ep-knobs.ts'
import { defineInferenceMethod, type InferenceMethod, type Verdict } from './method.ts'

/** The paths an expectation propagation or belief propagation method logs: the engine's, and the posterior of a state as JSON. */
export type EpSpecPath = EpPath | 'mp/posterior'

/** A message from a factor to a variable, as the tape holds it. */
export interface MpMessage {
  readonly factor: number
  readonly variable: string
  readonly operator: string
  /** The natural parameters sent. */
  readonly eta: readonly number[]
}

/** Why a run that ended did not converge. */
export interface MpStopped {
  readonly status: string
  readonly reason: string
}

/** What a run of message passing on a spec can report, whatever its rule. */
export interface MpSpecChannels {
  readonly 'mp/change': RealSteps
  readonly 'mp/sweeps': CountSteps
  readonly 'mp/updates': CountSteps
  readonly 'mp/improper': CountSteps
  readonly 'mp/skipped': CountSteps
  readonly 'mp/damped': CountSteps
  readonly 'mp/reset': CountSteps
  readonly 'mp/unresolved': CountSteps
  readonly 'mp/restarts': CountSteps
  readonly 'mp/repairs': Stepped<readonly Json[]>
  readonly 'mp/verdict': Stepped<readonly MpStopped[]>
  readonly 'mp/message': Stepped<readonly MpMessage[]>
  /** By variable: the marginal's family and its parameters. */
  readonly 'mp/marginals': Stepped<readonly Readonly<Record<string, Json>>[]>
  readonly 'mp/snapshot': Stepped<readonly Json[]>
}

/** What an expectation propagation or belief propagation method can report. */
export interface EpSpecChannels extends MpSpecChannels {
  readonly 'mp/evidence': RealSteps
}

/** What a variational message passing method can report. */
export interface VmpSpecChannels extends MpSpecChannels {
  readonly 'mp/elbo': RealSteps
}

// The descriptions are those of the engine's contracts, which the method's contract is made of.
const said = (path: Exclude<keyof typeof epContract, 'mp/frame'>): string => epContract[path].description

const commonChannels: ChannelTable<MpSpecChannels> = {
  'mp/change': stepChannels.real(said('mp/change'), 'lower'),
  'mp/sweeps': stepChannels.integer(said('mp/sweeps')),
  'mp/updates': stepChannels.integer(said('mp/updates')),
  'mp/improper': stepChannels.integer(said('mp/improper')),
  'mp/skipped': stepChannels.integer(said('mp/skipped')),
  'mp/damped': stepChannels.integer(said('mp/damped')),
  'mp/reset': stepChannels.integer(said('mp/reset')),
  'mp/unresolved': stepChannels.integer(said('mp/unresolved')),
  'mp/restarts': stepChannels.integer(said('mp/restarts')),
  'mp/repairs': onlyWhen(
    'a run whose improper policy has acted, or that ends without converging',
    stepChannel(said('mp/repairs'), valueTypes.json()),
  ),
  'mp/verdict': onlyWhen(
    'a run that ends without converging',
    stepChannel(said('mp/verdict'), valueTypes.record({ status: valueTypes.text(), reason: valueTypes.text() })),
  ),
  'mp/message': stepChannel(
    said('mp/message'),
    valueTypes.record({
      factor: valueTypes.integer(),
      variable: valueTypes.text(),
      operator: valueTypes.text(),
      eta: valueTypes.list(valueTypes.real()),
    }),
  ),
  'mp/marginals': stepChannel(said('mp/marginals'), valueTypes.map(valueTypes.json())),
  'mp/snapshot': onlyWhen('a run driven by runAnytime', stepChannel(said('mp/snapshot'), valueTypes.json())),
}

const epChannels: ChannelTable<EpSpecChannels> = {
  ...commonChannels,
  'mp/evidence': stepChannels.real(said('mp/evidence'), 'higher'),
}

const vmpChannels: ChannelTable<VmpSpecChannels> = {
  ...commonChannels,
  'mp/elbo': stepChannels.real(vmpContract['mp/elbo'].description, 'higher'),
}

/** An expectation propagation method on a model spec. */
export type EpSpecMethod = ObservableMethod<InferenceMethod<MpState, Config, EpSpecPath, ModelAnalysis>, EpSpecChannels>

/** A variational message passing method on a model spec. */
export type VmpSpecMethod = ObservableMethod<
  InferenceMethod<MpState, Config, VmpSpecPath, ModelAnalysis>,
  VmpSpecChannels
>

/** The paths a variational message passing method logs: the engine's, and the posterior of a state as JSON. */
export type VmpSpecPath = VmpPath | 'mp/posterior'

const TITLE: Readonly<Record<MessageRule, string>> = {
  ep: 'expectation propagation',
  vmp: 'variational message passing',
  bp: 'belief propagation',
}

/** What the compiler of a spec method is told: whether the rows of a regression become one plated factor or a factor each. */
export interface MpSpecOptions {
  /** The name of the method (default `ep`, `vmp` or `bp`). */
  readonly name?: string
  /**
   * How the rows of a plate are compiled (see `toFactorGraph`): `vectorise` (default) makes an observed node that is one
   * regression on a weight vector a single plated factor, whose message is computed over all the rows in one call and whose
   * graph does not grow with the data; `expand` makes a factor and a variable per row (more messages per sweep, so
   * finer anytime steps, and a graph that draws row by row).
   */
  readonly plates?: 'vectorise' | 'expand'
  /**
   * Whether the scalar normal latents an observed node reads together (`a + b * x`) are compiled as one joint Gaussian vector
   * (see `toFactorGraph`). Default true for expectation propagation: as separate scalars the loop between them is loopy
   * Gaussian belief propagation, whose marginal spreads come out two to three times too small; as one vector the correlation is
   * kept. Default false for the others (a variational method over a joint vector is not mean-field).
   */
  readonly packScalars?: boolean
  /**
   * Whether the mean and the precision of each component of a mixture are one normal-gamma variable where the model writes them as the
   * conjugate pair (see `toFactorGraph`): the messages of a component are then closed form. Default true for expectation propagation,
   * false for the others (a variational rule has no expected log for the fused gate).
   */
  readonly conjugatePairs?: boolean
}

/** What the analysis alone says, before the graph is built: the features a message-passing method needs. */
function staticVerdict(a: ModelAnalysis, rule: MessageRule, compiles: boolean): Verdict | undefined {
  if (isProgramAnalysis(a)) return undefined
  const title = TITLE[rule]
  // A custom function of known values, or affine in one random vector, is read by the compiler: a model that compiled has nothing opaque left.
  if (a.opaque.length > 0 && !compiles)
    return no(
      `${title} needs an exponential-family factor graph: ${a.opaque.map((n) => `'${n}'`).join(', ')} ${a.opaque.length > 1 ? 'are' : 'is'} opaque to message passing (a custom call, or a family with no exponential-family form)`,
      ['exponential-family factors'],
      'use a sampling or variational method (nuts, svi), or write the node with operators of the registry',
    )
  if (a.factors.length > 0)
    return no(
      `${title} cannot take the log-density term${a.factors.length > 1 ? 's' : ''} ${a.factors.map((n) => `'${n}'`).join(', ')}: a factor node has no message operator`,
      ['factor operators'],
      'express the term as a distribution, or use a sampling method',
    )
  if (a.params.length > 0)
    return no(
      `${title} has no counterpart for the param node${a.params.length > 1 ? 's' : ''} ${a.params.map((n) => `'${n}'`).join(', ')}: a param is a learnable value, not a random variable`,
      ['random variables only'],
      'give it a prior (lift), or use svi',
    )
  if (rule === 'bp' && a.continuous.length > 0)
    return no(
      `belief propagation sums over finite discrete variables, and ${a.continuous.map((n) => `'${n}'`).join(', ')} ${a.continuous.length > 1 ? 'are' : 'is'} continuous`,
      ['finite discrete latents only'],
      'use expectation propagation for Gaussian and conjugate models',
    )
  if (a.unboundedDiscrete.length > 0)
    return no(
      `${title} has no message family for the unbounded discrete latent${a.unboundedDiscrete.length > 1 ? 's' : ''} ${a.unboundedDiscrete.map((n) => `'${n}'`).join(', ')}`,
      ['finite discrete latents'],
      'bound the support, or use a sampling method',
    )
  return undefined
}

function specMethod<P extends string, V>(
  rule: MessageRule,
  model: MethodModel,
  options: MpSpecOptions,
  channels: ChannelTable<V>,
): ObservableMethod<InferenceMethod<MpState, Config, P, ModelAnalysis>, V> {
  const name = options.name ?? rule
  const title = TITLE[rule]
  const conjugatePairs = options.conjugatePairs ?? rule === 'ep'
  const prepared = prepare(model, options.plates ?? 'vectorise', options.packScalars ?? rule === 'ep', conjugatePairs)
  const base = messagePassingKnobs(rule)
  // Expectation propagation also takes the power of fractional EP, on every factor whose operator supports one (the likelihood
  // links, the softmax site, the shape and concentration sites, unary functions): the knobs are the shared declaration.
  const knobs = rule === 'ep' ? { ...base, config: epRunKnobs('ep') } : base
  const powered = new Map<number, CompiledGraph | undefined>()
  /** The graph at the configuration's power (the prepared one at 1): the factors that take a power get it, the others stay at 1. */
  const graphAt = (config: Config): CompiledGraph | undefined => {
    const g = prepared?.graph
    const p = powerOf(config)
    if (g === undefined || p === 1 || rule !== 'ep') return g
    if (!powered.has(p)) powered.set(p, atPower(g, p))
    return powered.get(p)
  }
  const check = (a: ModelAnalysis): Verdict => {
    if (prepared === undefined)
      return no(
        `${title} runs on a model spec: a closure program has no factor graph (lifting a program to a spec is not provided)`,
        ['a model spec'],
        'write the model with defineModel',
      )
    const s = staticVerdict(a, rule, prepared.graph !== undefined)
    if (s !== undefined) return s
    if (prepared.failure !== undefined)
      return no(`the factor graph does not compile: ${prepared.failure}`, ['a valid factor graph'], 'see toFactorGraph')
    const v = factorGraphVerdict(prepared.compiled, prepared.graph, rule)
    return v.ok
      ? yes(v.reason)
      : no(
          v.reason,
          v.missing,
          rule === 'vmp'
            ? 'expectation propagation has message rules for more operators'
            : 'see toFactorGraph(model).issues',
        )
  }
  const ensure = guard(name, model, check)
  const why = (): string =>
    prepared === undefined
      ? 'a closure program has no factor graph'
      : (prepared.failure ?? prepared.compiled.issues.map((i) => `${i.node}: ${i.reason}`).join('; '))
  const tol = (config: Config): number => (typeof config['tol'] === 'number' ? config['tol'] : epDefaults.tol)
  // The evidence of a state whose plated factor has an improper cavity, from the same model with a factor per row, by state and by
  // the settings of the run (the power, schedule, improper policy, tolerance, damping, restarts and warm-up: the rerun is made
  // with the configuration's own, so it is another number for another configuration).
  type RowsEvidence = { readonly value: number; readonly method: string } | null
  const rowEvidence = new WeakMap<MpState, Map<string, RowsEvidence>>()
  const evidenceByRows = (state: MpState, config: Config): RowsEvidence => {
    const key = epRunKey(config)
    const cache = rowEvidence.get(state) ?? new Map<string, RowsEvidence>()
    rowEvidence.set(state, cache)
    const known = cache.get(key)
    if (known !== undefined) return known
    let found: RowsEvidence = null
    const packing = options.packScalars ?? rule === 'ep'
    const power = powerOf(config)
    const at = power === 1 ? '' : `, power ${power}`
    // The same model with a factor per row; failing that without the groups of tied latents (their ties have no proper cavity, so
    // the energy of a packed graph is undefined there), which is the energy of the model as it was before it was packed.
    const attempts: readonly (readonly [boolean, string])[] = packing
      ? [
          [true, `ep-energy (rows expanded${at})`],
          [false, `ep-energy (rows expanded, unpacked${at})`],
        ]
      : [[false, `ep-energy (rows expanded${at})`]]
    for (const [pack, method] of attempts) {
      if (found !== null) break
      const rows = prepare(model, 'expand', pack, conjugatePairs)
      if (rows?.graph === undefined) continue
      // The same graph again (nothing is plated) is the same run: from the flat start it can reach another fixed point than the state's
      // (a mixture's symmetric one), and its evidence would be that one's, not the state's.
      if (rows.graph.factors.length === prepared?.graph?.factors.length) continue
      // The run of the state's own configuration: the same power, schedule, improper policy, damping and restarts.
      const graph = rule === 'ep' ? atPower(rows.graph, power) : rows.graph
      const run = runAlgorithm(epAlgorithm(graph, { ...epRunSettings(config), maxSweeps: 400, ...warmupOf(config) }), {
        maxSteps: 402,
        seed: 1,
      })
      const v = factorGraphPosterior(rows.compiled, graph, run.state as MpState, { engine: name, rule }).logEvidence
      if (v !== undefined && Number.isFinite(v.value) && run.status === 'converged') found = { value: v.value, method }
    }
    cache.set(key, found)
    return found
  }
  const posterior = (state: MpState, config: Config): Posterior => {
    if (prepared?.graph === undefined)
      return definePosterior({
        form: 'variational',
        engine: name,
        sites: [],
        status: 'failed',
        diagnostics: { reason: why() },
      })
    const graph = graphAt(config) ?? prepared.graph
    const verdict = mpVerdict(graph, state, {
      tol: tol(config),
      maxSweeps: Number.POSITIVE_INFINITY,
      schedule: (typeof config['schedule'] === 'string'
        ? config['schedule']
        : defaultsOf(rule).schedule) as ScheduleKind,
      damping: typeof config['damping'] === 'number' ? config['damping'] : defaultsOf(rule).damping,
      restarts: typeof config['restarts'] === 'number' ? config['restarts'] : defaultsOf(rule).restarts,
      projection: projectionOf(rule),
    })
    const status = verdict.status === 'converged' ? 'converged' : 'stopped'
    const reason = verdict.reason === undefined ? {} : { reason: verdict.reason }
    const own = factorGraphPosterior(prepared.compiled, graph, state, {
      engine: name,
      rule,
      status,
      ...reason,
    })
    // A converged run whose plated factor has an improper cavity has no EP energy of its own: the evidence of the same model with a
    // factor per row (each cavity proper) stands for it, and the diagnostics say so.
    if (
      rule !== 'ep' ||
      status !== 'converged' ||
      (options.plates ?? 'vectorise') === 'expand' ||
      own.logEvidence !== undefined ||
      !Array.isArray(own.diagnostics['evidenceUndefinedAt']) ||
      own.diagnostics['evidenceUndefinedAt'].length === 0
    )
      return own
    const evidence = evidenceByRows(state, config)
    return evidence === null
      ? own
      : factorGraphPosterior(prepared.compiled, graph, state, {
          engine: name,
          rule,
          status,
          ...reason,
          evidence,
        })
  }
  const tape = knobs.contract as Contract<MpState, string>
  // The typed channels say which of the engine's paths only some runs write.
  const sometimes = Object.fromEntries(
    (['mp/repairs', 'mp/verdict', 'mp/snapshot'] as const).map((path) => [
      path,
      { ...tape[path], declared: (channels as ChannelTable<MpSpecChannels>)[path] },
    ]),
  )
  const contract = (config: Config): Contract<MpState, P> =>
    defineContract({
      ...tape,
      ...sometimes,
      'mp/posterior': derived<MpState>({
        cost: 'dear',
        description:
          'the posterior of the state as JSON: the marginal of every site, in the spec shapes, with the evidence or bound',
        compute: (s) => posteriorJson(posterior(s, config)),
      }),
    } as never) as Contract<MpState, P>
  const method = defineInferenceMethod<MpState, Config, V, P, ModelAnalysis>(
    {
      name,
      family: 'message-passing',
      description: `${title} on the factor graph of a model spec: one sweep per step, marginals by site`,
      config: knobs.config,
      check,
      posterior,
      defaults: (rule === 'vmp'
        ? { 'mp/change': Log(), 'mp/elbo': Log() }
        : { 'mp/change': Log(), 'mp/evidence': Log() }) as never,
      contract,
      make: (config, key) => {
        ensure()
        const g = graphAt(config)
        if (g === undefined) throw new OmaiError('value', `${name}: ${why()}`)
        const m = rule === 'ep' ? epMethod(g) : rule === 'vmp' ? vmpMethod(g) : bpMethod(g)
        return m.make(config, key) as never
      },
    },
    channels,
  )
  return method
}

/**
 * Expectation propagation on a bound spec: the spec's factor graph (plates expanded, Gaussian, gamma, beta, Dirichlet and
 * Bernoulli variables, affine maps, probit and logistic links, conjugate likelihoods) run with moment matching, one
 * sweep per step. The marginals come back as a `Posterior` by site name; the tape has the engine's `mp/*` paths.
 *
 * @param model - A bound spec.
 * @param options - A name for the method (default `ep`), how the plates are compiled (`plates`) and whether scalars sharing a predictor are packed (`packScalars`, on by default).
 * @returns The method, with `check` (why a model has no factor graph, or an operator no rule) and `posterior`.
 * @concept expectation-propagation
 * @index estimator Expectation propagation on a model spec's factor graph, posterior by site.
 * @example
 * ```ts
 * import { epSpecMethod } from 'omai-engine/probprog/inference'
 * import { defineModel } from 'omai-engine/probprog/model'
 * import { normal } from 'omai-engine/probprog/model/dists'
 * import { session } from 'omai-engine/trace'
 * const spec = defineModel('m', (b) => { b.observe('y', normal(b.latent('mu', normal(0, 2)), 1), b.data('y', { dims: ['row'] })) })
 * const m = epSpecMethod(spec.bind({ y: [1, 2, 3] }))
 * const s = session(m, { steps: 50, mode: 'eager' })
 * [s.status, Number(m.posterior?.(s.state, s.config).mean('mu').data[0]).toFixed(4)] // => ['converged', '1.8462']
 * ```
 */
export function epSpecMethod(model: MethodModel, options: MpSpecOptions = {}): EpSpecMethod {
  return specMethod<EpSpecPath, EpSpecChannels>('ep', model, options, epChannels)
}

/**
 * Variational message passing on a bound spec: the expected-log message of every factor, so each variable's belief is the
 * mean-field distribution that minimises KL(q || p), one sweep per step, with the variational bound on the tape. It applies
 * where every operator of the graph has a variational rule: Gaussian and conjugate models, affine means (a regression on
 * scalar or vector weights, a hierarchy with means that are affine in latents; a defined value is the pushforward of
 * its inputs under the mean field), the probit link by the Albert-Chib augmentation and the logistic link by the Jaakkola
 * bound. `check` names the operators that have none and why (a hard comparison, `greater-than`).
 *
 * @param model - A bound spec.
 * @param options - A name for the method (default `vmp`) and how the plates are compiled (`plates`).
 * @returns The method.
 * @concept variational-message-passing
 * @index estimator Variational message passing on a model spec's factor graph, posterior by site.
 * @example
 * ```ts
 * import { vmpSpecMethod } from 'omai-engine/probprog/inference'
 * import { defineModel } from 'omai-engine/probprog/model'
 * import { beta, bernoulli } from 'omai-engine/probprog/model/dists'
 * import { session } from 'omai-engine/trace'
 * const spec = defineModel('coin', (b) => { b.observe('y', bernoulli({ probs: b.latent('p', beta(1, 1)) }), b.data('y', { dims: ['flip'], support: 'binary' })) })
 * const m = vmpSpecMethod(spec.bind({ y: [1, 1, 0, 1] }))
 * const s = session(m, { steps: 50, mode: 'eager' })
 * Number(m.posterior?.(s.state, s.config).mean('p').data[0]).toFixed(4) // => '0.6667'
 * ```
 */
export function vmpSpecMethod(model: MethodModel, options: MpSpecOptions = {}): VmpSpecMethod {
  return specMethod<VmpSpecPath, VmpSpecChannels>('vmp', model, options, vmpChannels)
}

/**
 * Belief propagation on a bound spec of finite discrete variables: Bernoulli nodes with tables of their parents' states
 * as factors, sum-product messages (exact on a tree, `schedule: 'tree'`), the Bethe estimate of the evidence. Continuous
 * latents are refused with the reason.
 *
 * @param model - A bound spec.
 * @param options - A name for the method (default `bp`) and how the plates are compiled (`plates`).
 * @returns The method.
 * @concept belief-propagation
 * @index estimator Belief propagation on a model spec of Bernoulli nodes, posterior by site.
 * @example
 * ```ts
 * import { bpSpecMethod } from 'omai-engine/probprog/inference'
 * import { defineModel, ops } from 'omai-engine/probprog/model'
 * import { bernoulli } from 'omai-engine/probprog/model/dists'
 * import { session } from 'omai-engine/trace'
 * const spec = defineModel('chain', (b) => {
 *   const rain = b.latent('rain', bernoulli({ probs: 0.3 }))
 *   b.observe('wet', bernoulli({ probs: ops.where(rain, 0.9, 0.1) }), b.data('wet', { support: 'binary' }))
 * })
 * const m = bpSpecMethod(spec.bind({ wet: 1 }))
 * const s = session(m, { config: { schedule: 'tree' }, steps: 20, mode: 'eager' })
 * Number(m.posterior?.(s.state, s.config).mean('rain').data[0]).toFixed(4) // => '0.7941'
 * ```
 */
export function bpSpecMethod(model: MethodModel, options: MpSpecOptions = {}): EpSpecMethod {
  return specMethod<EpSpecPath, EpSpecChannels>('bp', model, options, epChannels)
}
