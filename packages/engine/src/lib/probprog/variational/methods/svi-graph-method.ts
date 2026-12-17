/**
 * `svi-graph`: stochastic natural-gradient variational inference over the factor graph a model spec compiles to. The spec is
 * compiled with its plates expanded, the variables are split into global ones (the sites that do not have the chosen plate
 * dimension: the means, rates and mixing weights) and local ones (the sites that do: a group effect, a topic assignment, the
 * linear predictor of a row), and each step updates the local variables of a minibatch of rows by their variational message
 * rules and the global ones by a natural-gradient step of rate `(t + tau)^(-kappa)` (Hoffman et al. 2013), as
 * `stochasticVmpAlgorithm` of `omai-engine/message-passing` does on the graph. The model must be conjugate-exponential in
 * the sense that every factor has an exact or bound variational message rule; a factor with only a numeric one, or none, is
 * refused by name, with what to run instead.
 */

import { OmaiError } from '../../../base/index.ts'
import {
  type CompiledGraph,
  type GraphPartition,
  partitionGraph,
  randomLocalStart,
  type StochasticVmpState,
  type SviGraphSchedule,
  stochasticVmpAlgorithm,
  stochasticVmpLocals,
} from '../../../message-passing/index.ts'
import { foldIn, type Key } from '../../../random/index.ts'
import { choice, dict, int, real } from '../../../space/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Config,
  type Contract,
  channelSources,
  defineContract,
  derived,
  Log,
  type ObservableMethod,
  type RealSteps,
  type StepContext,
  stepChannels,
} from '../../../trace/index.ts'
import {
  guard,
  isProgramAnalysis,
  type MethodModel,
  type ModelAnalysis,
  no,
  num,
  type Prepared,
  posteriorJson,
  prepare,
  yes,
} from '../../inference/_support.ts'
import { defineInferenceMethod, type InferenceMethod, type Verdict } from '../../inference/method.ts'
import { factorGraphPosterior } from '../../model/factor-graph/readback.ts'
import type { SiteLayout } from '../../model/factor-graph/types.ts'
import { siteOfId } from '../../model/ids.ts'
import type { Posterior } from '../../posterior.ts'

/** The paths `svi-graph` logs. */
export type SviGraphPath = 'svi/elbo' | 'svi/loss' | 'svi/rate' | 'svi/globalChange' | 'svi/snapshot'

const FIX = 'use svi (a guide on the unconstrained scale) or svi-natural'

/** The plate to minibatch over when none is chosen: the first dimension of the observed site with the most elements. */
function autoPlate(sites: readonly SiteLayout[]): string | undefined {
  let best: { readonly dim: string; readonly size: number } | undefined
  for (const s of sites) {
    if (s.kind !== 'observed' || s.dims.length === 0) continue
    const size = s.shape.reduce((a, b) => a * b, 1)
    if (best === undefined || size > best.size) best = { dim: s.dims[0] as string, size }
  }
  return best?.dim
}

/** The names of the global variables for a plate: the unobserved variables whose site has no such dimension. */
function globalsFor(prepared: Prepared, graph: CompiledGraph, plate: string): readonly string[] {
  const sites = new Map(prepared.compiled.sites.map((s) => [s.site, s] as const))
  return graph.variables.flatMap((v) => {
    if (v.observed !== undefined) return []
    const layout = sites.get(siteOfId(v.name))
    return layout?.dims.includes(plate) === true ? [] : [v.name]
  })
}

interface Structure {
  readonly plate: string
  readonly globals: readonly string[]
  readonly partition: GraphPartition
}

/** The split of a prepared model into rows and globals, or why there is none. */
function structureOf(prepared: Prepared, graph: CompiledGraph, chosen: string): Structure | string {
  const plate = chosen === 'auto' ? autoPlate(prepared.compiled.sites) : chosen
  if (plate === undefined) return 'no observed site is over a dimension, so there is no plate of rows to minibatch'
  const globals = globalsFor(prepared, graph, plate)
  try {
    const partition = partitionGraph(graph, globals, { complete: true })
    if (partition.rows.length < 2)
      return `the plate ${plate} has ${partition.rows.length === 0 ? 'no local variable' : 'one row'}: there is nothing to take a minibatch of`
    // The algorithm checks the rest (a global with no prior of its own).
    stochasticVmpAlgorithm(graph, { globals, complete: true })
    return { plate, globals, partition }
  } catch (e) {
    const text = e instanceof Error ? e.message.replace(/^stochastic vmp: /, '') : String(e)
    return text.includes('no rows to sample')
      ? `every latent is shared across the plate ${plate}: there is no local variable per row to update on a minibatch`
      : text
  }
}

/**
 * The verdict of `svi-graph` on a prepared model: a factor graph that compiles, a variational message rule for every factor (an
 * exact or a bound one: a factor with a numeric rule only is not conjugate, and one with none cannot send a message), and a plate
 * whose rows are independent given the globals.
 */
function verdictOf(prepared: Prepared | undefined, chosen: string, analysis?: ModelAnalysis): Verdict {
  if (analysis !== undefined && !isProgramAnalysis(analysis)) {
    if (!analysis.hasLikelihood)
      return no(
        'the model has no observed node: it is a density with no data, so there are no rows to take a minibatch of',
        ['observed nodes'],
        FIX,
      )
    const scan = analysis.scans[0]
    if (scan !== undefined)
      return no(
        `the recurrence '${scan.name}' (a scan of ${scan.family} states${scan.emissions.length > 0 ? ` read by ${scan.emissions.map((e) => `'${e}'`).join(', ')}` : ''}) ties each step to the one before, so the rows are not independent given the globals and a minibatch of them is not a sample`,
        ['independent rows given the globals'],
        FIX,
      )
  }
  if (prepared === undefined)
    return no(
      'svi-graph runs on a model spec: a closure program has no factor graph (lifting a program to a spec is not provided)',
      ['a model spec'],
      'write the model with defineModel, or use svi',
    )
  if (prepared.graph === undefined) {
    const reason = prepared.failure ?? prepared.compiled.issues.map((i) => `${i.node}: ${i.reason}`).join('; ')
    return no(`the factor graph does not compile: ${reason}`, ['a valid factor graph'], FIX)
  }
  for (const f of prepared.graph.factors) {
    const op = f.operator
    const why = op.unsupported?.('vmp', f.params) ?? op.noRule?.vmp
    if (op.vmp === undefined || why !== undefined)
      return no(
        `the factor ${f.id} (${op.name}) has no variational message rule${why === undefined ? '' : `: ${why}`}, so its conjugacy cannot be used`,
        ['variational message rules'],
        FIX,
      )
    if (op.support.vmp === 'numeric')
      return no(
        `the factor ${f.id} (${op.name}) has only a numeric variational rule (a quadrature of its expected log): it is not a conjugate-exponential factor, so a step of the natural parameters from a minibatch is not exact`,
        ['conjugate-exponential factors'],
        FIX,
      )
  }
  const s = structureOf(prepared, prepared.graph, chosen)
  if (typeof s === 'string') return no(s, ['independent rows given the globals'], FIX)
  const bound = prepared.graph.factors.filter((f) => f.operator.support.vmp === 'bound')
  return yes(
    `${s.partition.rows.length} rows over the plate ${s.plate}, ${s.globals.length} global variables, ${s.partition.globalFactors.length} global factors${
      bound.length > 0
        ? `; ${bound.length} factors have a bound rule (${[...new Set(bound.map((f) => f.operator.name))].join(', ')})`
        : ''
    }`,
  )
}

/** What SVI on a factor graph can report. */
export interface SviGraphChannels {
  readonly 'svi/elbo': RealSteps
  readonly 'svi/loss': RealSteps
  readonly 'svi/rate': RealSteps
  readonly 'svi/globalChange': RealSteps
}

const graphChannels: ChannelTable<SviGraphChannels> = {
  'svi/elbo': stepChannels.real(
    'the full-data variational lower bound at the state, from a local pass over every row',
    'higher',
  ),
  'svi/loss': stepChannels.real('minus the bound', 'lower'),
  'svi/rate': stepChannels.real('the rate of the natural-gradient step of the global beliefs'),
  'svi/globalChange': stepChannels.real('the largest change of a global belief over the step', 'lower'),
}

/**
 * Stochastic natural-gradient variational inference over the factor graph of a model spec (gap 23 of the audit: variational
 * message passing and SVI joined). The local variables of a minibatch of rows are updated exactly by the variational message
 * rules given the global beliefs, and the global variables take a natural-gradient step of rate `(t + tau)^(-kappa)` toward
 * the prior messages plus `N / B` times the messages of the rows (Hoffman et al. 2013). The fixed point is that of batch
 * variational message passing; with `batch` 0 (the whole data), `schedule: 'unit'` and one local sweep a step is one sweep of it.
 * The posterior is read after a local pass over every row, so it has every site, with the variational bound (the lower
 * bound of the batch algorithm, at the state). Knobs: the `plate` the rows are the indices of (default: the first dimension of the
 * largest observed site), the `batch` (0: all), `tau`, `kappa`, `schedule` (`robbins-monro`, `constant`, `unit`), `localSweeps`, how
 * often the full-data bound is evaluated, and a stopping tolerance. `check` names the first factor that has no exact variational rule.
 *
 * @param model - A bound spec.
 * @param options - A name for the method (default `svi-graph`).
 * @returns The method.
 * @concept variational-inference
 * @index estimator Stochastic natural-gradient VI over a spec's factor graph: exact local messages, global Robbins-Monro steps.
 * @example
 * ```ts
 * import { graphSviMethod } from 'omai-engine/probprog/inference'
 * import { defineModel } from 'omai-engine/probprog/model'
 * import { normal } from 'omai-engine/probprog/model/dists'
 * import { session } from 'omai-engine/trace'
 * const spec = defineModel('hier', (b) => {
 *   const group = b.range('group')
 *   const mu = b.latent('mu', normal(0, 3))
 *   const theta = b.latent('theta', normal(mu, 1), { dims: [group] })
 *   b.observe('y', normal(theta, 0.5), b.data('y', { dims: [group] }))
 * })
 * const m = graphSviMethod(spec.bind({ y: [1, 2, 3, 2] }))
 * const s = session(m, { steps: 200, mode: 'eager', config: { batch: 2, localSweeps: 1 } })
 * Math.abs(Number(m.posterior?.(s.state, s.config).mean('mu').data[0]) - 2) < 0.4 // => true
 * ```
 */
export function graphSviMethod(
  model: MethodModel,
  options: { readonly name?: string } = {},
): ObservableMethod<InferenceMethod<StochasticVmpState, Config, SviGraphPath, ModelAnalysis>, SviGraphChannels> {
  const name = options.name ?? 'svi-graph'
  const prepared = prepare(model, 'expand', false, false)
  const dims = [...new Set(prepared?.compiled.sites.flatMap((s) => s.dims) ?? [])]
  const check = (a: ModelAnalysis): Verdict => verdictOf(prepared, 'auto', a)
  const ensure = guard(name, model, check)
  const structureFor = (config: Config): Structure => {
    if (prepared?.graph === undefined) throw new OmaiError('value', `${name}: ${verdictOf(prepared, 'auto').reason}`)
    const s = structureOf(prepared, prepared.graph, String(config['plate'] ?? 'auto'))
    if (typeof s === 'string') throw new OmaiError('value', `${name}: ${s}`)
    return s
  }
  const optionsOf = (config: Config, s: Structure, key: Key) => ({
    globals: s.globals,
    complete: true,
    ...(config['start'] === 'random'
      ? { initial: randomLocalStart(prepared?.graph as CompiledGraph, s.partition, foldIn(key, 1)) }
      : {}),
    batch: num(config, 'batch'),
    tau: num(config, 'tau'),
    kappa: num(config, 'kappa'),
    schedule: config['schedule'] as SviGraphSchedule,
    localSweeps: num(config, 'localSweeps'),
    elboEvery: num(config, 'elboEvery'),
    tol: num(config, 'tol'),
  })
  const posterior = (state: StochasticVmpState, config: Config): Posterior => {
    const s = structureFor(config)
    const graph = prepared?.graph as CompiledGraph
    const settled = stochasticVmpLocals(graph, s.partition, state, 2 * num(config, 'localSweeps') + 5)
    const tol = num(config, 'tol')
    return factorGraphPosterior(prepared?.compiled as never, graph, settled, {
      engine: name,
      rule: 'vmp',
      status: tol > 0 && state.change < tol ? 'converged' : 'completed',
    })
  }
  const method = defineInferenceMethod<StochasticVmpState, Config, SviGraphChannels, SviGraphPath, ModelAnalysis>(
    {
      name,
      family: 'variational',
      description:
        'stochastic natural-gradient VI over a spec factor graph: exact local messages on a minibatch, global steps by a Robbins-Monro rate',
      config: dict({
        plate: choice(['auto', ...dims], {
          default: 'auto',
          label: 'plate',
          description:
            'the dimension whose indices are the rows of a minibatch (auto: the first dimension of the largest observed site)',
        }),
        start: choice(['random', 'flat'], {
          default: 'random',
          label: 'start',
          description:
            'random: independent normal log weights as the first responsibilities of the discrete local variables (breaks the symmetry of a mixture or a topic model; no effect without them); flat: every component alike',
        }),
        batch: int(0, 1_000_000, {
          default: 0,
          label: 'minibatch',
          description:
            'rows per step (0: all of them, which is batch variational message passing at the scheduled rate)',
        }),
        tau: real(0.01, 10_000, {
          log: true,
          default: 1,
          label: 'delay',
          description: 'added to the step before the power of the rate (1: the first rate is one)',
        }),
        kappa: real(0, 1, {
          default: 0.7,
          label: 'forgetting',
          description: 'the exponent of the Robbins-Monro rate (0.5 to 1 for convergence)',
        }),
        schedule: choice(['robbins-monro', 'constant', 'unit'], {
          default: 'robbins-monro',
          label: 'rate schedule',
          description:
            '(t + delay)^-forgetting, a constant 1 / delay, or one (a step moves to the minibatch target: CAVI on the whole data)',
        }),
        localSweeps: int(1, 100, {
          default: 5,
          label: 'local sweeps',
          description:
            'sweeps of the local messages of the rows of the batch per step (one is exact for rows whose variables do not interact)',
        }),
        elboEvery: int(0, 1_000_000, {
          default: 10,
          label: 'bound every',
          description: 'evaluate the full-data bound (a local pass over every row) every this many steps (0: never)',
        }),
        tol: real(0, 1, {
          default: 0,
          label: 'tolerance',
          description:
            'stop when no global belief moves more than this in a step (0: never; meaningful with the whole data as the batch)',
        }),
      }),
      check,
      posterior,
      defaults: { 'svi/elbo': Log(), 'svi/globalChange': Log() },
      contract: (config): Contract<StochasticVmpState, SviGraphPath> =>
        defineContract({
          ...channelSources(graphChannels, {
            'svi/elbo': { quantity: 'objective' },
            'svi/rate': { quantity: 'step' },
            'svi/globalChange': { quantity: 'change' },
          }),
          'svi/snapshot': derived<StochasticVmpState>({
            cost: 'dear',
            description: 'the variational posterior of the state as JSON',
            compute: (s) => posteriorJson(posterior(s, config)),
          }),
        }),
      make: (config, key) => {
        ensure()
        const s = structureFor(config)
        // Widened: the wrapper logs paths of its own beside the engine's.
        const inner: Algorithm<StochasticVmpState> = stochasticVmpAlgorithm(
          prepared?.graph as CompiledGraph,
          optionsOf(config, s, key),
        )
        const alg: Algorithm<StochasticVmpState, SviGraphPath> = {
          ...inner,
          init: () => inner.init(foldIn(key, 0)),
          step: (state: StochasticVmpState, ctx: StepContext<SviGraphPath>) => {
            const next = inner.step(state, ctx as never)
            if (Number.isFinite(next.elbo) && next.elbo !== state.elbo) {
              ctx.log('svi/elbo', next.elbo)
              ctx.log('svi/loss', -next.elbo)
            }
            if (Number.isFinite(next.rate)) ctx.log('svi/rate', next.rate)
            if (Number.isFinite(next.change)) ctx.log('svi/globalChange', next.change)
            return next
          },
        }
        return alg
      },
    },
    graphChannels,
  )
  return method
}
