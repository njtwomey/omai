/**
 * `svi-collapsed`: collapsed variational inference (Teh, Newman and Welling 2006) on the factor graph of a spec with a Dirichlet,
 * categorical latent: a label per token whose weights have a Dirichlet prior per group and whose word is a categorical lookup of
 * a Dirichlet row per component (a mixture is one group, a topic model one per document). The compiled graph is read for that
 * structure (the Dirichlet prior of each group and of each component, the label of each token with its `discrete` factor and its
 * `gate` lookup), the engine `collapsedMixtureAlgorithm` runs on it with the weights, and by default the word distributions too,
 * integrated out, and the posterior is read back by site in the spec's shapes. A model without that structure is refused
 * with what is missing.
 */

import { OmaiError } from '../../../base/index.ts'
import {
  type CompiledGraph,
  klqpProjection,
  type MpState,
  messagePassingAlgorithm,
  messagePassingSettings,
  vmpDefaults,
} from '../../../message-passing/index.ts'
import { foldIn, key as makeKey } from '../../../random/index.ts'
import { choice, dict, real } from '../../../space/index.ts'
import { add, asTensor, log, matmul, maximum, oneHot, sub, toArray, transpose } from '../../../tensor/index.ts'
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
  type MethodModel,
  type ModelAnalysis,
  no,
  type Prepared,
  posteriorJson,
  prepare,
  yes,
} from '../../inference/_support.ts'
import { defineInferenceMethod, type InferenceMethod, type Verdict } from '../../inference/method.ts'
import { factorGraphPosterior } from '../../model/factor-graph/readback.ts'
import { definePosterior, type Posterior } from '../../posterior.ts'
import {
  collapsedMixtureAlgorithm,
  type DirichletMixture,
  type MixtureData,
  type MixtureState,
  mixtureBounds,
} from '../engines/collapsed.ts'

/** The paths `svi-collapsed` logs. */
export type CollapsedPath = 'svi/elbo' | 'svi/loss' | 'svi/change' | 'svi/snapshot'

const FIX = 'use svi-graph (a conjugate model with rows) or svi'

/** What the compiled graph says of a Dirichlet, categorical latent: the model and tokens for the engine and the variables they came from. */
interface Recognised {
  readonly model: DirichletMixture
  readonly data: MixtureData
  /** The graph variable of each token's label, of each group's weights and of each component's words. */
  readonly labels: readonly number[]
  readonly weights: readonly number[]
  readonly words: readonly number[]
  readonly vocabulary: number
  readonly beta: readonly (readonly number[])[]
}

const nameOf = (g: CompiledGraph, i: number): string => g.variables[i]?.name ?? `variable ${i}`

/** The natural parameters of the prior factor of a variable (the Dirichlet's `alpha - 1`), or why it has none. */
function priorOf(g: CompiledGraph, v: number): readonly number[] | string {
  const own = (g.variables[v] as CompiledGraph['variables'][number]).edges
    .map((e) => g.factors[(g.edges[e] as CompiledGraph['edges'][number]).factor] as CompiledGraph['factors'][number])
    .filter((f) => f.operator.name === 'prior')
  const eta = own[0]?.params['eta']
  return own.length === 1 && Array.isArray(eta) ? (eta as number[]) : `${nameOf(g, v)} has no single prior factor`
}

/** Read the graph for the structure, or say what is missing. */
function recognise(g: CompiledGraph): Recognised | string {
  const gates = g.factors.filter((f) => f.operator.name === 'gate')
  if (gates.length === 0)
    return 'the model has no Dirichlet, categorical latent: no label whose word is a lookup of a Dirichlet row (a `gate` over discrete branches), so there is nothing to collapse'
  const labels: number[] = []
  const x: number[] = []
  const groupOf: number[] = []
  const weights: number[] = []
  let words: readonly number[] | undefined
  for (const f of gates) {
    const [zp, wp, ...rest] = f.ports
    const z = zp?.variable
    const w = wp?.variable
    const branches = f.params['branches']
    const flat =
      Array.isArray(branches) &&
      branches.every((b, k) => {
        const spec = b as { operator?: string; args?: readonly number[] }
        return spec.operator === 'discrete' && spec.args?.[0] === 0 && spec.args?.[1] === k + 1
      })
    if (z === undefined || w === undefined || zp?.edge === undefined || zp.edge < 0 || !flat)
      return `the factor ${f.id} is a gate that does not choose a categorical word by a discrete label (the Dirichlet rows of the components)`
    const wv = g.variables[w] as CompiledGraph['variables'][number]
    if (typeof wv.observed !== 'number' || wv.family.kind !== 'discrete')
      return `the word of ${f.id} (${nameOf(g, w)}) is not an observed category`
    const rows = rest.map((p) => p.variable as number)
    if (words === undefined) words = rows
    else if (rows.length !== words.length || rows.some((r, k) => r !== words?.[k]))
      return `the gate ${f.id} chooses among other Dirichlet rows than the first gate does: the components are not shared by the tokens`
    const zv = g.variables[z] as CompiledGraph['variables'][number]
    const discrete = zv.edges
      .map((e) => g.factors[(g.edges[e] as CompiledGraph['edges'][number]).factor] as CompiledGraph['factors'][number])
      .filter((q) => q.operator.name === 'discrete')
    const other = zv.edges.length - discrete.length - 1
    const theta = discrete[0]?.ports[1]?.variable
    if (discrete.length !== 1 || other !== 0 || theta === undefined || discrete[0]?.ports[0]?.variable !== z)
      return `the label ${zv.name} has a factor besides its Dirichlet weights and the gate that reads it, so its update is not the collapsed one`
    if (g.variables[theta]?.family.kind !== 'dirichlet') return `the weights of ${zv.name} are not a Dirichlet variable`
    if (!weights.includes(theta)) weights.push(theta)
    labels.push(z)
    x.push(wv.observed)
    groupOf.push(weights.indexOf(theta))
  }
  const rows = words as readonly number[]
  const priors = [...weights, ...rows].map((v) => priorOf(g, v))
  const bad = priors.find((p): p is string => typeof p === 'string')
  if (bad !== undefined) return bad
  const alphas = weights.map((v) => (priorOf(g, v) as number[]).map((e) => e + 1))
  const alpha0 = alphas[0] as number[]
  if (alphas.some((a) => a.some((v, k) => Math.abs(v - (alpha0[k] as number)) > 1e-12)))
    return 'the groups have different Dirichlet priors on their weights: the engine shares one'
  const beta = rows.map((v) => (priorOf(g, v) as number[]).map((e) => e + 1))
  const firstWord = gates[0]?.ports[1]?.variable
  const vocabulary = g.variables[firstWord ?? -1]?.family.size ?? 0
  if (beta.some((r) => r.length !== vocabulary))
    return 'a Dirichlet row of the components is not over the words of the tokens'
  if (alpha0.length !== rows.length) return 'the weights are not over the components the gate chooses among'
  return {
    model: { components: rows.length, alpha: alpha0, emission: { kind: 'categorical', vocabulary, beta } },
    data: { x, group: groupOf },
    labels,
    weights,
    words: rows,
    vocabulary,
    beta,
  }
}

function verdictOf(prepared: Prepared | undefined): Verdict {
  if (prepared === undefined)
    return no(
      'svi-collapsed runs on a model spec: a closure program has no factor graph',
      ['a model spec'],
      'write the model with defineModel, or use svi',
    )
  if (prepared.graph === undefined) {
    const reason = prepared.failure ?? prepared.compiled.issues.map((i) => `${i.node}: ${i.reason}`).join('; ')
    return no(`the factor graph does not compile: ${reason}`, ['a valid factor graph'], FIX)
  }
  const r = recognise(prepared.graph)
  if (typeof r === 'string') return no(r, ['a Dirichlet, categorical latent'], FIX)
  return yes(
    `${r.labels.length} tokens in ${r.weights.length} groups, ${r.model.components} components over ${(r.model.emission as { vocabulary: number }).vocabulary} words`,
  )
}

/** What collapsed variational inference can report. */
export interface CollapsedChannels {
  readonly 'svi/elbo': RealSteps
  readonly 'svi/loss': RealSteps
  readonly 'svi/change': RealSteps
}

const collapsedChannels: ChannelTable<CollapsedChannels> = {
  'svi/elbo': stepChannels.real(
    'the exact collapsed lower bound over the labels (the weights-collapsed one with collapse: weights)',
    'higher',
  ),
  'svi/loss': stepChannels.real('minus the bound', 'lower'),
  'svi/change': stepChannels.real('the largest change of a label probability over the step', 'lower'),
}

/**
 * Collapsed variational inference on the factor graph of a model spec with a Dirichlet, categorical latent (a mixture of
 * categorical emissions, a topic model): the weights of each group are integrated out, and with `collapse: 'all'` (default) the word
 * distributions of the components too, and each token's label has its own categorical variational distribution (CVB0, Teh et
 * al. 2006; Asuncion et al. 2009). The bound on the tape is the exact collapsed bound over the labels, which is above the mean-field
 * bound of the same labels. The posterior has the labels' marginals, the Dirichlet posteriors of the weights and of the components
 * at the expected counts, and the collapsed bound as its log evidence. `check` says what the model lacks when it is not one (the
 * lookup of Dirichlet rows by a label, a factor besides the two on the label, different priors on the groups).
 *
 * @param model - A bound spec.
 * @param options - A name for the method (default `svi-collapsed`).
 * @returns The method.
 * @concept variational-inference
 * @index estimator Collapsed variational inference (CVB0) on a spec's Dirichlet-categorical latent: weights and word distributions integrated out.
 * @example
 * ```ts
 * import { collapsedSviMethod } from 'omai-engine/probprog/inference'
 * import { ldaLite } from 'omai-engine/probprog/models'
 * import { toFlat } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const m = collapsedSviMethod(ldaLite.bound())
 * const s = session(m, { steps: 300, mode: 'eager', config: { start: 'uniform' } })
 * toFlat(m.posterior?.(s.state, s.config).mean('z')).length // => 15
 * ```
 */
export function collapsedSviMethod(
  model: MethodModel,
  options: { readonly name?: string } = {},
): ObservableMethod<InferenceMethod<MixtureState, Config, CollapsedPath, ModelAnalysis>, CollapsedChannels> {
  const name = options.name ?? 'svi-collapsed'
  const prepared = prepare(model, 'expand', false, false)
  const check = (): Verdict => verdictOf(prepared)
  const ensure = guard(name, model, check)
  const found = (): Recognised => {
    const r = prepared?.graph === undefined ? 'a closure program has no factor graph' : recognise(prepared.graph)
    if (typeof r === 'string') throw new OmaiError('value', `${name}: ${r}`)
    return r
  }
  const posterior = (state: MixtureState, config: Config): Posterior => {
    const g = prepared?.graph as CompiledGraph
    const r = found()
    const collapse = config['collapse'] === 'weights' ? 'weights' : 'all'
    // The beliefs the engine's counts stand for, written as messages of the graph: log gamma on each label, alpha + n - 1 on the weights
    // of each group and beta + n - 1 on the words of each component; the site readers of the compiler then give the posterior by site.
    const base = messagePassingAlgorithm(g, messagePassingSettings(klqpProjection, vmpDefaults, {})).init(makeKey(0))
    const messages = base.messages.map((m) => [...m])
    const put = (variable: number, eta: readonly number[]): void => {
      const v = g.variables[variable] as CompiledGraph['variables'][number]
      v.edges.forEach((e, k) => {
        messages[e] = k === 0 ? [...eta] : [...v.family.flat]
      })
    }
    const gamma = state.gamma
    const vocabulary = r.vocabulary
    const groups = r.weights.length
    // Dirichlet natural parameters are alpha - 1: the prior's plus the expected counts of each group and of each component.
    const weightEta = toArray(
      add(
        matmul(transpose(oneHot(asTensor(r.data.group as never, 'int32'), groups)), gamma),
        sub(asTensor(r.model.alpha as never), 1),
      ),
    ) as number[][]
    const wordEta = toArray(
      add(
        matmul(transpose(gamma), oneHot(asTensor(r.data.x as never, 'int32'), vocabulary)),
        sub(asTensor(r.beta as never), 1),
      ),
    ) as number[][]
    const logGamma = toArray(log(maximum(gamma, 1e-300))) as number[][]
    for (const [i, z] of r.labels.entries()) put(z, logGamma[i] as number[])
    for (const [d, theta] of r.weights.entries()) put(theta, weightEta[d] as number[])
    for (const [k, phi] of r.words.entries()) put(phi, wordEta[k] as number[])
    const mp: MpState = { ...base, messages }
    const own = factorGraphPosterior(prepared?.compiled as never, g, mp, {
      engine: name,
      rule: 'vmp',
      status: 'completed',
    })
    const bounds = mixtureBounds(r.model, r.data, gamma)
    const bound = collapse === 'all' ? bounds.collapsed : bounds.weightsCollapsed
    return definePosterior({
      form: 'variational',
      engine: name,
      sites: own.sites,
      status: 'completed',
      marginals: Object.fromEntries(own.sites.map((s) => [s, own.marginal(s)])),
      ...(Number.isFinite(bound) ? { logEvidence: { value: bound, method: `collapsed-bound (${collapse})` } } : {}),
      diagnostics: {
        ...own.diagnostics,
        meanFieldBound: bounds.meanField,
        entropy: bounds.entropy,
        change: Number.isFinite(state.change) ? state.change : null,
      },
    })
  }
  const method = defineInferenceMethod<MixtureState, Config, CollapsedChannels, CollapsedPath, ModelAnalysis>(
    {
      name,
      family: 'variational',
      description:
        'collapsed variational inference (CVB0) on the Dirichlet, categorical latent of a spec: weights and word distributions integrated out',
      config: dict({
        collapse: choice(['all', 'weights'], {
          default: 'all',
          label: 'collapse',
          description:
            'integrate out the weights of each group and the word distributions of the components (all), or the weights only (the words keep a mean-field distribution)',
        }),
        start: choice(['random', 'uniform'], {
          default: 'random',
          label: 'start',
          description:
            'random: softmax of normal noise as the first label probabilities (breaks the symmetry of the components); uniform: every component alike',
        }),
        damping: real(0, 0.95, {
          default: 0.3,
          label: 'damping',
          description: 'the share of the old label probabilities kept at each update',
        }),
        tol: real(0, 1, {
          default: 1e-8,
          label: 'tolerance',
          description: 'stop when no label probability moves more than this',
        }),
      }),
      check,
      posterior,
      defaults: { 'svi/elbo': Log(), 'svi/change': Log() },
      contract: (config): Contract<MixtureState, CollapsedPath> =>
        defineContract({
          ...channelSources(collapsedChannels, {
            'svi/elbo': { quantity: 'objective' },
            'svi/change': { quantity: 'change' },
          }),
          'svi/snapshot': derived<MixtureState>({
            cost: 'dear',
            description: 'the variational posterior of the state as JSON',
            compute: (s) => posteriorJson(posterior(s, config)),
          }),
        }),
      make: (config, key) => {
        ensure()
        const r = found()
        // The engine writes its own names beside the method’s paths: the method takes it with its names left open.
        const inner: Algorithm<MixtureState> = collapsedMixtureAlgorithm(r.model, r.data, {
          collapse: config['collapse'] === 'weights' ? 'weights' : 'all',
          start: config['start'] === 'uniform' ? 'uniform' : 'random',
          damping: typeof config['damping'] === 'number' ? config['damping'] : 0.3,
          tol: typeof config['tol'] === 'number' ? config['tol'] : 1e-8,
        })
        const alg: Algorithm<MixtureState, CollapsedPath> = {
          ...inner,
          init: () => inner.init(foldIn(key, 0)),
          step: (state: MixtureState, ctx: StepContext<CollapsedPath>) => {
            const next = inner.step(state, ctx as never)
            if (Number.isFinite(next.bound)) {
              ctx.log('svi/elbo', next.bound)
              ctx.log('svi/loss', -next.bound)
            }
            if (Number.isFinite(next.change)) ctx.log('svi/change', next.change)
            return next
          },
        }
        return alg
      },
    },
    collapsedChannels,
  )
  return method
}
