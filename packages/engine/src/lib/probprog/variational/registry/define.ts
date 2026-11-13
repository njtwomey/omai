/**
 * The constructors of the variational registry, `defineEstimator`, `defineGuide` and `defineInit`, and the table they fill.
 * An entry is a declaration made of data and two functions (`make` and `check`): its name, a summary, what its objective is
 * (`bound`), how it handles discrete latents (`discrete`), whether it needs or has reparameterised draws, its knobs as a
 * `Space`, and a verdict on a model. The constructor checks the declaration when it is built (a name with a space in it, a
 * knob space whose defaults are not members of it, a contradictory pair such as score-function terms on a reparameterised
 * estimator) and returns it frozen, so a wrong entry fails when the module loads and not at the first run. A `Table` holds the
 * entries of one kind by name in the order they were given, refuses a name twice and says what is known when asked for one
 * that is not. The shape follows the factor-operator registry of `message-passing` (`defineOperator`, `collectOperators`).
 */

import { OmaiError } from '../../../base/index.ts'
import { contains, type DictSpace, defaults, type Space } from '../../../space/index.ts'
import type { Tensor, TensorLike } from '../../../tensor/index.ts'
import type { Config } from '../../../trace/index.ts'
import type { InitStrategy } from '../../density.ts'
import type { Verdict } from '../../inference/method.ts'
import type { ModelAnalysis } from '../../inference/model-input.ts'
import type { Model } from '../../primitives.ts'
import type { ElboEstimator } from '../estimators/elbo.ts'
import type { AutoGuide, AutoGuideOptions } from '../guides/guides.ts'
import type { GuideParamsKind } from '../params/spec.ts'

/**
 * What an estimator's objective is, so the tape never calls a non-bound a bound: `lower` (a lower bound on the log evidence
 * in expectation), `upper` (an upper bound on the log evidence that the fit LOWERS: `svi/loss` is the estimate of the bound and
 * `svi/elbo` is minus it, so that larger is better for the loop and its checks, as for every other estimator; the posterior's
 * `logEvidence` is the bound itself, minus the averaged `svi/elbo`), `surrogate` (a loss whose gradient is the ELBO's but whose
 * value is not a bound), `none` (the number is not a bound: the log joint at a mode, a divergence, the Renyi estimate that is
 * maximised for a negative order).
 */
export type Bound = 'lower' | 'upper' | 'surrogate' | 'none'

/**
 * How an entry handles discrete latent sites: `none` (it does not, or has none), `enumerate` (summed out exactly over the
 * states), `score` (score-function terms with a baseline) or `relaxed` (a continuous relaxation).
 */
export type DiscreteHandling = 'none' | 'enumerate' | 'score' | 'relaxed'

/** The fields every entry of the three tables has. */
export interface EntryCommon {
  /** The name in the table (`traceMeanField`, `autoNormal`, `laplace`): no spaces, unique in its table. */
  readonly name: string
  /** One sentence on what it is. */
  readonly summary: string
  /** The knobs the entry owns, as one dict `Space` (a method exposes some or all of them, with its own defaults). */
  readonly knobs: DictSpace
  /** Whether the entry is right for a model, and why not. It does not run anything. */
  readonly check: (analysis: ModelAnalysis) => Verdict
  /** What the table does not say: a caveat, a known defect, the gap that fixes it. */
  readonly note?: string
}

/** What an estimator entry declares (see {@link defineEstimator}). */
export interface EstimatorDeclaration extends EntryCommon {
  /** The exported function that makes the estimator (`traceElbo`), for the docs and the tests. */
  readonly factory: string
  /** What the objective is, or a function of the configuration where it depends on a knob (the Renyi order). */
  readonly bound: Bound | ((config: Config) => Bound)
  /** How it treats the discrete latent sites of the guide (the model's finite ones are enumerated by every estimator but one). */
  readonly discrete: DiscreteHandling
  /** Whether it needs a guide whose sites have reparameterised samplers (pathwise gradients only). */
  readonly reparameterised: boolean
  /** The estimator for a configuration: the knobs of `knobs` by name, any missing one at its default. */
  readonly make: (config: Config) => ElboEstimator
}

/** An estimator entry: the declaration, frozen. */
export interface EstimatorEntry extends EstimatorDeclaration {
  readonly table: 'estimator'
}

/** Inputs a guide may need beyond the program and the configuration (the sites and features of an amortised guide). */
export interface GuideBuildOptions extends AutoGuideOptions {
  readonly sites?: readonly string[]
  readonly input?: () => TensorLike
}

/** What a guide entry declares (see {@link defineGuide}). */
export interface GuideDeclaration extends EntryCommon {
  /** The exported function that makes the guide (`autoNormal`). */
  readonly factory: string
  /**
   * The family of parameters the guide produces (`meanField`, `fullRank`, ..., `encoder`): the kind of typed record its `param`
   * sites make, which `guideSpec` checks them against, so a guide whose parameters do not come out as declared fails when the run
   * starts.
   */
  readonly params?: GuideParamsKind
  /**
   * What the objective is when the guide is fitted with an estimator of its family: `lower` for the families whose draws
   * and log density are exact, `none` for a point mass (its number is the log joint at the mode).
   */
  readonly bound: Bound
  /** How the guide's own discrete sites are handled: `none` when it has none, `enumerate` for a component site. */
  readonly discrete: DiscreteHandling
  /** Whether its continuous sites have reparameterised samplers. */
  readonly reparameterised: boolean
  /**
   * The groups the guide belongs to, each with the guide's place in it, which the method kinds select from (`standard`: the
   * fixed families built from the model alone; `structured`: the families of the structured and flow guides; `laplace`,
   * `mixture`, `amortised`: one each). A method that offers a group lists its guides by place.
   */
  readonly groups: Readonly<Record<string, number>>
  /** What the guide needs beyond the program and the configuration (`sites`, `input`): empty for an automatic guide. */
  readonly needs: readonly string[]
  /** The initialisations (names of the `inits` table other than `random`) that can start the guide. */
  readonly starts: readonly string[]
  /** The natural-gradient family of the guide, where a natural-gradient step applies: `meanField` or `fullRank`. */
  readonly naturalFamily?: 'meanField' | 'fullRank'
  /** The guide for a program and a configuration (and what it needs). */
  readonly make: (program: Model, config: Config, options?: GuideBuildOptions) => AutoGuide<void> | Model
}

/** A guide entry: the declaration, frozen. */
export interface GuideEntry extends GuideDeclaration {
  readonly table: 'guide'
}

/** What an initialisation entry declares (see {@link defineInit}). */
export interface InitDeclaration extends EntryCommon {
  /**
   * The starting parameters (constrained, by name) of a guide for a configuration, or `undefined` to start where the guide's
   * own initialisers put it. Called for a guide that lists the entry in its `starts`.
   */
  readonly start: (program: Model, guide: GuideEntry, config: Config) => Readonly<Record<string, Tensor>> | undefined
  /**
   * A way to place the guide's locations, which the method hands to the guide it builds (`AutoGuideOptions.init`): where it is
   * given, the guide starts each location at what the strategy returns for the site, and the scales at `initScale`. Read by the
   * automatic guides that take it; a guide that does not start as it always did.
   */
  readonly strategy?: () => InitStrategy
}

/** An initialisation entry: the declaration, frozen. */
export interface InitEntry extends InitDeclaration {
  readonly table: 'init'
}

/** The entries of one kind by name, in the order given. */
export interface Table<E extends { readonly name: string }> {
  /** What the entries are (`estimator`, `guide`, `init`), for messages. */
  readonly what: string
  /** The names, in order. */
  readonly names: readonly string[]
  /** The entries, in order. */
  readonly entries: readonly E[]
  /** Whether a name is in the table. */
  has(name: string): boolean
  /** The entry of a name. @throws OmaiError with code `value` listing the names when there is none. */
  get(name: string): E
}

const NAME = /^[A-Za-z][A-Za-z0-9]*$/

function checkCommon(what: string, d: EntryCommon): void {
  if (!NAME.test(d.name))
    throw new OmaiError('value', `${what} '${d.name}': a name is letters and digits, starting with a letter`)
  if (d.summary.trim() === '') throw new OmaiError('value', `${what} '${d.name}': it needs a summary`)
  const defaulted = defaults(d.knobs)
  if (!contains(d.knobs, defaulted))
    throw new OmaiError('value', `${what} '${d.name}': the defaults of its knobs are not members of the knob space`)
}

const freeze = <T extends object>(x: T): Readonly<T> => Object.freeze(x)

/**
 * Declare an estimator of the bound: the entry that goes in the `estimators` table.
 *
 * @param declaration - Name, summary, knobs, `bound`, `discrete`, `reparameterised`, `check` and `make`.
 * @returns The entry.
 * @throws OmaiError with code `value` for a bad name, a missing summary, knob defaults outside the knob space, or a
 *   contradiction (score-function terms on an estimator that needs reparameterised sites).
 * @concept variational-inference
 * @index function Declare an ELBO estimator for the registry: its bound, discrete handling and knobs as data.
 * @example
 * ```ts
 * import { defineEstimator, estimators } from 'omai-engine/probprog/variational'
 * import { dict } from 'omai-engine/space'
 * import { traceElbo } from 'omai-engine/probprog'
 * const entry = defineEstimator({
 *   name: 'mine', summary: 'the plain estimator', factory: 'traceElbo', knobs: dict({}),
 *   check: () => ({ applies: true, reason: 'any model', missing: [] }),
 *   bound: 'lower', discrete: 'score', reparameterised: false, make: () => traceElbo(),
 * })
 * [entry.name, estimators.has('mine'), estimators.get('trace').bound] // => ['mine', false, 'lower']
 * ```
 */
export function defineEstimator(declaration: EstimatorDeclaration): EstimatorEntry {
  checkCommon('estimator', declaration)
  if (declaration.factory.trim() === '')
    throw new OmaiError('value', `estimator '${declaration.name}': it needs the name of its factory`)
  if (declaration.reparameterised && declaration.discrete === 'score')
    throw new OmaiError(
      'value',
      `estimator '${declaration.name}': score-function terms and a requirement of reparameterised sites contradict each other`,
    )
  return freeze({ ...declaration, table: 'estimator' as const })
}

/**
 * Declare a guide family: the entry that goes in the `guides` table.
 *
 * @param declaration - Name, summary, knobs, `bound`, `discrete`, `reparameterised`, groups, what it `needs`, the
 *   initialisations that can `start` it, `check` and `make`.
 * @returns The entry.
 * @throws OmaiError with code `value` for a bad name, a missing summary, knob defaults outside the knob space, no group
 *   for a guide that needs nothing (no method kind could reach it), or a guide with discrete sites that is called reparameterised.
 * @concept variational-inference
 * @index function Declare a guide family for the registry: its bound, groups, knobs and starts as data.
 * @example
 * ```ts
 * import { guides } from 'omai-engine/probprog/variational'
 * [guides.get('autoDelta').bound, guides.get('autoNormal').groups] // => ['none', { standard: 0, structured: 5 }]
 * ```
 */
export function defineGuide(declaration: GuideDeclaration): GuideEntry {
  checkCommon('guide', declaration)
  if (declaration.factory.trim() === '')
    throw new OmaiError('value', `guide '${declaration.name}': it needs the name of its factory`)
  if (Object.keys(declaration.groups).length === 0)
    throw new OmaiError('value', `guide '${declaration.name}': it belongs to no group, so no method could offer it`)
  if (declaration.reparameterised && declaration.discrete !== 'none')
    throw new OmaiError(
      'value',
      `guide '${declaration.name}': a guide with discrete sites has no reparameterised draws`,
    )
  return freeze({ ...declaration, table: 'guide' as const })
}

/**
 * Declare an initialisation: the entry that goes in the `inits` table.
 *
 * @param declaration - Name, summary, knobs, `check` and `start`.
 * @returns The entry.
 * @throws OmaiError with code `value` for a bad name, a missing summary or knob defaults outside the knob space.
 * @concept variational-inference
 * @index function Declare how a guide's parameters start for the registry (random, Laplace).
 * @example
 * ```ts
 * import { inits } from 'omai-engine/probprog/variational'
 * inits.names // => ['random', 'laplace', 'median', 'mean', 'prior']
 * ```
 */
export function defineInit(declaration: InitDeclaration): InitEntry {
  checkCommon('init', declaration)
  return freeze({ ...declaration, table: 'init' as const })
}

/**
 * A table of entries by name, in the order given.
 *
 * @param what - What the entries are, for messages.
 * @param entries - The entries.
 * @returns The table.
 * @throws OmaiError with code `value` when two entries have one name.
 * @example
 * ```ts
 * import { defineTable } from 'omai-engine/probprog/variational'
 * defineTable('thing', [{ name: 'a' }, { name: 'b' }]).names // => ['a', 'b']
 * ```
 */
export function defineTable<E extends { readonly name: string }>(what: string, entries: readonly E[]): Table<E> {
  const byName = new Map<string, E>()
  for (const e of entries) {
    if (byName.has(e.name)) throw new OmaiError('value', `${what} table: two entries are named '${e.name}'`)
    byName.set(e.name, e)
  }
  return freeze({
    what,
    names: freeze([...byName.keys()]),
    entries: freeze([...entries]),
    has: (name: string) => byName.has(name),
    get: (name: string): E => {
      const e = byName.get(name)
      if (e === undefined)
        throw new OmaiError('value', `no ${what} called '${name}' (known: ${[...byName.keys()].join(', ')})`)
      return e
    },
  })
}

/**
 * A knob `Space` with some of its fields replaced, for a method that offers an entry's knob with its own default or range.
 *
 * @param space - The entry's knob.
 * @param changes - The fields to replace.
 * @returns The refined space.
 * @example
 * ```ts
 * import { refine } from 'omai-engine/probprog/variational'
 * import { int } from 'omai-engine/space'
 * refine(int(1, 256, { default: 1 }), { default: 5 }).default // => 5
 * ```
 */
export function refine<S extends Space>(space: S, changes: Partial<S>): S {
  return { ...space, ...changes }
}

/**
 * The knobs of an entry that a method offers, in the order the method lists them, each refined where the method gives it
 * another default, range or text: the way a method takes an entry's knobs without declaring them again.
 *
 * @param entry - The entry (an estimator, a guide or an init).
 * @param names - The knobs to offer, in order.
 * @param changes - Per knob, the fields to replace.
 * @returns The knob spaces by name.
 * @throws OmaiError with code `value` for a name that is not a knob of the entry.
 * @example
 * ```ts
 * import { estimators, exposeKnobs } from 'omai-engine/probprog/variational'
 * exposeKnobs(estimators.get('renyi'), ['alpha'], { alpha: { default: 0.5 } })['alpha']?.default // => 0.5
 * ```
 */
export function exposeKnobs(
  entry: EntryCommon,
  names: readonly string[],
  changes: Readonly<Record<string, Partial<Space>>> = {},
): Record<string, Space> {
  const out: Record<string, Space> = {}
  for (const name of names) {
    const space = entry.knobs.spaces[name]
    if (space === undefined) throw new OmaiError('value', `'${entry.name}' has no knob '${name}'`)
    out[name] = { ...space, ...(changes[name] ?? {}) } as Space
  }
  return out
}
