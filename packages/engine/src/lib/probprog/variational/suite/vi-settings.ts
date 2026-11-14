/**
 * The settings of the variational suite: one choice of estimator, guide, optimiser and initialisation with its knobs and its
 * budget, or one method kind (natural-gradient SVI, Pathfinder, Laplace, VMP) with its configuration. They are read from the
 * registry and never kept as a list: `viSettings('default')` applies a few rules to the tables (every estimator with the
 * mean-field guide; every other guide with the estimator its declaration prefers; the full-rank guide with sticking the landing;
 * the other optimisers with the mean-field guide; the Laplace start; the method kinds that are not a pair), so a new entry of
 * a table appears in the grid when it is added, and `viSettings('all')` is every pair of an automatic guide and an estimator
 * that the entries' own declarations allow, at the default optimiser. Budgets are small and fixed so that the matrix is fast.
 * `viSettingRefusal` is the pair rule: what the declarations say about a guide and an estimator together.
 */

import { OmaiError } from '../../../base/index.ts'
import { optimisers } from '../../../optim/index.ts'
import type { SpaceValue } from '../../../space/index.ts'
import type { Config } from '../../../trace/index.ts'
import { methodKinds } from '../../inference/index.ts'
import { estimators } from '../registry/estimators.ts'
import { guides } from '../registry/guides.ts'
import { inits } from '../registry/inits.ts'

/**
 * The family of distributions a setting fits, which the targets' expectations select by: `mean-field` (independent
 * coordinates), `full-rank`, `low-rank`, `point` (a point mass, no spread), `flow`, `structured`, `mixture`, `laplace` (a point
 * fit followed by a Gaussian of the curvature), `amortised`, `pathfinder` (Gaussians along a quasi-Newton path, reweighted).
 */
export type ViFamily =
  | 'mean-field'
  | 'full-rank'
  | 'low-rank'
  | 'point'
  | 'flow'
  | 'structured'
  | 'mixture'
  | 'laplace'
  | 'amortised'
  | 'pathfinder'

/**
 * The family of each guide of the registry. A test holds that every guide of the table has one, so adding a guide makes the
 * suite ask for its family.
 */
export const viFamilyOfGuide: Readonly<Record<string, ViFamily>> = {
  autoNormal: 'mean-field',
  autoMultivariateNormal: 'full-rank',
  autoLowRankMultivariateNormal: 'low-rank',
  autoDelta: 'point',
  autoIafNormal: 'flow',
  autoFlowNormal: 'flow',
  autoStructured: 'structured',
  autoMixtureNormal: 'mixture',
  autoLaplace: 'laplace',
  amortised: 'amortised',
  autoDiscrete: 'mean-field',
  autoMafNormal: 'flow',
  autoSplineFlowNormal: 'flow',
  autoHierarchical: 'structured',
  // The semi-implicit guide scores its own K-sample surrogate: the plain estimator is the one the guide's note asks for.
  autoSemiImplicit: 'mixture',
}

/** How a setting is run: a guide, an estimator and an optimiser through the SVI loop, or a method kind through a session. */
export type ViRun =
  | {
      readonly how: 'pair'
      readonly guide: string
      readonly estimator: string
      readonly optimiser: string
      readonly learningRate: number
      /** The `init` entry of the registry (`random` or `laplace`). */
      readonly init: string
      /** The knobs of the guide and the estimator (`numParticles`, `alpha`, `numFlows`, `flow`, ...). */
      readonly config: Config
    }
  | {
      readonly how: 'method'
      /** A key of `methodKinds`. */
      readonly kind: string
      readonly config: Config
    }

/** One setting of the matrix. */
export interface ViSetting {
  /** Unique, derived from what it is: `autoNormal/stl`, `autoNormal/trace@sgd`, `autoMultivariateNormal/stl+laplace`, `method:svi-natural[fullRank]`. */
  readonly name: string
  readonly family: ViFamily
  /** The guide's registry name, for a pair, and for a method kind the guide it fits (`svi-natural`: its own family). */
  readonly guide?: string
  /** The estimator's registry name, for a pair. */
  readonly estimator?: string
  /** The method kind, for a method. */
  readonly kind?: string
  readonly run: ViRun
  /** The steps of the loop at budget 1 (a target scales it). */
  readonly steps: number
  readonly summary: string
}

/** Which settings a rule (an expectation of a target) applies to: every given field must match, a list matches any of its members. */
export interface ViSettingSelector {
  readonly names?: readonly string[]
  readonly families?: readonly ViFamily[]
  readonly guides?: readonly string[]
  readonly estimators?: readonly string[]
  readonly kinds?: readonly string[]
  /** The optimiser of a pair (`sgd`, `adam`, ...); a method kind has none and is not selected by it. */
  readonly optimisers?: readonly string[]
}

/**
 * Whether a setting is selected.
 *
 * @param selector - The selector.
 * @param setting - The setting.
 * @returns `true` when every given field matches.
 * @example
 * ```ts
 * import { viSettings, viSelects } from 'omai-engine/probprog/variational'
 * viSettings('default').filter((s) => viSelects({ families: ['point'] }, s)).map((s) => s.guide) // => ['autoDelta']
 * ```
 */
export function viSelects(selector: ViSettingSelector, setting: ViSetting): boolean {
  const has = (list: readonly string[] | undefined, value: string | undefined): boolean =>
    list === undefined || (value !== undefined && list.includes(value))
  return (
    has(selector.names, setting.name) &&
    has(selector.families, setting.family) &&
    has(selector.guides, setting.guide) &&
    has(selector.estimators, setting.estimator) &&
    has(selector.kinds, setting.kind) &&
    has(selector.optimisers, setting.run.how === 'pair' ? setting.run.optimiser : undefined)
  )
}

/** The budget of the matrix: steps of the SVI loop and of a method, and particles. Small and fixed so the matrix is fast and repeatable. */
export const viBudget: {
  readonly steps: number
  readonly flowSteps: number
  readonly methodSteps: number
  readonly particles: number
} = {
  steps: 400,
  flowSteps: 250,
  methodSteps: 300,
  particles: 4,
}

/** The learning rate of the matrix's Adam runs, and per guide family where the audit found another needed (flows 0.02, structured 0.03). */
const LEARNING_RATE: Readonly<Partial<Record<ViFamily, number>>> = { flow: 0.02, structured: 0.03 }

/**
 * The optimisers of the default grid besides Adam, each with the learning rate at which the audit ran it (a name of the
 * `optimisers` table; a test holds that they are in it).
 */
export const viOptimisers: Readonly<Record<string, number>> = { sgd: 0.01, rmsprop: 0.01, adagrad: 0.1, advi: 0.1 }

/** The method kinds of the default grid that are not a pair of the tables, with their configuration (the audit's). */
const METHODS: readonly {
  readonly kind: string
  readonly config: Config
  readonly family: ViFamily
  readonly label: string
  readonly steps?: number
  readonly summary: string
}[] = [
  {
    kind: 'svi',
    config: { learningRate: 0.05, numParticles: 4 },
    family: 'mean-field',
    label: 'svi',
    summary: 'the plain SVI method (mean-field normal, trace ELBO, Adam)',
  },
  {
    kind: 'svi-trace-graph',
    config: { learningRate: 0.05, numParticles: 4 },
    family: 'mean-field',
    label: 'svi-trace-graph',
    summary: 'the Rao-Blackwellised score-function method',
  },
  {
    kind: 'svi-trace-enum',
    config: { learningRate: 0.05, numParticles: 4 },
    family: 'mean-field',
    label: 'svi-trace-enum',
    summary: 'the enumerating method',
  },
  {
    kind: 'svi-natural',
    config: { numParticles: 8, forgetting: 0.6 },
    family: 'mean-field',
    label: 'svi-natural[meanField]',
    steps: 300,
    summary: 'natural-gradient SVI with a mean-field Gaussian',
  },
  {
    kind: 'svi-natural',
    config: { family: 'fullRank', numParticles: 8, forgetting: 0.6 },
    family: 'full-rank',
    label: 'svi-natural[fullRank]',
    steps: 300,
    summary: 'natural-gradient SVI with a full-rank Gaussian',
  },
  {
    kind: 'svi-conjugate-natural',
    config: {},
    family: 'mean-field',
    label: 'svi-conjugate-natural',
    steps: 5,
    summary: 'batch coordinate ascent on a conjugate-exponential model',
  },
  {
    kind: 'pathfinder',
    config: { maxIterations: 40, numDraws: 2000, paths: 4 },
    family: 'pathfinder',
    label: 'pathfinder',
    steps: 200,
    summary: 'Pathfinder: Gaussians along an L-BFGS path with importance weights',
  },
  {
    kind: 'laplace',
    config: {},
    family: 'laplace',
    label: 'laplace',
    // one step is one iteration of the optimiser: the knob's default of 1000 iterations, the start and the Hessian (the method
    // ends as soon as the optimiser converges, so the cap costs nothing where it is not needed; at 50 steps a target of fifty
    // coordinates, or a funnel, was still climbing and the posterior was the point estimate)
    steps: 1002,
    summary: 'the Laplace approximation of the unconstrained posterior',
  },
  {
    kind: 'vmp',
    config: {},
    family: 'mean-field',
    label: 'vmp',
    steps: 300,
    summary: 'variational message passing on the compiled factor graph',
  },
]

/**
 * What the declarations of a guide and an estimator say about using them together: an estimator that needs reparameterised
 * guide sites cannot fit a guide that has none, and a guide with a discrete site of its own needs the estimator that
 * enumerates it. Read from the entries' data, never from a list of pairs.
 *
 * @param guide - The name of a guide of the registry.
 * @param estimator - The name of an estimator of the registry.
 * @returns The reason the pair is refused, or `undefined` when the declarations allow it.
 * @example
 * ```ts
 * import { viSettingRefusal } from 'omai-engine/probprog/variational'
 * viSettingRefusal('autoMixtureNormal', 'trace') // => 'autoMixtureNormal has a discrete site of its own and trace does not enumerate guide sites'
 * ```
 */
export function viSettingRefusal(guide: string, estimator: string): string | undefined {
  const g = guides.get(guide)
  const e = estimators.get(estimator)
  if (e.reparameterised && !g.reparameterised)
    return `${e.name} needs reparameterised guide sites and ${g.name} has none`
  if (g.discrete === 'enumerate' && e.discrete !== 'enumerate')
    return `${g.name} has a discrete site of its own and ${e.name} does not enumerate guide sites`
  return undefined
}

/** The estimator an automatic guide is fitted with in the default grid, from its declaration. */
function preferredEstimator(guide: string): string {
  const g = guides.get(guide)
  // a guide with a discrete site of its own needs an estimator that enumerates, and one its declaration allows (the mean-field
  // estimator enumerates the model's latents and needs reparameterised guide sites, which a mixture guide does not have)
  if (g.discrete === 'enumerate')
    return (
      estimators.entries.find((e) => e.discrete === 'enumerate' && viSettingRefusal(guide, e.name) === undefined)
        ?.name ?? 'traceEnum'
    )
  const family = viFamilyOfGuide[guide]
  if (family === 'flow' || family === 'structured') return 'stl'
  return 'trace'
}

const particlesOf = (estimator: string): number => {
  const knob = estimators.get(estimator).knobs.spaces['numParticles']
  const own = knob?.kind === 'int' ? (knob.default ?? viBudget.particles) : viBudget.particles
  return Math.max(viBudget.particles, own)
}

/** The knobs of a guide family beyond the defaults, as the audit ran it (flows: four layers of the planar and coupling flows, two of IAF). */
const guideConfig = (guide: string, variant?: string): Config => {
  if (guide === 'autoFlowNormal') return { flow: variant ?? 'planar', numFlows: 4 }
  if (guide === 'autoIafNormal') return { numFlows: 2 }
  if (guide === 'autoMixtureNormal') return { components: 2 }
  return {}
}

function pairSetting(
  guide: string,
  estimator: string,
  options: {
    readonly variant?: string
    readonly optimiser?: string
    readonly learningRate?: number
    readonly init?: string
  } = {},
): ViSetting {
  const family = viFamilyOfGuide[guide]
  if (family === undefined) throw new OmaiError('value', `the suite has no family for the guide '${guide}'`)
  const optimiser = options.optimiser ?? 'adam'
  const init = options.init ?? 'random'
  const lr = options.learningRate ?? LEARNING_RATE[family] ?? 0.05
  const config: Record<string, SpaceValue> = {
    ...guideConfig(guide, options.variant),
    numParticles: particlesOf(estimator),
    ...(estimator === 'renyi' ? { alpha: 0.5 } : {}),
  }
  const name = `${guide}${options.variant === undefined ? '' : `[${options.variant}]`}/${estimator}${
    optimiser === 'adam' ? '' : `@${optimiser}`
  }${init === 'random' ? '' : `+${init}`}`
  return {
    name,
    family,
    guide,
    estimator,
    run: { how: 'pair', guide, estimator, optimiser, learningRate: lr, init, config },
    steps: family === 'flow' ? viBudget.flowSteps : viBudget.steps,
    summary: `${guide} fitted with ${estimator} by ${optimiser} at ${lr}${init === 'random' ? '' : `, started by ${init}`}`,
  }
}

/** The flows of the default grid (the audit's), of the choices of the guide's `flow` knob. */
export const viFlows: readonly string[] = ['planar', 'coupling']

/** The knob variants of a guide's own `flow` choice, read from its knob space: all of them for `all`, the curated ones otherwise. */
function variantsOf(guide: string, mode: 'default' | 'all'): readonly (string | undefined)[] {
  const flow = guides.get(guide).knobs.spaces['flow']
  if (flow?.kind !== 'choice') return [undefined]
  const options = flow.options as readonly string[]
  return mode === 'all' ? options : options.filter((o) => viFlows.includes(o))
}

function methodSettings(): readonly ViSetting[] {
  return METHODS.map((m) => {
    if (methodKinds[m.kind] === undefined)
      throw new OmaiError('value', `the suite names a method kind '${m.kind}' that methodKinds does not have`)
    return {
      name: `method:${m.label}`,
      family: m.family,
      kind: m.kind,
      run: { how: 'method', kind: m.kind, config: m.config },
      steps: m.steps ?? viBudget.methodSteps,
      summary: m.summary,
    }
  })
}

/**
 * The settings of the matrix, derived from the registry. `default` is the curated grid (about three dozen: the library's
 * defaults, every estimator with the mean-field guide, every other automatic guide with its preferred estimator, the
 * full-rank guide with sticking the landing, the other optimisers, the Laplace start and the method kinds that are not a
 * pair); `all` is every pair of an automatic guide (one that needs nothing beyond the program) and an estimator of the
 * tables at the default optimiser, with the pairs the declarations refuse included so that the matrix shows them refused.
 *
 * @param mode - `default` (the curated grid) or `all`.
 * @returns The settings, in a fixed order, with distinct names.
 * @throws OmaiError with code `value` when a rule names an entry the tables do not have.
 * @example
 * ```ts
 * import { viSettings } from 'omai-engine/probprog/variational'
 * viSettings('default').map((s) => s.name).slice(0, 3) // => ['default', 'autoNormal/trace', 'autoNormal/traceMeanField']
 * ```
 */
export function viSettings(mode: 'default' | 'all' = 'default'): readonly ViSetting[] {
  const automatic = guides.entries.filter((g) => g.needs.length === 0)
  if (mode === 'all') {
    const pairs = automatic.flatMap((g) =>
      variantsOf(g.name, 'all').flatMap((variant) =>
        estimators.entries.map((e) => pairSetting(g.name, e.name, variant === undefined ? {} : { variant })),
      ),
    )
    return [...pairs, ...methodSettings()]
  }
  const first = guides.get('autoNormal')
  const settings: ViSetting[] = [
    {
      ...pairSetting(first.name, 'trace', { optimiser: 'adam', learningRate: 0.01 }),
      name: 'default',
      steps: viBudget.steps,
      summary: 'the defaults of svi(): autoNormal, one particle of the trace ELBO, Adam at 0.01',
      run: {
        how: 'pair',
        guide: first.name,
        estimator: 'trace',
        optimiser: 'adam',
        learningRate: 0.01,
        init: 'random',
        config: { numParticles: 1 },
      },
    },
    ...estimators.entries.map((e) => pairSetting(first.name, e.name)),
    ...automatic
      .filter((g) => g !== first)
      .flatMap((g) =>
        variantsOf(g.name, 'default').map((variant) =>
          pairSetting(g.name, preferredEstimator(g.name), variant === undefined ? {} : { variant }),
        ),
      )
      // the Laplace guide is a point fit followed by a Hessian: its entry in the default grid is the method kind `laplace`
      .filter((s) => s.family !== 'laplace'),
    ...automatic.filter((g) => viFamilyOfGuide[g.name] === 'full-rank').map((g) => pairSetting(g.name, 'stl')),
    ...Object.entries(viOptimisers).map(([optimiser, learningRate]) =>
      pairSetting(first.name, 'trace', { optimiser, learningRate }),
    ),
    ...automatic
      .filter((g) => g.naturalFamily !== undefined && g.starts.includes('laplace'))
      .map((g) =>
        pairSetting(g.name, viFamilyOfGuide[g.name] === 'full-rank' ? 'stl' : 'trace', {
          init: inits.get('laplace').name,
          ...(viFamilyOfGuide[g.name] === 'full-rank' ? { learningRate: 0.03 } : {}),
        }),
      ),
    ...methodSettings(),
  ]
  const unique = new Set(settings.map((s) => s.name))
  if (unique.size !== settings.length) throw new OmaiError('value', 'viSettings: two settings have one name')
  for (const o of Object.keys(viOptimisers))
    if (!optimisers.names.includes(o)) throw new OmaiError('value', `no optimiser '${o}'`)
  return settings
}
