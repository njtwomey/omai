/**
 * The `guides` table: the approximate-posterior families of `probprog/variational/guides`, one entry each, with the knobs
 * that choose their shape, what the objective is when they are fitted (`bound`), how they treat discrete sites, whether their
 * draws are reparameterised, the groups the method kinds select them by and the initialisations that can start them. The
 * guide choice of a method, its guide knobs, the Laplace start and the natural-gradient families are reads of this table;
 * `selectGuides` is the read.
 */

import { OmaiError } from '../../../base/index.ts'
import { choice, dict, int } from '../../../space/index.ts'
import { full, toFlat } from '../../../tensor/index.ts'
import type { Config } from '../../../trace/index.ts'
import type { Model } from '../../primitives.ts'
import {
  type AutoGuide,
  autoDelta,
  autoIafNormal,
  autoLaplace,
  autoLowRankMultivariateNormal,
  autoMultivariateNormal,
  autoNormal,
} from '../guides/guides.ts'
import { amortisedGuide } from '../guides/guides-amortised.ts'
import { autoFlowNormal, type FlowKind } from '../guides/guides-flow.ts'
import { autoMixtureNormal } from '../guides/guides-mixture.ts'
import { autoStructured, type StructuredDependencies } from '../guides/guides-structured.ts'
import { latentsVerdict } from './checks.ts'
import { defineGuide, defineTable, type GuideEntry, type Table } from './define.ts'
import { discreteGuideEntries } from './discrete-entries.ts'
import { flowGuideEntries } from './flow-entries.ts'
import { hierarchicalGuideEntries } from './hierarchical-entries.ts'
import { semiImplicitGuideEntries } from './semi-implicit-entries.ts'

const numberOf = (c: Config, name: string, fallback: number): number => {
  const v = c[name]
  return typeof v === 'number' ? v : fallback
}
const choiceOf = (c: Config, name: string, fallback: string): string => {
  const v = c[name]
  return typeof v === 'string' ? v : fallback
}

// A knob two entries share is declared once.
const numFlows = int(1, 8, {
  default: 2,
  label: 'flow layers',
  description: 'layers of autoIafNormal and autoFlowNormal',
})
const none = dict({})

const entries: readonly GuideEntry[] = [
  defineGuide({
    name: 'autoNormal',
    summary: "a normal per site on the unconstrained scale, pushed onto the site's support (mean field)",
    factory: 'autoNormal',
    params: 'meanField',
    knobs: none,
    check: latentsVerdict,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    groups: { standard: 0, structured: 5 },
    needs: [],
    starts: ['laplace'],
    naturalFamily: 'meanField',
    make: (m, _c, o) => autoNormal(m, o),
  }),
  defineGuide({
    name: 'autoMultivariateNormal',
    summary: 'one full-rank normal over all the latent sites on the unconstrained scale',
    factory: 'autoMultivariateNormal',
    params: 'fullRank',
    knobs: none,
    check: latentsVerdict,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    groups: { standard: 1, structured: 1 },
    needs: [],
    starts: ['laplace'],
    naturalFamily: 'fullRank',
    make: (m, _c, o) => autoMultivariateNormal(m, o),
  }),
  defineGuide({
    name: 'autoLowRankMultivariateNormal',
    summary: 'a normal with a diagonal plus low-rank covariance over all the latent sites',
    factory: 'autoLowRankMultivariateNormal',
    params: 'lowRank',
    knobs: dict({
      rank: int(0, 64, {
        default: 0,
        label: 'rank',
        description: 'columns of the low-rank covariance factor (0: ceil sqrt D)',
      }),
    }),
    check: latentsVerdict,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    groups: { standard: 2, structured: 2 },
    needs: [],
    starts: ['laplace'],
    make: (m, c, o) =>
      autoLowRankMultivariateNormal(m, {
        ...o,
        ...(numberOf(c, 'rank', 0) > 0 ? { rank: numberOf(c, 'rank', 0) } : {}),
      }),
  }),
  defineGuide({
    name: 'autoDelta',
    summary: 'a point mass at the parameters: MAP estimation',
    factory: 'autoDelta',
    params: 'delta',
    knobs: none,
    check: latentsVerdict,
    bound: 'none',
    discrete: 'none',
    reparameterised: true,
    groups: { standard: 3 },
    needs: [],
    starts: ['laplace'],
    note: 'it has no spread, so the number on the tape is the log joint at the mode and not a bound (audit gap 11)',
    make: (m, _c, o) => autoDelta(m, o),
  }),
  defineGuide({
    name: 'autoIafNormal',
    summary: 'a normal pushed through inverse autoregressive flow layers',
    factory: 'autoIafNormal',
    params: 'flow',
    knobs: dict({ numFlows }),
    check: latentsVerdict,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    groups: { standard: 4, structured: 4 },
    needs: [],
    starts: ['laplace'],
    make: (m, c, o) => autoIafNormal(m, { ...o, numFlows: numberOf(c, 'numFlows', 2) }),
  }),
  defineGuide({
    name: 'autoFlowNormal',
    summary: 'a normal pushed through planar, radial or coupling (RealNVP) flow layers',
    factory: 'autoFlowNormal',
    params: 'flow',
    knobs: dict({
      numFlows,
      flow: choice(['planar', 'radial', 'coupling'], {
        default: 'planar',
        label: 'flow',
        description: 'the layer of autoFlowNormal',
      }),
    }),
    check: latentsVerdict,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    groups: { structured: 3 },
    needs: [],
    starts: [],
    note: 'the coupling flow diverged silently in the audit (gap 4)',
    make: (m, c, o) =>
      autoFlowNormal(m, {
        ...o,
        flow: choiceOf(c, 'flow', 'planar') as FlowKind,
        numFlows: numberOf(c, 'numFlows', 2),
      }),
  }),
  defineGuide({
    name: 'autoStructured',
    summary:
      'blocks of the latent sites that follow the moral graph of the model, each normal given the ones it depends on',
    factory: 'autoStructured',
    params: 'structured',
    knobs: dict({
      dependencies: choice(['none', 'parents', 'markov', 'full'], {
        default: 'markov',
        label: 'dependencies',
        description:
          'what a block of autoStructured depends on: nothing, its parents, its Markov blanket, every earlier block',
      }),
      within: choice(['auto', 'diag', 'full'], {
        default: 'auto',
        label: 'covariance within a block',
        description: 'autoStructured: full for a site with no plate and diagonal under one (auto), or the same for all',
      }),
    }),
    check: latentsVerdict,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    groups: { structured: 0 },
    needs: [],
    starts: ['laplace'],
    make: (m, c, o) => {
      const within = choiceOf(c, 'within', 'auto')
      return autoStructured(m, {
        ...o,
        dependencies: choiceOf(c, 'dependencies', 'markov') as StructuredDependencies,
        ...(within === 'auto' ? {} : { within: within as 'diag' | 'full' }),
      })
    },
  }),
  defineGuide({
    name: 'autoMixtureNormal',
    summary: 'a mixture of diagonal normals whose component is a discrete guide site, enumerated',
    factory: 'autoMixtureNormal',
    params: 'mixture',
    knobs: dict({
      components: int(1, 16, { default: 2, label: 'components', description: 'Gaussians of autoMixtureNormal' }),
    }),
    check: latentsVerdict,
    bound: 'lower',
    discrete: 'enumerate',
    reparameterised: false,
    groups: { mixture: 0 },
    needs: [],
    starts: [],
    make: (m, c, o) => autoMixtureNormal(m, { ...o, components: numberOf(c, 'components', 2) }),
  }),
  defineGuide({
    name: 'autoLaplace',
    summary: 'a point mass during the fit and the normal of the inverse Hessian at the fitted point after',
    factory: 'autoLaplace',
    params: 'laplace',
    knobs: none,
    check: latentsVerdict,
    bound: 'none',
    discrete: 'none',
    reparameterised: true,
    groups: { laplace: 0 },
    needs: [],
    starts: [],
    note: 'the fit is MAP, so the number on the tape is the log joint at the mode; the Hessian is taken when the posterior is read, and fails where the curvature is not negative definite',
    make: (m, _c, o) => autoLaplace(m, o),
  }),
  defineGuide({
    name: 'amortised',
    summary: 'a neural encoder maps the features of each element of a plate to its local latent',
    factory: 'amortisedGuide',
    params: 'encoder',
    knobs: dict({
      hiddenLayers: int(0, 4, { default: 1, label: 'hidden layers', description: 'of the encoder (0: linear)' }),
      hiddenWidth: int(1, 256, { default: 16, label: 'hidden width' }),
      activation: choice(['tanh', 'relu'], { default: 'tanh', label: 'activation' }),
    }),
    check: latentsVerdict,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    groups: { amortised: 0 },
    needs: ['sites', 'input'],
    starts: [],
    note: 'it needs the sites it encodes and the features of the plate, which are values and not knobs: it is reached through amortisedSviMethod(model, { sites, input }), not through the table of method kinds',
    make: (m, c, o) => {
      if (o?.sites === undefined || o.input === undefined)
        throw new OmaiError(
          'value',
          'the amortised guide needs the sites it encodes and the features of the plate: build it with amortisedSviMethod(model, { sites, input })',
        )
      return amortisedGuide(m, {
        ...o,
        sites: o.sites,
        input: o.input,
        hidden: toFlat(full([numberOf(c, 'hiddenLayers', 1)], numberOf(c, 'hiddenWidth', 16))),
        activation: choiceOf(c, 'activation', 'tanh') as 'tanh' | 'relu',
      })
    },
  }),
  ...discreteGuideEntries,
  ...flowGuideEntries,
  ...semiImplicitGuideEntries,
  ...hierarchicalGuideEntries,
]

/**
 * The guide families by name: `autoNormal`, `autoMultivariateNormal`, `autoLowRankMultivariateNormal`, `autoDelta`,
 * `autoIafNormal`, `autoFlowNormal`, `autoStructured`, `autoMixtureNormal`, `autoLaplace`, `amortised`, `autoDiscrete`, `autoMafNormal`, `autoSplineFlowNormal`, `autoSemiImplicit` and `autoHierarchical`. The guide choice,
 * the guide knobs, the Laplace start and the natural-gradient families of the methods are reads of this table.
 *
 * @concept variational-inference
 * @index table The guide families by name, each with its bound, groups, knobs, discrete handling and starts.
 * @example
 * ```ts
 * import { guides } from 'omai-engine/probprog/variational'
 * [guides.names.length, guides.get('autoMixtureNormal').discrete, guides.get('amortised').needs] // => [15, 'enumerate', ['sites', 'input']]
 * ```
 */
export const guides: Table<GuideEntry> = defineTable('guide', entries)

/** A way to make an automatic guide from a program and a configuration. */
export type GuideMaker = (program: Model, config: Config) => AutoGuide<void>

/**
 * The automatic guides by name as functions of a program and a configuration: the entries of the `guides` table that need
 * nothing beyond those two (every one but `amortised`). Derived from the table, never kept by hand.
 *
 * @concept variational-inference
 * @example
 * ```ts
 * import { guideMakers } from 'omai-engine/probprog/variational'
 * Object.keys(guideMakers).includes('autoLaplace') // => true
 * ```
 */
export const guideMakers: Readonly<Record<string, GuideMaker>> = Object.fromEntries(
  guides.entries
    .filter((g) => g.needs.length === 0)
    .map((g) => [g.name, (program: Model, config: Config) => g.make(program, config) as AutoGuide<void>]),
)

/** Which guides a method offers: the entries of the groups that also satisfy `where`, group by group, by their place in each. */
export interface GuideSelection {
  /** The groups (`standard`, `structured`, `mixture`, `laplace`, `amortised`), in the order they are listed; an entry in any of them is on offer. */
  readonly groups: readonly string[]
  /** A further condition (the guides whose objective is a bound). */
  readonly where?: (guide: GuideEntry) => boolean
  /** The entry that leads, and so is the default of the guide knob (default: the first of the first group). */
  readonly first?: string
}

/**
 * The guides a method offers, read from the table: the entries of the groups that satisfy the condition, the first group's
 * entries by their place in it, then those of the next group that are not yet there, with `first` moved to the front.
 *
 * @param selection - The groups, a further condition and the leading entry.
 * @returns The entries.
 * @throws OmaiError with code `value` when `first` is not among them, or nothing is selected.
 * @concept variational-inference
 * @example
 * ```ts
 * import { selectGuides } from 'omai-engine/probprog/variational'
 * selectGuides({ groups: ['standard'], where: (g) => g.bound !== 'none' }).map((g) => g.name) // => ['autoNormal', 'autoMultivariateNormal', 'autoLowRankMultivariateNormal', 'autoIafNormal']
 * ```
 */
export function selectGuides(selection: GuideSelection): readonly GuideEntry[] {
  const chosen: GuideEntry[] = []
  for (const group of selection.groups) {
    const inGroup = guides.entries
      .filter((g) => g.groups[group] !== undefined && (selection.where?.(g) ?? true))
      .sort((a, b) => (a.groups[group] as number) - (b.groups[group] as number))
    for (const g of inGroup) if (!chosen.includes(g)) chosen.push(g)
  }
  if (chosen.length === 0) throw new OmaiError('value', `no guide in the groups ${selection.groups.join(', ')}`)
  if (selection.first === undefined) return chosen
  const first = chosen.find((g) => g.name === selection.first)
  if (first === undefined)
    throw new OmaiError('value', `the leading guide '${selection.first}' is not among the ones selected`)
  return [first, ...chosen.filter((g) => g !== first)]
}
