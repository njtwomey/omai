/**
 * The variational methods beyond `sviMethod` by kind, as a table merged into `methodKinds`: a way to say which of them an
 * app offers on its registered models (`['svi-stl', 'pathfinder']`), never a way for the library to pick one. The amortised
 * method is not a kind: it needs the features of the data and the sites to encode, which are values and not knobs, so it is
 * reached by `amortisedSviMethod(model, { sites, input })`. Beside the kinds, `variationalSpecs` holds the spec of every method
 * built by `variationalMethod` (the amortised one included) and `variationalKinds` says, for every variational kind, which
 * entries of the registry tables it reads: the data behind the test that every entry is reachable and every kind's guide and
 * estimator is in a table.
 */

import type { MethodModel } from '../../inference/_support.ts'
import type { InferenceMethod } from '../../inference/method.ts'
import { selectGuides } from '../registry/guides.ts'
import { inits } from '../registry/inits.ts'
import { pathfinderMethod } from './pathfinder-method.ts'
import { svgdMethod } from './svgd-method.ts'
import { boostedSviMethod } from './svi-boosted-method.ts'
import { collapsedSviMethod } from './svi-collapsed-method.ts'
import { deterministicSviMethod, deterministicUse } from './svi-deterministic-method.ts'
import {
  discreteSpec,
  discreteSviMethod,
  relaxedSpec,
  relaxedSviMethod,
  straightThroughSpec,
  straightThroughSviMethod,
  vimcoSpec,
  vimcoSviMethod,
} from './svi-discrete-methods.ts'
import {
  cuboSpec,
  cuboSviMethod,
  fDivergenceSpec,
  fDivergenceSviMethod,
  forwardKlSpec,
  forwardKlSviMethod,
  tailAdaptiveSpec,
  tailAdaptiveSviMethod,
} from './svi-divergence-methods.ts'
import {
  renyiSpec,
  renyiSviMethod,
  stickingTheLandingMethod,
  stlSpec,
  traceEnumSpec,
  traceEnumSviMethod,
  traceGraphSpec,
  traceGraphSviMethod,
} from './svi-extra-methods.ts'
import { graphSviMethod } from './svi-graph-method.ts'
import {
  amortisedSpec,
  mixtureSpec,
  mixtureSviMethod,
  structuredSpec,
  structuredSviMethod,
} from './svi-guide-methods.ts'
import { sviSpec } from './svi-method.ts'
import { conjugateNaturalSviMethod, naturalGradientSviMethod, naturalUse } from './svi-natural-method.ts'
import { semiImplicitSpec, semiImplicitSviMethod } from './svi-semi-implicit-method.ts'
import type { EstimatorSpec, VariationalSpec } from './variational-method.ts'

// biome-ignore lint/suspicious/noExplicitAny: a table of methods is generic over their states and paths
type AnyMethod = InferenceMethod<any, any, any, any>

/** A function that makes a variational method for a model. */
export type VariationalKind = (model: MethodModel, options?: { readonly name?: string }) => AnyMethod

/**
 * The variational methods by kind: `svi-trace-graph`, `svi-trace-enum`, `svi-stl`, `svi-renyi`, `svi-structured`,
 * `svi-mixture`, `svi-semi-implicit`, `svi-boosted`, `svi-discrete`, `svi-vimco`, `svi-relaxed`, `svi-straight-through`, `svi-natural`,
 * `svi-conjugate-natural`, `svi-graph`, `svi-collapsed`, `pathfinder` and `svgd`.
 *
 * @example
 * ```ts
 * import { sviExtraKinds } from 'omai-engine/probprog/inference'
 * Object.keys(sviExtraKinds).includes('pathfinder') // => true
 * ```
 */
export const sviExtraKinds: Readonly<Record<string, VariationalKind>> = {
  'svi-trace-graph': traceGraphSviMethod,
  'svi-trace-enum': traceEnumSviMethod,
  'svi-stl': stickingTheLandingMethod,
  'svi-renyi': renyiSviMethod,
  'svi-structured': structuredSviMethod,
  'svi-mixture': mixtureSviMethod,
  'svi-semi-implicit': semiImplicitSviMethod,
  'svi-boosted': boostedSviMethod,
  'svi-forward-kl': forwardKlSviMethod,
  'svi-cubo': cuboSviMethod,
  'svi-f-divergence': fDivergenceSviMethod,
  'svi-tail-adaptive': tailAdaptiveSviMethod,
  'svi-deterministic': deterministicSviMethod,
  'svi-discrete': discreteSviMethod,
  'svi-vimco': vimcoSviMethod,
  'svi-relaxed': relaxedSviMethod,
  'svi-straight-through': straightThroughSviMethod,
  'svi-natural': naturalGradientSviMethod,
  'svi-conjugate-natural': conjugateNaturalSviMethod,
  'svi-graph': graphSviMethod,
  'svi-collapsed': collapsedSviMethod,
  pathfinder: pathfinderMethod,
  svgd: svgdMethod,
}

/**
 * The spec of every method that `variationalMethod` builds, by kind: `svi`, `svi-trace-graph`, `svi-trace-enum`, `svi-stl`,
 * `svi-renyi`, `svi-structured`, `svi-mixture`, `svi-forward-kl`, `svi-cubo`, `svi-f-divergence`, `svi-tail-adaptive` and
 * `svi-amortised` (which is not in `methodKinds`).
 * `svi-renyi`, `svi-structured`, `svi-mixture`, `svi-discrete`, `svi-vimco`, `svi-relaxed`, `svi-straight-through` and `svi-amortised` (which is not in `methodKinds`).
 *
 * @concept variational-inference
 * @index table The specs of the stochastic variational methods by kind: guides, estimator and knobs as data.
 * @example
 * ```ts
 * import { variationalSpecs } from 'omai-engine/probprog/variational/methods'
 * Object.keys(variationalSpecs) // => ['svi', 'svi-trace-graph', 'svi-trace-enum', 'svi-stl', 'svi-renyi', 'svi-structured', 'svi-mixture', 'svi-semi-implicit', 'svi-discrete', 'svi-vimco', 'svi-relaxed', 'svi-straight-through', 'svi-amortised', 'svi-forward-kl', 'svi-cubo', 'svi-f-divergence', 'svi-tail-adaptive']
 * ```
 */
export const variationalSpecs: Readonly<Record<string, VariationalSpec>> = {
  svi: sviSpec,
  'svi-trace-graph': traceGraphSpec,
  'svi-trace-enum': traceEnumSpec,
  'svi-stl': stlSpec,
  'svi-renyi': renyiSpec,
  'svi-structured': structuredSpec,
  'svi-mixture': mixtureSpec,
  'svi-semi-implicit': semiImplicitSpec,
  'svi-discrete': discreteSpec,
  'svi-vimco': vimcoSpec,
  'svi-relaxed': relaxedSpec,
  'svi-straight-through': straightThroughSpec,
  'svi-amortised': amortisedSpec,
  'svi-forward-kl': forwardKlSpec,
  'svi-cubo': cuboSpec,
  'svi-f-divergence': fDivergenceSpec,
  'svi-tail-adaptive': tailAdaptiveSpec,
}

/** The entries of the registry tables a method reads, by name. */
export interface RegistryUse {
  readonly guides: readonly string[]
  readonly estimators: readonly string[]
  readonly inits: readonly string[]
}

const estimatorsOf = (e: EstimatorSpec): readonly string[] =>
  typeof e === 'string' ? [e] : Object.values(e.options).map((o) => (typeof o === 'string' ? o : o.entry))

/**
 * The entries of the registry tables a spec reads: the guides it offers, the estimators its knob can pick and the starts it
 * offers.
 *
 * @param spec - A spec.
 * @returns The names.
 * @example
 * ```ts
 * import { registryUse, variationalSpecs } from 'omai-engine/probprog/variational/methods'
 * registryUse(variationalSpecs['svi-mixture'] as never) // => { guides: ['autoMixtureNormal'], estimators: ['traceEnum'], inits: [] }
 * ```
 */
export function registryUse(spec: VariationalSpec): RegistryUse {
  return {
    guides: 'own' in spec.guides ? [spec.guides.own] : selectGuides(spec.guides).map((g) => g.name),
    estimators: estimatorsOf(spec.estimator),
    inits: spec.init === false ? [] : [...inits.names],
  }
}

/**
 * What every variational kind reads from the registry tables: the specs' (`svi`, `svi-trace-graph`, ... and the amortised
 * method), the natural-gradient method's (the Gaussian guides and the plain estimator), and nothing for the conjugate
 * natural-gradient method, Pathfinder and Laplace, which have no guide or estimator of the tables.
 *
 * @concept variational-inference
 * @example
 * ```ts
 * import { variationalKinds } from 'omai-engine/probprog/variational/methods'
 * [variationalKinds['svi-natural']?.guides, variationalKinds['laplace']?.estimators] // => [['autoNormal', 'autoMultivariateNormal'], []]
 * ```
 */
export const variationalKinds: Readonly<Record<string, RegistryUse>> = {
  ...Object.fromEntries(Object.entries(variationalSpecs).map(([kind, spec]) => [kind, registryUse(spec)])),
  'svi-natural': { guides: naturalUse.guides, estimators: naturalUse.estimators, inits: [] },
  'svi-deterministic': { guides: deterministicUse.guides, estimators: deterministicUse.estimators, inits: [] },
  'svi-boosted': { guides: ['autoMixtureNormal'], estimators: ['traceEnum'], inits: [] },
  'svi-conjugate-natural': { guides: [], estimators: [], inits: [] },
  'svi-graph': { guides: [], estimators: [], inits: [] },
  'svi-collapsed': { guides: [], estimators: [], inits: [] },
  pathfinder: { guides: [], estimators: [], inits: [] },
  svgd: { guides: [], estimators: [], inits: [] },
  laplace: { guides: [], estimators: [], inits: [] },
}
