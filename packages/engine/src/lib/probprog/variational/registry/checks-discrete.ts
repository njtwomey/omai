/**
 * The verdicts of the entries and methods for discrete latents. Every entry's `check` reads an analysis, which for a program
 * lists the family and support of each site; the ones here say whether the automatic guide has a family for every discrete
 * site (`discreteGuideVerdict`), whether the model has a latent at all (`anyLatentVerdict`, for the estimators that need
 * only a guide), and whether a relaxation applies (`relaxableVerdict`: every discrete latent is a Bernoulli or one-hot
 * categorical, and there is one). The last is not enough for the Concrete relaxation, which is valid only where the model reads the
 * site's value through a smooth function, so `relaxedProgramVerdict` runs the program with relaxed values (the
 * report of `relaxationReport`) and refuses an index or a step, naming the operation.
 */

import { isProgramAnalysis, type ModelAnalysis, no, yes } from '../../inference/_support.ts'
import type { Verdict } from '../../inference/method.ts'
import type { Model } from '../../primitives.ts'
import { RELAXABLE, type Relaxation } from '../estimators/relaxation.ts'
import { relaxationReport } from '../estimators/relaxation-check.ts'
import { guideFamilyOf } from '../guides/guides-discrete.ts'

/**
 * The verdict for an estimator that needs only some latent site to fit a guide to (any family, discrete or continuous).
 *
 * @param a - The analysis of a spec or of a program.
 * @returns Applies when the model has a latent site.
 * @example
 * ```ts
 * import { analyse, sample } from 'omai-engine/probprog'
 * import { anyLatentVerdict } from 'omai-engine/probprog/variational'
 * import { normal } from 'omai-engine/dists'
 * anyLatentVerdict(analyse(() => { sample('m', normal(0, 1)) }, undefined)).applies // => true
 * ```
 */
export const anyLatentVerdict = (a: ModelAnalysis): Verdict =>
  a.latent.length > 0
    ? yes('a latent site to fit a guide to')
    : no('no latent sites', ['latent sites'], 'there is nothing to fit')

/**
 * Whether the automatic discrete guide has a family for every discrete latent of a model: a Bernoulli, a categorical, a
 * one-hot categorical or a finite integer site (a categorical over its states), or a site on the integers from some value up
 * (a Poisson). A multinomial count vector and an integer site unbounded below have none.
 *
 * @param a - The analysis of a spec or of a program.
 * @returns The verdict, naming the first site with no family.
 * @example
 * ```ts
 * import { analyse, sample } from 'omai-engine/probprog'
 * import { discreteGuideVerdict } from 'omai-engine/probprog/variational'
 * import { bernoulli } from 'omai-engine/dists'
 * discreteGuideVerdict(analyse(() => { sample('c', bernoulli({ probs: 0.3 })) }, undefined)).applies // => true
 * ```
 */
export function discreteGuideVerdict(a: ModelAnalysis): Verdict {
  if (a.latent.length === 0) return no('no latent sites', ['latent sites'], 'there is nothing to fit')
  if (!isProgramAnalysis(a))
    return yes('a normal for each continuous latent, a categorical or Poisson for each discrete one')
  for (const s of a.sites) {
    if (s.role !== 'latent' || !s.discrete || s.support === undefined) continue
    const f = guideFamilyOf(s.support)
    if (typeof f === 'string')
      return no(`discrete site ${s.name}: ${f}`, ['a guide family for the site'], 'write the guide by hand')
  }
  return yes('a normal for each continuous latent, a categorical or Poisson for each discrete one')
}

/** The reason a family has no relaxation, with what to use instead. */
const NO_RELAXATION =
  'a relaxation needs a bernoulli or oneHotCategorical site (an integer site is an index, which has no relaxed value); declare the site as a oneHotCategorical and contract it, or use the score function, VIMCO or enumeration'

/**
 * Whether a relaxation of the discrete latents has anything to relax and nothing it cannot: the model has at least one discrete
 * latent and every one is a Bernoulli or a one-hot categorical (the families with a relaxed distribution). For a spec the
 * families of its discrete latents are read from the spec.
 *
 * @param a - The analysis of a spec or of a program.
 * @returns The verdict.
 * @example
 * ```ts
 * import { analyse, sample } from 'omai-engine/probprog'
 * import { relaxableVerdict } from 'omai-engine/probprog/variational'
 * import { categorical } from 'omai-engine/dists'
 * relaxableVerdict(analyse(() => { sample('z', categorical({ probs: [0.5, 0.5] })) }, undefined)).reason // => 'the discrete site z is a categorical'
 * ```
 */
export function relaxableVerdict(a: ModelAnalysis): Verdict {
  if (isProgramAnalysis(a)) {
    const discrete = a.sites.filter((s) => s.role === 'latent' && s.discrete)
    if (discrete.length === 0)
      return no(
        'no discrete latent sites',
        ['discrete latent sites'],
        'there is nothing to relax: use a plain estimator',
      )
    const bad = discrete.find((s) => !RELAXABLE.includes(s.distribution ?? ''))
    if (bad !== undefined)
      return no(
        `the discrete site ${bad.name} is a ${bad.distribution ?? 'discrete distribution'}`,
        ['bernoulli or oneHotCategorical sites'],
        NO_RELAXATION,
      )
    return yes('every discrete latent is a bernoulli or oneHotCategorical')
  }
  const discrete = a.nodes.filter((n) => n.kind === 'latent' && n.discrete === true)
  if (discrete.length === 0)
    return no('no discrete latent sites', ['discrete latent sites'], 'there is nothing to relax: use a plain estimator')
  const bad = discrete.find((n) => !RELAXABLE.includes(n.family ?? ''))
  if (bad !== undefined)
    return no(
      `the discrete site ${bad.name} is a ${bad.family ?? 'discrete distribution'}`,
      ['bernoulli or oneHotCategorical sites'],
      NO_RELAXATION,
    )
  return yes('every discrete latent is a bernoulli or oneHotCategorical')
}

/**
 * The verdict of the program itself on a relaxation: it runs the program with a relaxed value at each discrete site
 * (`relaxationReport`) and refuses one that reads a value as an index (never valid: an index has no relaxed value and no gradient),
 * one that reads it through a step (a comparison, a floor) for the Concrete relaxation, whose relaxed value would fall on the wrong
 * side of it (the straight-through form evaluates only the hard values and accepts it), a discrete site with no relaxation, and a
 * program that fails on a relaxed value.
 *
 * @param program - The program, closed over its data.
 * @param mode - `concrete` or `straightThrough`.
 * @returns The verdict, naming the site and the operation.
 * @example
 * ```ts
 * import { observe, sample } from 'omai-engine/probprog'
 * import { relaxedProgramVerdict } from 'omai-engine/probprog/variational'
 * import { bernoulli, normal } from 'omai-engine/dists'
 * import { take, tensor } from 'omai-engine/tensor'
 * const gathers = () => { const z = sample('z', bernoulli({ probs: 0.3 })); observe('y', normal(take(tensor([0, 2]), z), 1), 1) }
 * relaxedProgramVerdict(gathers, 'concrete').reason // => 'the model reads the value of z as an index (take), which a relaxed value cannot stand for'
 * ```
 */
export function relaxedProgramVerdict(program: Model, mode: Relaxation): Verdict {
  const r = relaxationReport(program)
  const bad = r.unsupported[0]
  if (bad !== undefined)
    return no(
      `the discrete site ${bad.site} is a ${bad.family}`,
      ['bernoulli or oneHotCategorical sites'],
      NO_RELAXATION,
    )
  if (r.sites.length === 0)
    return no('no discrete latent sites', ['discrete latent sites'], 'there is nothing to relax: use a plain estimator')
  // A cast to an integer comes before the `take` that reads it: say the `take`.
  const index =
    r.uses.find((u) => u.kind === 'index' && u.operation !== 'cast') ?? r.uses.find((u) => u.kind === 'index')
  if (index !== undefined)
    return no(
      `the model reads the value of ${index.site} as an index (${index.operation}), which a relaxed value cannot stand for`,
      ['a smooth use of the discrete value'],
      NO_RELAXATION,
    )
  const step = r.uses.find((u) => u.kind === 'step')
  if (step !== undefined && mode === 'concrete')
    return no(
      `the model reads the value of ${step.site} through a step (${step.operation}), which a relaxed value would fall on the wrong side of`,
      ['a smooth use of the discrete value'],
      'use the straight-through form, which evaluates the hard values, or the score function, VIMCO or enumeration',
    )
  if (r.error !== undefined)
    return no(
      `the model fails on a relaxed value (${r.error})`,
      ['a model that accepts a relaxed value'],
      NO_RELAXATION,
    )
  return yes(
    mode === 'concrete'
      ? 'the model reads every discrete value through a smooth function'
      : 'the model accepts the hard values of its discrete sites',
  )
}
