/**
 * The entry of the `guides` table for the hierarchical guide (`autoHierarchical`): global latents with a full-rank Gaussian and
 * local latents whose mean and log-scale are linear in them. It is a guide of the `structured` group, with its own verdict (the model
 * needs a latent site outside every plate and one inside), kept in a file of its own and joined to the table by `guides.ts`.
 */

import { dict } from '../../../space/index.ts'
import { isProgramAnalysis, type ModelAnalysis, no } from '../../inference/_support.ts'
import type { Verdict } from '../../inference/method.ts'
import { autoHierarchical } from '../guides/guides-hierarchical.ts'
import { latentsVerdict } from './checks.ts'
import { defineGuide, type GuideEntry } from './define.ts'

/** The verdict of the hierarchical guide: continuous latents, with a global latent and a local one where the program says. */
const hierarchyVerdict = (a: ModelAnalysis): Verdict => {
  const base = latentsVerdict(a)
  if (!base.applies || !isProgramAnalysis(a)) return base
  const latents = a.sites.filter((s) => s.role === 'latent' && !s.discrete)
  const global = latents.filter((s) => s.plates.length === 0).length
  if (global === 0 || global === latents.length)
    return no(
      'no hierarchy: a latent site outside every plate and one inside a plate are needed',
      ['a global and a local latent'],
      'use autoMultivariateNormal or autoStructured',
    )
  return base
}

/**
 * The guide entry of the hierarchical guide, which `guides` appends to its own.
 *
 * @concept variational-inference
 * @example
 * ```ts
 * import { hierarchicalGuideEntries } from 'omai-engine/probprog/variational'
 * hierarchicalGuideEntries.map((e) => [e.name, e.params]) // => [['autoHierarchical', 'structured']]
 * ```
 */
export const hierarchicalGuideEntries: readonly GuideEntry[] = [
  defineGuide({
    name: 'autoHierarchical',
    summary:
      'a full-rank normal over the global latents and, for each local latent under a plate, a normal whose mean and log-scale are linear in the globals',
    factory: 'autoHierarchical',
    params: 'structured',
    knobs: dict({}),
    check: hierarchyVerdict,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    groups: { structured: 8 },
    needs: [],
    starts: [],
    note: 'it adds to autoStructured the dependence of the local log-scale on the globals, which a funnel needs (on the centred eight schools the sd ratio of tau against the exact grid is 0.67 to 0.77 at three seeds, against 0.16 to 0.33 for autoStructured and 0.11 to 0.37 for the full-rank guide); the parameters are the structured family plus the free matrix auto_scale_dep; every coordinate pair costs a parameter, so it suits dozens of coordinates, not thousands',
    make: (m, _c, o) => autoHierarchical(m, o),
  }),
]
