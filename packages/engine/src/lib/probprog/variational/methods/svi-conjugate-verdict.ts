/**
 * The capability check of `svi-conjugate-natural`, with a reason that names the thing that breaks conjugacy. The method takes a
 * model only when every latent is the conjugate prior of observed nodes whose other parameters are known, so most models are
 * refused; the sentence says which latent comes first in the model, which node reads it in a way that has no conjugate pair (or
 * that nothing observes it, or that a latent is built on it, or that its own prior depends on another latent) and what to run
 * instead (`svi-natural` on any differentiable model, or `svi`).
 */

import { isProgramAnalysis, type ModelAnalysis, no, yes } from '../../inference/_support.ts'
import type { Verdict } from '../../inference/method.ts'
import type { SpecAnalysis, SpecConjugate, SpecNodeInfo } from '../../model/analysis.ts'

const FIX = 'use svi-natural (any differentiable model, a Gaussian guide) or svi'

const quoted = (names: readonly string[]): string => names.map((n) => `'${n}'`).join(', ')

/** The reason a latent of a spec is not the conjugate prior the method needs, in one clause. */
function breakerOfSpec(a: SpecAnalysis, latent: string): string {
  const scan = a.scans.find((s) => s.name === latent)
  if (scan !== undefined)
    return `'${latent}' is a recurrence (a scan of ${scan.family} states${scan.emissions.length > 0 ? ` read by ${quoted(scan.emissions)}` : ''}): each state depends on the one before, so there is no prior that a batch of observations updates in one conjugate step`
  const node = a.nodes.find((n) => n.name === latent && n.kind === 'latent')
  const prior = node?.family ?? 'unknown'
  const kids = (node?.children ?? [])
    .map((id) => a.nodes.find((n) => n.id === id))
    .filter((n): n is SpecNodeInfo => n !== undefined)
  const records: readonly SpecConjugate[] = a.conjugate.filter((c) => c.prior === latent)
  // A conjugate pair exists but a condition of it fails: say which one and which node.
  const unknownHyper = records.find((c) => !c.hyperparametersKnown)
  if (unknownHyper !== undefined)
    return `the ${prior} prior of '${latent}' has parameters that depend on another latent, so its natural parameters are not fixed numbers`
  const unknownFixed = records.find((c) => !c.known)
  if (unknownFixed !== undefined)
    return `'${unknownFixed.likelihood}' (${unknownFixed.likelihoodFamily}) takes '${latent}' as its ${unknownFixed.parameter} but its other parameters depend on a latent, which the ${unknownFixed.pair.prior}-${unknownFixed.likelihoodFamily} update needs known`
  const shared = records.find((c) => !c.exclusive)
  if (shared !== undefined) {
    const others = kids.filter((k) => !records.some((r) => r.likelihood === k.name))
    const names = others.length > 0 ? quoted(others.map((k) => k.name)) : 'another node'
    return `'${latent}' is also read by ${names}, which is not a conjugate likelihood of it (${others
      .map((k) => `${k.kind} ${k.family ?? 'node'}`)
      .join(', ')})`
  }
  if (kids.length === 0)
    return `nothing reads '${latent}' (a ${prior} latent with no child), so no observation updates it`
  const latentKid = kids.find((k) => k.kind === 'latent')
  if (latentKid !== undefined)
    return `the latent '${latentKid.name}' (${latentKid.family ?? 'unknown'}) is built on '${latent}' (${prior}): two levels of latents have no single conjugate step`
  const observed = kids.find((k) => k.kind === 'observed')
  if (observed !== undefined)
    return `'${observed.name}' (${observed.family ?? 'unknown'}) reads '${latent}' (${prior}) in no conjugate pair of the library (a link function, a product or a lookup of it, or a family whose parameter has no conjugate prior)`
  const via = kids[0]
  return `'${latent}' (${prior}) enters the ${via?.kind ?? 'node'} node '${via?.name ?? 'a node'}', a function of latents that no conjugate update can invert, and not an observed likelihood`
}

/**
 * The verdict of `svi-conjugate-natural` on a model's analysis: it applies when every latent is a conjugate prior of observed
 * nodes (the exact condition of `conjugateMethod`), and otherwise names the first latent in the model that is not and what breaks
 * it, with `svi-natural` and `svi` as what to run instead.
 *
 * @param a - The analysis of a spec or a program.
 * @returns The verdict; its reason starts "no usable conjugate structure for" and the unusable latents, then the first one's cause.
 * @concept variational-inference
 * @example
 * ```ts
 * import { conjugateNaturalVerdict } from 'omai-engine/probprog/variational/methods'
 * import { analyseSpec, defineModel } from 'omai-engine/probprog/model'
 * import { normal } from 'omai-engine/probprog/model/dists'
 * const m = defineModel('hier', (b) => {
 *   const mu = b.latent('mu', normal(0, 5))
 *   const theta = b.latent('theta', normal(mu, 1))
 *   b.observe('y', normal(theta, 1), b.data('y', { dims: ['row'] }))
 * })
 * conjugateNaturalVerdict(analyseSpec(m)).reason.slice(0, 74) // => "no usable conjugate structure for mu: the latent 'theta' (normal) is built o"
 * ```
 */
export function conjugateNaturalVerdict(a: ModelAnalysis): Verdict {
  if (!a.hasLikelihood)
    return no(
      'observed nodes have no likelihood: the natural-gradient step needs observations to update a conjugate prior with (a density with no data has no posterior to find)',
      ['likelihood'],
      'add an observed node, or use svi to fit the density itself',
    )
  if (isProgramAnalysis(a)) {
    if (a.latent.length === 0) return no('no latent nodes', ['latent nodes'])
    const missing = a.latent.filter((n) => !a.conjugate.some((c) => c.prior === n))
    if (missing.length === 0 && a.fullyConjugate)
      return yes(
        `every latent site is a conjugate prior (${a.conjugate.map((c) => `${c.priorFamily}-${c.likelihood}`).join(', ')})`,
      )
    const first = missing[0] ?? a.latent[0] ?? ''
    const site = a.sites.find((s) => s.name === first)
    const what =
      missing.length === 0
        ? 'the conjugate structures overlap or the program has factors, so the updates are not independent'
        : `the site '${first}' (${site?.distribution ?? 'a latent'}) has no observed site that is conjugate to it`
    return no(
      `no usable conjugate structure for ${(missing.length === 0 ? a.latent : missing).join(', ')}: ${what}`,
      ['conjugate sites'],
      FIX,
    )
  }
  if (a.latent.length === 0) return no('no latent nodes', ['latent nodes'])
  const covered = new Set(
    a.conjugate.filter((c) => c.known && c.hyperparametersKnown && c.exclusive).map((c) => c.prior),
  )
  const missing = a.latent.filter((l) => !covered.has(l))
  if (missing.length > 0)
    return no(
      `no usable conjugate structure for ${missing.join(', ')}: ${breakerOfSpec(a, missing[0] as string)}`,
      ['conjugate sites'],
      FIX,
    )
  return yes(
    `every latent node is a conjugate prior (${a.conjugate.map((c) => `${c.priorFamily}-${c.likelihoodFamily}`).join(', ')})`,
  )
}
