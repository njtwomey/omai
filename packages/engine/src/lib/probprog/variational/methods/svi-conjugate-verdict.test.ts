import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { observe, plate, sample } from '../../index.ts'
import { analysisOf } from '../../inference/index.ts'
import * as md from '../../model/dists/index.ts'
import { analyseSpec, defineModel } from '../../model/index.ts'
import { benchmarkModels } from '../../models/index.ts'
import { conjugateNaturalVerdict } from './svi-conjugate-verdict.ts'

const verdictOf = (name: string) => {
  const m = benchmarkModels().find((x) => x.name === name)
  if (m === undefined) throw new Error(`no benchmark model ${name}`)
  return conjugateNaturalVerdict(analysisOf(m.bound()))
}

describe('the sentence of svi-conjugate-natural (gap 30)', () => {
  it('accepts the three conjugate models', () => {
    for (const name of ['beta-bernoulli', 'normal-normal', 'gamma-poisson']) expect(verdictOf(name).applies).toBe(true)
  })

  // The first latent that is not a conjugate prior, the node that breaks it, and what to run instead.
  const pinned: readonly (readonly [string, string])[] = [
    [
      'logistic-regression',
      "no usable conjugate structure for w: 'y' (bernoulli) reads 'w' (normal) in no conjugate pair of the library",
    ],
    [
      'eight-schools-centred',
      "no usable conjugate structure for mu, tau, theta: the latent 'theta' (normal) is built on 'mu' (normal): two levels of latents have no single conjugate step",
    ],
    [
      'lda-lite',
      "no usable conjugate structure for theta, z: the latent 'z' (categorical) is built on 'theta' (dirichlet)",
    ],
    [
      'ar1-state-space',
      "no usable conjugate structure for x: 'x' is a recurrence (a scan of normal states read by 'y')",
    ],
    [
      'eight-schools-non-centred',
      "no usable conjugate structure for mu, tau, z: 'mu' (normal) enters the derived node 'theta'",
    ],
    ['funnel-centred', 'observed nodes have no likelihood'],
  ]
  for (const [name, text] of pinned) {
    it(`${name}: ${text.slice(0, 50)}`, () => {
      const v = verdictOf(name)
      expect(v.applies).toBe(false)
      expect(v.reason).toContain(text)
      expect(v.missing.length).toBeGreaterThan(0)
    })
  }

  it('names what to run instead', () => {
    const v = verdictOf('logistic-regression')
    expect(v.hint).toBe('use svi-natural (any differentiable model, a Gaussian guide) or svi')
  })

  it('says which condition of a conjugate pair fails: an unknown scale, a latent built on another', () => {
    const unknownScale = defineModel('unknown-scale', (b) => {
      const mu = b.latent('mu', md.normal(0, 5))
      const sd = b.latent('sd', md.halfNormal(1))
      b.observe('y', md.normal(mu, sd), b.data('y', { dims: ['row'] }))
    })
    expect(conjugateNaturalVerdict(analyseSpec(unknownScale)).reason).toContain(
      "'y' (normal) takes 'mu' as its loc but its other parameters depend on a latent",
    )
    const latentPrior = defineModel('latent-prior', (b) => {
      const s = b.latent('s', md.halfNormal(1))
      const mu = b.latent('mu', md.normal(0, s))
      b.observe('y', md.normal(mu, 1), b.data('y', { dims: ['row'] }))
    })
    expect(conjugateNaturalVerdict(analyseSpec(latentPrior)).reason).toContain(
      "the latent 'mu' (normal) is built on 's' (halfNormal)",
    )
  })

  it('reads a program too: a conjugate program applies, one with an unobserved latent names the site', () => {
    const conjugate = () => {
      const m = sample('m', normal(0, 1))
      plate('n', 2, () => observe('y', normal(m, 1), [1, 2]))
    }
    expect(conjugateNaturalVerdict(analysisOf(conjugate)).applies).toBe(true)
    const stray = () => {
      const m = sample('m', normal(0, 1))
      sample('free', normal(m, 1))
      observe('y', normal(m, 1), 1)
    }
    const v = conjugateNaturalVerdict(analysisOf(stray))
    expect(v.applies).toBe(false)
    expect(v.reason).toContain('no usable conjugate structure for')
    expect(v.hint).toContain('svi-natural')
  })
})
