import { describe, expect, it } from 'vitest'
import { toFlat } from '../../../tensor/index.ts'
import { Log, session } from '../../../trace/index.ts'
import { analysisOf, methodKinds, vmpSpecMethod } from '../../inference/index.ts'
import { benchmarkModels, ldaLite, ldaLiteTruth } from '../../models/index.ts'
import type { Posterior } from '../../posterior.ts'
import { collapsedSviMethod } from './svi-collapsed-method.ts'
import { sviExtraKinds, variationalKinds } from './svi-kinds.ts'

const meanOf = (p: Posterior | undefined, site: string): number[] => toFlat(p?.mean(site) as never)
const verdictOf = (name: string) => {
  const m = benchmarkModels().find((x) => x.name === name)
  if (m === undefined) throw new Error(`no benchmark model ${name}`)
  return collapsedSviMethod(m.bound()).check?.(analysisOf(m.bound())) as {
    applies: boolean
    reason: string
    hint?: string
  }
}

describe('svi-collapsed: what it accepts', () => {
  it('is a kind of methodKinds and of variationalKinds with no table entry', () => {
    expect(Object.keys(sviExtraKinds)).toContain('svi-collapsed')
    expect(typeof methodKinds['svi-collapsed']).toBe('function')
    expect(variationalKinds['svi-collapsed']).toEqual({ guides: [], estimators: [], inits: [] })
  })

  it('applies to the topic model alone of the 27 benchmark models, and says what the others lack', () => {
    const verdicts = benchmarkModels().map((m) => [m.name, verdictOf(m.name)] as const)
    expect(verdicts.filter(([, v]) => v.applies).map(([n]) => n)).toEqual(['lda-lite'])
    const reason = (n: string): string => verdicts.find(([m]) => m === n)?.[1].reason ?? ''
    expect(reason('normal-normal')).toContain('has no Dirichlet, categorical latent')
    expect(reason('clutter-problem')).toContain('is a gate that does not choose a categorical word by a discrete label')
    expect(reason('gaussian-process-regression')).toContain('the factor graph does not compile')
    expect(verdictOf('lda-lite').reason).toBe('15 tokens in 3 groups, 2 components over 4 words')
    expect(verdictOf('normal-normal').hint).toBe('use svi-graph (a conjugate model with rows) or svi')
  })

  it('refuses a program', () => {
    const v = collapsedSviMethod(() => undefined).check?.(analysisOf(() => undefined))
    expect(v?.applies).toBe(false)
    expect(v?.reason).toContain('closure program has no factor graph')
  })
})

describe('svi-collapsed on LDA-lite, against batch variational Bayes and the exact posterior of the topics', () => {
  const bound = ldaLite.bound()
  const truth = ldaLiteTruth(ldaLite.data.data['w'] as number[][])
  const exactZ = [...Array(15).keys()].map((i) => truth.marginals[`z[${i}]`]?.mean as number)
  const error = (p: Posterior | undefined): number => {
    const z = meanOf(p, 'z')
    return z.reduce((s, v, i) => s + Math.abs(v - (exactZ[i] as number)), 0) / z.length
  }
  const batch = vmpSpecMethod(bound, { plates: 'expand' })
  const sb = session(batch, { steps: 300, mode: 'eager' })
  const pb = batch.posterior?.(sb.state, sb.config)

  const m = collapsedSviMethod(bound)
  const s = session(m, {
    steps: 600,
    mode: 'eager',
    config: { start: 'uniform' },
    logs: { 'svi/elbo': Log(), 'svi/change': Log() },
  })
  const p = m.posterior?.(s.state, s.config)

  it('converges and gives the labels, the weights of each document and the topics in the spec shapes', () => {
    expect(s.status).toBe('converged')
    expect(p?.sites).toEqual(['theta', 'phi', 'z'])
    expect(p?.mean('theta').shape).toEqual([3, 2])
    expect(p?.mean('phi').shape).toEqual([2, 4])
    expect(p?.mean('z').shape).toEqual([3, 5])
    // a Dirichlet posterior at the expected counts: the weights of a document sum to one
    const theta = meanOf(p, 'theta')
    expect((theta[0] as number) + (theta[1] as number)).toBeCloseTo(1, 12)
  })

  it('has labels closer to the exact posterior than batch variational message passing (mean absolute error of P(topic 1))', () => {
    // measured: 0.2303 for coordinate-ascent VB, 0.1126 collapsed
    expect(error(p)).toBeLessThan(error(pb))
    expect(error(p)).toBeLessThan(0.13)
  })

  it('has a bound above the mean-field bound of batch VMP and below the log evidence', () => {
    const collapsed = p?.logEvidence?.value as number
    expect(p?.logEvidence?.method).toBe('collapsed-bound (all)')
    expect(collapsed).toBeGreaterThan(pb?.logEvidence?.value as number)
    expect(collapsed).toBeLessThan(truth.logEvidence as number)
  })

  it('logs the collapsed bound and the change on the tape', () => {
    const events = s.run().events.flatMap((e) => (e.type === 'metric' ? [e] : []))
    const names = new Set(events.map((e) => e.name))
    expect(names.has('svi/elbo')).toBe(true)
    expect(names.has('svi/change')).toBe(true)
  })

  it('with the weights collapsed only the words keep a mean-field distribution: between the two', () => {
    const w = collapsedSviMethod(bound)
    const sw = session(w, { steps: 600, mode: 'eager', config: { start: 'uniform', collapse: 'weights' } })
    const pw = w.posterior?.(sw.state, sw.config)
    expect(pw?.logEvidence?.method).toBe('collapsed-bound (weights)')
    expect(error(pw)).toBeLessThan(error(pb))
    expect(error(p)).toBeLessThan(error(pw))
  })
})
