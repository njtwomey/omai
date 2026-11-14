import { existsSync, readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { add, arange, toFlat } from '../../../tensor/index.ts'
import { unclaimedFailures, viGaps, viGapsRefusing } from './vi-gaps.ts'
import type { ViCell, ViVerdict } from './vi-matrix.ts'
import { viSettings } from './vi-settings.ts'
import { viTargets } from './vi-target-list.ts'

/** The committed digest: the verdicts of the default grid at the baseline, which the status page is generated from. */
const DIGEST = new URL('../../../../../../../docs/probprog/vi-digest.json', import.meta.url)

/** The cells of the committed digest as the matrix reports them (the fields the markers read). */
function cellsOfDigest(): readonly ViCell[] {
  const digest = JSON.parse(readFileSync(DIGEST, 'utf8')) as {
    items: Record<
      string,
      {
        exact: { verdict: ViVerdict; reason: string | null; steps: number; status: string; quantities: number }
        num: { meanError?: number; sdRatioMin?: number; sdRatioMax?: number }
      }
    >
  }
  const settings = new Map([...viSettings('all'), ...viSettings('default')].map((s) => [s.name, s]))
  const targets = new Map(viTargets.map((t) => [t.name, t]))
  return Object.entries(digest.items).map(([key, item]) => {
    const rest = key.slice('cell/'.length)
    const slash = rest.indexOf('/')
    const target = targets.get(rest.slice(0, slash))
    const setting = settings.get(rest.slice(slash + 1))
    if (target === undefined || setting === undefined)
      throw new Error(`the digest has a cell the suite does not: ${key}`)
    return {
      target: target.name,
      difficulty: target.difficulty,
      setting: setting.name,
      family: setting.family,
      ...(setting.guide === undefined ? {} : { guide: setting.guide }),
      ...(setting.estimator === undefined ? {} : { estimator: setting.estimator }),
      ...(setting.kind === undefined ? {} : { kind: setting.kind }),
      verdict: item.exact.verdict,
      reason: item.exact.reason ?? '',
      quantities: item.exact.quantities,
      steps: item.exact.steps,
      status: item.exact.status,
      seconds: 0,
      ...(item.num.meanError === undefined ? {} : { meanError: Number(item.num.meanError) }),
      ...(item.num.sdRatioMin === undefined ? {} : { sdRatioMin: Number(item.num.sdRatioMin) }),
      ...(item.num.sdRatioMax === undefined ? {} : { sdRatioMax: Number(item.num.sdRatioMax) }),
    }
  })
}

const cell = (over: Partial<ViCell>): ViCell => ({
  target: 'poisson-regression',
  difficulty: 'non-conjugate',
  setting: 'method:svi-natural[meanField]',
  family: 'mean-field',
  kind: 'svi-natural',
  verdict: 'wrong',
  reason: 'mean error 253.4 (a), sd ratio 0.00 to 0.00',
  quantities: 2,
  steps: 300,
  status: 'completed',
  seconds: 0,
  ...over,
})

describe('the gaps of variational inference', () => {
  it('are the thirty rows of the audit, each saying why, how it would be closed, how big that is and in which wave', () => {
    expect(new Set(viGaps.map((g) => g.id)).size).toBe(viGaps.length)
    const audit = viGaps.flatMap((g) => (g.audit === undefined ? [] : [g.audit])).sort((a, b) => a - b)
    expect(audit).toEqual(Array.from(toFlat(add(arange(30), 1))))
    for (const g of viGaps) {
      expect(g.title.length, g.id).toBeGreaterThan(15)
      expect(g.summary.length, g.id).toBeGreaterThan(40)
      expect(g.plan.length, g.id).toBeGreaterThan(10)
      expect(g.summary + g.plan, g.id).not.toMatch(/\b20\d\d-\d\d-\d\d\b|agent-/)
      if (g.status !== 'closed') expect(g.plan, g.id).toMatch(/Wave|wave/)
    }
  })

  it('close the gaps that wave 1 closed and name the wave of the rest', () => {
    const status = (audit: number): string | undefined => viGaps.find((g) => g.audit === audit)?.status
    for (const n of [12, 13, 14, 29]) expect(status(n), `gap ${n}`).toBe('closed')
    expect(viGaps.find((g) => g.audit === 3)?.plan).toMatch(/Wave 2c/)
    expect(viGaps.find((g) => g.audit === 1)?.plan).toMatch(/wave 2b/i)
    expect(viGaps.find((g) => g.audit === 8)?.plan).toMatch(/wave 2d/i)
    expect(viGaps.find((g) => g.audit === 21)?.plan).toMatch(/wave 3a/i)
  })

  it('say honestly where each gap of the audit stands after the waves that merged: closed, partly, being investigated or open', () => {
    const status = (audit: number): string | undefined => viGaps.find((g) => g.audit === audit)?.status
    for (const n of [1, 2, 4, 5, 6, 8, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 25, 28, 29])
      expect(status(n), `gap ${n}`).toBe('closed')
    for (const n of [3, 7, 9, 10, 18, 19, 23, 24, 27, 30]) expect(status(n), `gap ${n}`).toBe('partly')
    // the wave that is running
    expect(status(26)).toBe('investigating')
  })

  it('keep the shortfalls the waves left open apart from the audit: what was not built, and what a built piece does not do', () => {
    const found = viGaps.filter((g) => g.audit === undefined).map((g) => g.id)
    for (const id of [
      'rebar-relax',
      'nvil-baseline',
      'wake-sleep-sleep-phase',
      'dadvi-subsampled',
      'vogn-vadam',
      'laplace-networks',
      'bayesian-convolution',
      'dais-guides',
      'svgp-multi-output',
      'variational-sbc-ana',
      'khat-tape-path',
      'init-params-unknown-name',
      'pgm-mean-field-arrays',
      'collapsed-vi-has-no-target',
      'svi-graph-no-local-edge',
    ])
      expect(found, id).toContain(id)
    for (const g of viGaps.filter((x) => x.audit === undefined && x.status !== 'closed'))
      expect(g.plan, g.id).toMatch(/wave|Wave|decision/)
  })

  it('derive the cells a gap claims from the matrix by its markers, and only the failing and refused ones', () => {
    const wrong = cell({})
    const claimed = viGapsRefusing([wrong, cell({ verdict: 'agrees', reason: 'within the tolerance' })]).filter(
      (g) => g.claims.length > 0,
    )
    expect(claimed.map((g) => [g.id, g.claims])).toEqual([
      ['natural-gradient-silent-divergence', ['poisson-regression / method:svi-natural[meanField]']],
    ])
    // a marker is a conjunction of `field:phrase` conditions
    expect(
      viGapsRefusing([cell({ kind: 'svi-trace-graph', setting: 'method:svi-trace-graph' })]).every(
        (g) => g.claims.length === 0,
      ),
    ).toBe(true)
    // the exported list names nothing: `claims` are derived
    expect(viGaps.every((g) => g.claims.length === 0)).toBe(true)
  })

  it('see a failure nobody has written down: a failing cell no marker matches is unclaimed', () => {
    expect(unclaimedFailures([cell({ kind: 'svi-trace-graph', setting: 'method:svi-trace-graph' })])).toEqual([
      'poisson-regression / method:svi-trace-graph',
    ])
    expect(unclaimedFailures([cell({})])).toEqual([])
    // an agreement, a declared difference, a refusal and a run that says it did not settle are not failures to claim
    for (const verdict of ['agrees', 'differs as declared', 'refused', 'unconverged'] as const)
      expect(
        unclaimedFailures([cell({ verdict, kind: 'svi-trace-graph', setting: 'method:svi-trace-graph' })]),
      ).toEqual([])
  })

  it.runIf(existsSync(DIGEST))(
    'claim every failing cell of the default grid, so no failure is an orphan (the matrix of the committed digest)',
    () => {
      const cells = cellsOfDigest()
      expect(cells.length).toBeGreaterThan(500)
      expect(unclaimedFailures(cells)).toEqual([])
      const failing = cells.filter((c) => c.verdict === 'wrong' || c.verdict === 'diverged')
      const claims = viGapsRefusing(cells).flatMap((g) => g.claims)
      for (const c of failing) expect(claims, `${c.target} / ${c.setting}`).toContain(`${c.target} / ${c.setting}`)
    },
  )
})
