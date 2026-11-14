import { describe, expect, it } from 'vitest'
import { viApplies, viSettings, viTargets } from '../packages/engine/src/lib/probprog/variational/index.ts'
import { canonical } from './digest-common.ts'
import {
  cellChosen,
  cellItem,
  compactVi,
  compareVi,
  computeViDigest,
  defaultViTolerances,
  fastTargetNames,
  fastTargets,
  type ViDigest,
  type ViItem,
  viDigestText,
} from './vi-digest-core.ts'

// The digest machinery on two cheap cells (the full run is `make vi-digest`): two runs agree to the bit, a perturbed digest is
// caught at the right level, and `--only` chooses by target, setting, family, difficulty or key.
const only = ['cell/normal-normal-mean/method:laplace', 'cell/gaussian-2d-correlated/method:vmp']

/** A copy of a digest with one item replaced by `f` of it. */
function altered(d: ViDigest, key: string, f: (it: ViItem) => ViItem): ViDigest {
  return { ...d, items: { ...d.items, [key]: f(d.items[key] as ViItem) } }
}

/** The fields of a cell's item that the tests move. */
interface Parts {
  exact: { verdict: string; steps: number }
  num: { meanError: number; sdRatioMax: number; elboGap?: number }
}

const first = 'cell/normal-normal-mean/method:laplace'

describe('vi-digest', () => {
  it('is the same on two runs, byte for byte, and covers the cells and the registry', () => {
    const a = computeViDigest({ only })
    const b = computeViDigest({ only })
    expect(viDigestText(compactVi(a))).toBe(viDigestText(compactVi(b)))
    expect(Object.keys(a.items)).toEqual([...only].sort())
    const item = a.items[first] as ViItem
    const parts = item as unknown as Parts
    expect(parts.exact.verdict).toBe('agrees')
    expect(parts.exact.steps).toBeGreaterThan(0)
    expect(parts.num.meanError).toBeLessThan(0.3)
    expect(parts.num.elboGap).toBeUndefined()
    expect(item.bits).toMatch(/^[0-9a-f]{64}$/)
    const registry = a.registry as {
      estimators: { name: string }[]
      guides: { name: string }[]
      settings: { name: string }[]
      targets: { name: string }[]
    }
    expect(registry.estimators.map((e) => e.name)).toContain('stl')
    expect(registry.guides.map((g) => g.name)).toContain('autoMultivariateNormal')
    expect(registry.settings).toHaveLength(viSettings('default').length)
    expect(registry.targets).toHaveLength(viTargets.length)
    const same = compareVi(compactVi(a), compactVi(b), defaultViTolerances, undefined)
    expect(same.level).toBe('bits')
    expect(same.moves).toEqual([])
  }, 120_000)

  it('sees a value that moved, at the level of the move', () => {
    const digest = computeViDigest({ only: [first] })
    const base = compactVi(digest)
    const bump = (rel: number) =>
      compareVi(
        base,
        compactVi(
          altered(digest, first, (it) => {
            const num = (it as unknown as Parts).num
            return { ...it, num: { ...num, meanError: num.meanError * (1 + rel) } } as ViItem
          }),
        ),
        defaultViTolerances,
        [first],
      )
    // within the tolerance: tolerant, with the bits hash unchanged only if the digits are
    expect(bump(1e-9).level).toBe('tolerant')
    // beyond it: a failure
    const far = bump(1e-3)
    expect(far.level).toBe('none')
    expect(far.moves.some((m) => m.path === 'num.meanError' && m.level === 'number')).toBe(true)
    // a verdict is compared as text
    const flipped = compareVi(
      base,
      compactVi(
        altered(digest, first, (it) => ({ ...it, exact: { ...(it.exact as object), verdict: 'wrong' } }) as ViItem),
      ),
      defaultViTolerances,
      [first],
    )
    expect(flipped.level).toBe('none')
    expect(flipped.moves[0]?.path).toBe('exact.verdict')
    // a cell that is missing from one side
    const missing = compareVi(base, { ...base, items: {} }, defaultViTolerances, [first])
    expect(missing.moves[0]?.path).toBe('(cell)')
    expect(missing.level).toBe('none')
  }, 120_000)

  it('reaches EXACT when only the last digits differ, and keeps the numbers a cell reports', () => {
    const digest = computeViDigest({ only: [first] })
    const base = compactVi(digest)
    const item = digest.items[first] as ViItem
    const nudged = compactVi({
      ...digest,
      items: {
        [first]: { ...item, bits: 'f'.repeat(64) },
      },
    })
    expect(compareVi(base, nudged, defaultViTolerances, [first]).level).toBe('exact')
    // a number kept in the file is rounded to 12 digits; the hash keeps the full precision
    const text = viDigestText(base)
    expect(text).toContain(`"${first}"`)
    expect(canonical(base.items[first]).length).toBeGreaterThan(50)
  }, 120_000)

  it('chooses cells by target, setting, family, difficulty or key', () => {
    const target = viTargets.find((t) => t.name === 'gaussian-2d-correlated')
    const setting = viSettings('default').find((s) => s.name === 'autoMultivariateNormal/stl')
    expect(target).toBeDefined()
    expect(setting).toBeDefined()
    if (target === undefined || setting === undefined) return
    expect(cellChosen(undefined, target, setting)).toBe(true)
    expect(cellChosen(['gaussian-2d'], target, setting)).toBe(true)
    expect(cellChosen(['autoMultivariate'], target, setting)).toBe(true)
    expect(cellChosen(['full-rank'], target, setting)).toBe(true)
    expect(cellChosen(['correlated'], target, setting)).toBe(true)
    expect(cellChosen(['cell/gaussian-2d-correlated/autoMultivariateNormal/stl'], target, setting)).toBe(true)
    expect(cellChosen(['funnel', 'banana'], target, setting)).toBe(false)
  })

  it('keeps a fast subset that reaches every setting, every external method and the batch, and most difficulties', () => {
    const fast = fastTargets()
    expect(fast.map((t) => t.name)).toHaveLength(fastTargetNames.length)
    const difficulties = new Set(fast.map((t) => t.difficulty))
    expect(difficulties.size).toBeGreaterThanOrEqual(11)
    for (const t of viTargets.filter((x) => x.subsample !== undefined || x.external !== undefined))
      expect(
        fast.some((f) => f.name === t.name),
        t.name,
      ).toBe(true)
    // every setting of the grid has at least one cell on the fast targets, and the subset is a third of the suite at most
    for (const s of viSettings('default'))
      expect(
        fast.some((t) => viApplies(t, s)),
        s.name,
      ).toBe(true)
    expect(fast.length).toBeLessThanOrEqual(viTargets.length / 3 + 1)
  })

  it('leaves the seconds out of a cell and the reason of a measured failure (a formatted number)', () => {
    const base = {
      target: 't',
      difficulty: 'conjugate',
      setting: 's',
      family: 'mean-field',
      verdict: 'wrong',
      reason: 'mean error 1.23 (x), sd ratio 0.40 to 0.50',
      quantities: 2,
      steps: 10,
      status: 'completed',
      seconds: 12.5,
      meanError: 1.23456,
    } as const
    const item = cellItem(base)
    expect(JSON.stringify(item)).not.toContain('12.5')
    expect((item.exact as { reason: string | null }).reason).toBeNull()
    expect(
      (cellItem({ ...base, verdict: 'refused', reason: 'no usable conjugate structure' }).exact as { reason: string })
        .reason,
    ).toBe('no usable conjugate structure')
  })
})
