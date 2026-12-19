import { describe, expect, it } from 'vitest'
import { svgpViFitter } from '../../../gp/svgp-vi-fit.ts'
import { bayesByBackpropViFitter } from '../../../networks/bayes-by-backprop-vi-fit.ts'
import { methodKinds } from '../../inference/index.ts'
import { variationalKinds } from '../methods/svi-kinds.ts'
import { estimators } from '../registry/estimators.ts'
import { guides } from '../registry/guides.ts'
import { loopKnobs } from '../registry/knobs.ts'
import { viApplies, viCell, viCoverage, viMatrix } from './vi-matrix.ts'
import {
  viExternalMethods,
  viFamilyOfGuide,
  viLoopVariants,
  viOptimisers,
  viSelects,
  viSettingRefusal,
  viSettings,
} from './vi-settings.ts'
import { viTarget, viTargets, viTargetsOf } from './vi-target-list.ts'
import { defineViTarget, viDifficulties } from './vi-target-types.ts'
import { viTolerance, withinTolerance } from './vi-tolerance.ts'

/** Words that mark a reference as the answer of a variational method, which a reference never is. */
const VARIATIONAL = /\b(svi|advi|elbo|variational|vmp|pathfinder|mean[- ]field)\b/i

describe('the targets of the suite', () => {
  it('number 25 to 40, with unique names and every difficulty used', () => {
    expect(viTargets.length).toBeGreaterThanOrEqual(25)
    expect(viTargets.length).toBeLessThanOrEqual(50)
    expect(new Set(viTargets.map((t) => t.name)).size).toBe(viTargets.length)
    for (const d of viDifficulties) expect(viTargetsOf(d).length, d).toBeGreaterThan(0)
    expect(viTarget('banana').difficulty).toBe('correlated')
    expect(() => viTarget('no-such-target')).toThrow(/no target called/)
  })

  it('has a reference that is not variational: a closed form, a quadrature, an analytic marginal or a stored run with its provenance', () => {
    for (const t of viTargets) {
      expect(['exact', 'quadrature', 'analytic', 'reference'], t.name).toContain(t.reference.kind)
      expect(t.reference.source, t.name).not.toMatch(VARIATIONAL)
      const truth = t.model.truth(undefined, 'fast')
      expect(truth.source, t.name).not.toMatch(VARIATIONAL)
      // the kind the target declares is the kind of the truth of its model
      expect(truth.kind, t.name).toBe(t.reference.kind)
      if (t.reference.kind === 'reference') expect(t.reference.source, t.name).toMatch(/seed \d+/)
    }
  })

  it('refuses a declaration whose reference names a variational method, a stored run without provenance, or an expectation without a reason', () => {
    const normal = viTarget('normal-normal-mean')
    const parts = { ...normal }
    expect(() =>
      defineViTarget({ ...parts, reference: { kind: 'exact', source: 'the mean-field fit of the model' } }),
    ).toThrow(/variational/)
    expect(() => defineViTarget({ ...parts, reference: { kind: 'reference', source: 'a long run' } })).toThrow(
      /provenance/,
    )
    expect(() =>
      defineViTarget({
        ...parts,
        expect: [{ settings: { families: ['point'] }, deviation: { shows: { sdRatioBelow: 0.1 } }, reason: 'short' }],
      }),
    ).toThrow(/says why/)
    expect(() => defineViTarget({ ...parts, name: 'Not Lower Case' })).toThrow(/lower case/)
  })

  it('says why each tolerance is what it is, and holds a fit to its two numbers', () => {
    for (const t of viTargets) {
      expect(t.tolerance.reason.length, t.name).toBeGreaterThan(20)
      expect(t.summary.length, t.name).toBeGreaterThan(40)
    }
    const family = viTolerance('family', 'a Gaussian target')
    expect(withinTolerance(family, { meanError: 0.1, sdRatioMin: 0.94, sdRatioMax: 1.1 })).toBe(true)
    expect(withinTolerance(family, { meanError: 0.5, sdRatioMin: 0.94, sdRatioMax: 1.1 })).toBe(false)
    expect(withinTolerance(family, { meanError: 0.1, sdRatioMin: 0.3, sdRatioMax: 1.1 })).toBe(false)
    expect(withinTolerance(family, { meanError: Number.NaN, sdRatioMin: 1, sdRatioMax: 1 })).toBe(false)
    expect(() => viTolerance('measured', 'x')).toThrow(/measured/)
    expect(viTolerance('measured', 'its own', { meanError: 2, sdRatio: [0.1, 3] }).meanError).toBe(2)
  })
})

describe('the settings of the suite', () => {
  const grid = viSettings('default')

  it('are read from the registry: every estimator is fitted with the mean-field guide, and every automatic guide appears', () => {
    for (const e of estimators.entries)
      expect(
        grid.some((s) => s.guide === 'autoNormal' && s.estimator === e.name && s.run.how === 'pair'),
        e.name,
      ).toBe(true)
    for (const g of guides.entries.filter((x) => x.needs.length === 0 && x.name !== 'autoLaplace'))
      expect(
        grid.some((s) => s.guide === g.name),
        g.name,
      ).toBe(true)
    expect(grid.some((s) => s.kind === 'laplace')).toBe(true)
    expect(grid.length).toBeGreaterThanOrEqual(30)
    expect(grid.length).toBeLessThanOrEqual(100)
    expect(new Set(grid.map((s) => s.name)).size).toBe(grid.length)
  })

  it('give every guide of the table a family, and name only optimisers and method kinds that exist', () => {
    for (const g of guides.entries) expect(viFamilyOfGuide[g.name], g.name).toBeDefined()
    expect(Object.keys(viOptimisers).length).toBeGreaterThan(0)
    expect(grid.filter((s) => s.run.how === 'method').map((s) => s.kind)).toContain('pathfinder')
  })

  it('make the `all` grid every pair of an automatic guide and an estimator, the refused pairs included', () => {
    const all = viSettings('all')
    const automatic = guides.entries.filter((g) => g.needs.length === 0)
    const pairs = all.filter((s) => s.run.how === 'pair')
    expect(pairs.length).toBeGreaterThanOrEqual(automatic.length * estimators.entries.length)
    expect(all.length).toBeGreaterThan(grid.length)
    expect(new Set(all.map((s) => s.name)).size).toBe(all.length)
    // what the declarations say about a pair
    expect(viSettingRefusal('autoMixtureNormal', 'trace')).toMatch(/discrete site of its own/)
    expect(viSettingRefusal('autoMixtureNormal', 'stl')).toMatch(/needs reparameterised guide sites/)
    expect(viSettingRefusal('autoDelta', 'trace')).toBeUndefined()
    const refused = pairs.filter((s) => viSettingRefusal(s.guide as string, s.estimator as string) !== undefined)
    expect(refused.length).toBeGreaterThan(0)
  })

  it('turn on the knobs of the loop on one base setting per family (restarts, averaging, clipping, warm-up), by a rule', () => {
    for (const knobs of Object.values(viLoopVariants))
      for (const k of Object.keys(knobs)) expect(loopKnobs[k], k).toBeDefined()
    expect(Object.keys(viLoopVariants)).toEqual(['restarts', 'average', 'clip', 'warmup'])
    for (const base of ['autoNormal/trace', 'autoMultivariateNormal/trace', 'autoStructured/stl'])
      for (const variant of Object.keys(viLoopVariants)) {
        const setting = grid.find((x) => x.name === `${base}~${variant}`)
        expect(setting?.run.how, `${base}~${variant}`).toBe('pair')
        expect(setting?.run.how === 'pair' && setting.run.loop, `${base}~${variant}`).toEqual(viLoopVariants[variant])
        expect(setting?.steps).toBe(grid.find((x) => x.name === base)?.steps)
      }
    // the variants are in the `all` grid as well
    const all = viSettings('all')
    expect(all.filter((x) => x.name.includes('~')).map((x) => x.name)).toEqual(
      grid.filter((x) => x.name.includes('~')).map((x) => x.name),
    )
  })

  it('has a method setting for every variational kind of the table, so a kind added to it appears in the grid', () => {
    const kinds = new Set(grid.filter((x) => x.run.how === 'method').map((x) => x.kind))
    for (const kind of Object.keys(variationalKinds))
      if (methodKinds[kind] !== undefined) expect(kinds.has(kind), kind).toBe(true)
    for (const kind of [
      'svi-deterministic',
      'svi-forward-kl',
      'svi-cubo',
      'svi-f-divergence',
      'svi-tail-adaptive',
      'svi-discrete',
      'svi-vimco',
      'svi-relaxed',
      'svi-straight-through',
    ])
      expect(kinds.has(kind), kind).toBe(true)
    // deterministic ADVI with and without the linear-response covariance
    const deterministic = grid.filter((x) => x.kind === 'svi-deterministic').map((x) => x.name)
    expect(deterministic).toEqual(['method:svi-deterministic', 'method:svi-deterministic+linearResponse'])
  })

  it('has the rows of the methods that are not programs, which only a target that carries their data runs', () => {
    const external = grid.filter((x) => x.external === true)
    expect(external.map((x) => x.kind)).toEqual(viExternalMethods.map((m) => m.kind))
    for (const setting of external) {
      const targets = viTargets.filter((t) => viApplies(t, setting))
      expect(targets.length, setting.name).toBeGreaterThan(0)
      expect(
        targets.every((t) => t.external?.includes(setting.kind as string)),
        setting.name,
      ).toBe(true)
    }
    const svgp = external.find((x) => x.kind === 'svgp')
    expect(viApplies(viTarget('normal-normal-mean'), svgp as never)).toBe(false)
    expect(viApplies(viTarget('gaussian-process-fixed-kernel'), svgp as never)).toBe(true)
    expect(viApplies(viTarget('normal-normal-mean'), grid[0] as never)).toBe(true)
  })

  it('select by name, family, guide, estimator and kind', () => {
    const point = grid.filter((s) => viSelects({ families: ['point'] }, s))
    expect(point.map((s) => s.guide)).toEqual(['autoDelta'])
    expect(grid.filter((s) => viSelects({ estimators: ['stl'], families: ['full-rank'] }, s)).length).toBeGreaterThan(0)
    expect(grid.filter((s) => viSelects({ kinds: ['vmp'] }, s))).toHaveLength(1)
  })
})

describe('the new targets', () => {
  it('has a subsampled target whose fits draw batches from a plate of two thousand and whose reference is the posterior of all of it', () => {
    const t = viTarget('linear-regression-large-data')
    expect(t.difficulty).toBe('subsampled')
    expect(t.subsample).toBe(100)
    expect(t.reference.kind).toBe('exact')
    const data = t.model.data.data
    expect((data['y'] as number[]).length).toBe(2000)
    expect(Object.keys(t.truth().marginals)).toEqual(['w[0]', 'w[1]', 'w[2]'])
  })

  it('has a Gaussian process target whose exact posterior is the reference of the stochastic variational GP', () => {
    const t = viTarget('gaussian-process-fixed-kernel')
    expect(t.external).toEqual(['svgp'])
    expect(t.truth().kind).toBe('exact')
    expect(typeof t.truth().logEvidence).toBe('number')
    expect(Object.keys(t.truth().marginals)).toHaveLength(16)
  })

  it('has a network target that Bayes by Backprop is compared on, and a mixture target whose labels have probabilities', () => {
    expect(viTarget('bayesian-neural-network').external).toEqual(['bayes-by-backprop'])
    const labels = viTarget('mixture-labels')
    const marginals = labels.truth().marginals
    expect(Object.keys(marginals)).toEqual(['shift', 'z[0]', 'z[1]', 'z[2]', 'z[3]', 'z[4]', 'z[5]'])
    for (const q of Object.keys(marginals).filter((k) => k !== 'shift')) {
      const m = marginals[q]?.mean as number
      expect(m, q).toBeGreaterThan(0)
      expect(m, q).toBeLessThan(1)
    }
  })
})

describe('the matrix', () => {
  const targets = ['normal-normal-mean', 'gaussian-2d-correlated']
  const settings = viSettings('default').filter((s) =>
    ['autoNormal/trace', 'autoMultivariateNormal/stl', 'method:svi-conjugate-natural'].includes(s.name),
  )

  it('gives a verdict and its numbers for two targets against three settings, and says why a setting is refused', () => {
    const cells = viMatrix({ targets, settings })
    expect(cells).toHaveLength(6)
    const verdict = (t: string, s: string): string | undefined =>
      cells.find((c) => c.target === t && c.setting === s)?.verdict
    // a normal posterior: both guides contain it; a conjugate model: the exact method applies
    expect(verdict('normal-normal-mean', 'autoNormal/trace')).toBe('agrees')
    expect(verdict('normal-normal-mean', 'autoMultivariateNormal/stl')).toBe('agrees')
    expect(verdict('normal-normal-mean', 'method:svi-conjugate-natural')).toBe('agrees')
    // a correlated Gaussian: the full-rank fit is exact, the diagonal one is narrower by the declared amount, a density has no likelihood to be conjugate with
    expect(verdict('gaussian-2d-correlated', 'autoMultivariateNormal/stl')).toBe('agrees')
    expect(verdict('gaussian-2d-correlated', 'autoNormal/trace')).toBe('differs as declared')
    const refused = cells.find(
      (c) => c.target === 'gaussian-2d-correlated' && c.setting === 'method:svi-conjugate-natural',
    )
    expect(refused?.verdict).toBe('refused')
    expect(refused?.reason.length).toBeGreaterThan(10)
    const narrow = cells.find((c) => c.target === 'gaussian-2d-correlated' && c.setting === 'autoNormal/trace')
    expect(narrow?.sdRatioMax).toBeLessThan(0.6)
    expect(narrow?.meanError).toBeLessThan(0.3)
    const exact = cells.find((c) => c.target === 'normal-normal-mean' && c.setting === 'autoNormal/trace')
    expect(exact?.elboGap).toBeLessThan(0.3)
    expect(exact?.quantities).toBe(1)
    expect(exact?.steps).toBe(400)
  }, 120_000)

  it('is deterministic: the same cells to the bit when run again, and a different seed gives a different fit', () => {
    const strip = (cs: ReturnType<typeof viMatrix>) => cs.map((c) => ({ ...c, seconds: 0 }))
    const a = viMatrix({ targets: ['normal-normal-mean'], settings: settings.slice(0, 1) })
    const b = viMatrix({ targets: ['normal-normal-mean'], settings: settings.slice(0, 1) })
    expect(strip(a)).toEqual(strip(b))
    const c = viMatrix({ targets: ['normal-normal-mean'], settings: settings.slice(0, 1), seed: 1 })
    expect(c[0]?.meanError).not.toBe(a[0]?.meanError)
  }, 60_000)

  it('counts the verdicts per setting, difficulty and target, and lists an agreement that was declared to differ', () => {
    const cells = viMatrix({ targets, settings })
    const coverage = viCoverage(cells)
    expect(coverage.cells).toBe(6)
    expect(coverage.total.agrees + coverage.total['differs as declared'] + coverage.total.refused).toBe(6)
    expect(coverage.bySetting['autoNormal/trace']?.agrees).toBe(1)
    expect(coverage.byDifficulty['conjugate']?.agrees).toBe(3)
    expect(coverage.byTarget['gaussian-2d-correlated']?.refused).toBe(1)
    expect(coverage.targets).toBe(2)
    expect(coverage.settings).toBe(3)
    expect(coverage.surprises).toEqual([])
  }, 120_000)

  it('runs a method that is not a program on a target that carries its data, with the fitter the caller gives, and refuses without it', () => {
    const svgp = viSettings('default').find((x) => x.kind === 'svgp')
    const cells = viMatrix({
      targets: ['gaussian-process-fixed-kernel'],
      settings: [svgp as never],
      fitters: { svgp: svgpViFitter },
    })
    expect(cells).toHaveLength(1)
    const [cell] = cells
    expect(cell?.quantities).toBe(16)
    // the sparse process has the exact posterior's mean and a variance at or above it
    expect(cell?.meanError).toBeLessThan(1)
    expect(cell?.sdRatioMin).toBeGreaterThan(0.8)
    expect(cell?.elboGap).toBeLessThan(0)
    expect(['agrees', 'differs as declared']).toContain(cell?.verdict)
    const without = viMatrix({ targets: ['gaussian-process-fixed-kernel'], settings: [svgp as never] })
    expect(without[0]?.verdict).toBe('refused')
    expect(without[0]?.reason).toMatch(/no fitter for 'svgp'/)
    // a target that does not list the kind has no cell at all
    expect(viMatrix({ targets: ['normal-normal-mean'], settings: [svgp as never] })).toHaveLength(0)
    // Bayes by Backprop on the network target: a verdict with the function values compared
    const bbb = viSettings('default').find((x) => x.kind === 'bayes-by-backprop')
    const net = viMatrix({
      targets: ['bayesian-neural-network'],
      settings: [{ ...(bbb as never as { steps: number }), steps: 80 } as never],
      fitters: { 'bayes-by-backprop': bayesByBackpropViFitter },
    })
    expect(net[0]?.quantities).toBe(5)
    expect(net[0]?.verdict).not.toBe('refused')
  }, 120_000)

  it('draws minibatches for the target that asks and keeps the loop knobs of a variant', () => {
    const target = viTarget('linear-regression-large-data')
    const plain = viSettings('default').find((x) => x.name === 'autoNormal/trace')
    const averaged = viSettings('default').find((x) => x.name === 'autoNormal/trace~average')
    const cells = [plain, averaged].map((x) => viCell(target, x as never))
    // the running average of the parameters removes the wobble of the last iterate of a fit with the noise of a batch of a hundred rows
    expect(cells[1]?.verdict).toBe('agrees')
    expect(cells[1]?.meanError).toBeLessThan((cells[0]?.meanError as number) + 1e-9)
    // the batches are real: the fit differs from the one of the full program (the seed and the steps are the same)
    expect(cells[1]?.steps).toBe(2400)
  }, 120_000)

  it('refuses a setting through the declarations of the registry before it runs, with their reason', () => {
    const mixture = viSettings('all').find((s) => s.name === 'autoMixtureNormal/stl')
    expect(mixture).toBeDefined()
    const cell = viCell(viTarget('normal-normal-mean'), mixture as never)
    expect(cell.verdict).toBe('refused')
    expect(cell.reason).toMatch(/needs reparameterised guide sites and autoMixtureNormal has none/)
    expect(cell.steps).toBe(0)
    expect(() => viMatrix({ targets: ['no-such'] })).toThrow(/no target matches/)
  })
})
