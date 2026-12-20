import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { friedman1 } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { ess, rhat } from '../sampling/index.ts'
import { slice, toArray, toFlat } from '../tensor/index.ts'
import { type RunEvent, runAlgorithm } from '../trace/index.ts'
import { type BartSplit, bart, bartAlgorithm } from './bart.ts'

// Two binary features, so every tree there can be is written down and weighed exactly.
const x = Array.from({ length: 24 }, (_, i) => [i % 2, Math.floor(i / 2) % 2])
const y = x.map(([a = 0, b = 0], i) => a + 0.8 * a * b + 0.5 * Math.sin(3 * i))
const sigma = 0.9
const [alpha, beta, k] = [0.95, 1, 2]

const low = Math.min(...y)
const high = Math.max(...y)
const scaled = y.map((v) => (v - (low + high) / 2) / (high - low))
const variance = (sigma / (high - low)) ** 2
const leaf = (0.5 / k) ** 2

/** Every tree over the rows of a node at a depth, with its log prior plus log marginal likelihood. */
function trees(rows: readonly number[], depth: number): { readonly shape: string; readonly weight: number }[] {
  const features = [0, 1].filter((f) => new Set(rows.map((i) => x[i]?.[f])).size > 1)
  const split = features.length > 0 ? alpha * (1 + depth) ** -beta : 0
  const total = rows.reduce((a, i) => a + (scaled[i] as number), 0)
  const spread = variance + rows.length * leaf
  const marginal = 0.5 * Math.log(variance / spread) + (leaf * total * total) / (2 * variance * spread)
  const out = [{ shape: '.', weight: Math.log(1 - split) + marginal }]
  for (const f of features) {
    const left = trees(
      rows.filter((i) => x[i]?.[f] === 0),
      depth + 1,
    )
    const right = trees(
      rows.filter((i) => x[i]?.[f] === 1),
      depth + 1,
    )
    for (const l of left)
      for (const r of right)
        out.push({
          shape: `(${f} ${l.shape} ${r.shape})`,
          weight: Math.log(split) - Math.log(features.length) + l.weight + r.weight,
        })
  }
  return out
}

const shapeOf = (splits: readonly BartSplit[], id = 1): string => {
  const s = splits.find((v) => v.id === id)
  return s === undefined ? '.' : `(${s.feature} ${shapeOf(splits, 2 * id)} ${shapeOf(splits, 2 * id + 1)})`
}

describe('the sampler of additive regression trees', () => {
  it('visits each tree as often as its posterior probability, with one tree and known noise', () => {
    const exact = trees(
      x.map((_, i) => i),
      0,
    )
    const norm = exact.reduce((a, t) => a + Math.exp(t.weight), 0)
    expect(exact).toHaveLength(9)
    const algorithm = bartAlgorithm({ x, y }, { trees: 1, sigma, alpha, beta, k, burn: 200, draws: 6000 })
    const { state } = runAlgorithm(algorithm, { seed: 1, maxSteps: 6200 })
    expect(state.draws).toHaveLength(6000)
    const seen = new Map<string, number>()
    for (const draw of state.draws) {
      const shape = shapeOf(draw.trees[0]?.splits ?? [])
      seen.set(shape, (seen.get(shape) ?? 0) + 1 / 6000)
    }
    const distance = exact.reduce((a, t) => a + Math.abs(Math.exp(t.weight) / norm - (seen.get(t.shape) ?? 0)) / 2, 0)
    expect(distance).toBeLessThan(0.05)
  }, 60_000)

  it('recovers a nonlinear function better than a line, and splits on the features that matter', () => {
    const { data } = generate(friedman1, { key: key(2), knobs: { n: 150, noise: 1, nFeatures: 8 } })
    const fitted = bart({ trees: 20, burn: 100, draws: 100 }).fit(data)
    expect(fitted.score(data)).toBeGreaterThan(0.9)
    const counts = toArray(fitted.variableCounts) as number[][]
    const share = Array.from({ length: 8 }, (_, j) => counts.reduce((a, row) => a + (row[j] ?? 0), 0))
    const useful = share.slice(0, 5).reduce((a, b) => a + b, 0) / 5
    const useless = share.slice(5).reduce((a, b) => a + b, 0) / 3
    expect(useful).toBeGreaterThan(1.3 * useless)
    const sigmas = toFlat(fitted.sigmaTrace)
    expect(sigmas.reduce((a, b) => a + b, 0) / sigmas.length).toBeLessThan(2)
  }, 60_000)
})

describe('several chains', () => {
  const { data } = generate(friedman1, { key: key(0), knobs: { n: 100, noise: 1 } })
  const fitted = bart({ trees: 10, burn: 30, draws: 20 })
    .withObservables({ fit: { 'bart/rhat': true, 'bart/ess': true } })
    .fit(data, { key: key(1) })

  it('are four by default, their draws pooled and the noise of each kept by chain', () => {
    expect(fitted.sigmaTrace.shape).toEqual([4, 20])
    expect(fitted.predictDraws(data.x).shape).toEqual([80, 100])
  })

  it('report R-hat and the effective sample size of the noise over them, as the library computes them', () => {
    const r = toFlat(fitted.observed['bart/rhat'].values)
    const e = toFlat(fitted.observed['bart/ess'].values)
    expect(r.at(-1)).toBeCloseTo(rhat(fitted.sigmaTrace), 12)
    expect(e.at(-1)).toBeCloseTo(ess(fitted.sigmaTrace), 12)
    // From the sweep at which each chain has four kept draws.
    expect(r).toHaveLength(17)
    // Short chains on Friedman's function have not mixed, and R-hat says so.
    expect(r.at(-1)).toBeGreaterThan(1.01)
  })

  it('begin with the run of a single chain', () => {
    const one = bart({ trees: 10, burn: 30, draws: 20, chains: 1 })
      .withObservables({ fit: { 'bart/rhat': true } })
      .fit(data, { key: key(1) })
    expect(one.sigmaTrace.shape).toEqual([1, 20])
    expect(toFlat(one.sigmaTrace)).toEqual(toFlat(slice(fitted.sigmaTrace, [0, 0], [1, 20])))
    // One chain has no R-hat.
    expect(toFlat(one.observed['bart/rhat'].values)).toEqual([])
  })
})

describe('the channels of the sampler (P3-17)', () => {
  it('keeps the model under bart/ and the sampler under solver/', () => {
    const { data } = generate(friedman1, { key: key(3), knobs: { n: 40, noise: 1, nFeatures: 5 } })
    const observed = bart({ trees: 5, burn: 3, draws: 4 }).withObservables({ fit: 'all' }).fit(data).observed
    // One value a sweep, and one at the start.
    expect(toFlat(observed['bart/sigma'].values).length).toBe(8)
    expect(observed['bart/fitted'].values.at(-1)?.shape).toEqual([40])
    expect(observed['bart/splitShare'].values.at(-1)?.shape).toEqual([5])
    expect(toFlat(observed['solver/rmse'].values).length).toBe(8)
    expect(Object.keys(observed).some((path) => path === 'solver/sigma')).toBe(false)
  })

  it('declares in its run event the channels it writes, with the roles it writes them', () => {
    const { data } = generate(friedman1, { key: key(3), knobs: { n: 40, noise: 1, nFeatures: 5 } })
    const run = bart({ trees: 5, burn: 3, draws: 4 }).withObservables({ fit: 'all' }).fit(data).run
    const header = run.events.find((e) => e.type === 'run') as RunEvent
    const declared = header.channels as {
      readonly metrics: Readonly<Record<string, object>>
      readonly tensors: Readonly<Record<string, { readonly role: string }>>
    }
    const written = new Map<string, string>()
    for (const e of run.events) {
      if (e.type === 'metric') written.set(e.name, 'metric')
      if (e.type === 'tensor') written.set(e.name, e.role)
    }
    for (const path of ['bart/sigma', 'bart/leaves', 'solver/rmse', 'solver/acceptance'])
      expect([path, written.get(path), path in declared.metrics]).toEqual([path, 'metric', true])
    for (const path of ['bart/fitted', 'bart/splitShare'])
      expect([path, written.get(path), declared.tensors[path]?.role]).toEqual([path, 'state', 'state'])
    // The model's quantities are not declared a second time under the sampler's prefix.
    for (const path of ['solver/sigma', 'solver/leaves', 'solver/fitted', 'solver/splitShare']) {
      expect(path in declared.metrics || path in declared.tensors, path).toBe(false)
      expect(written.has(path), path).toBe(false)
    }
  })
})
