import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { encodeState, runAlgorithm } from '../trace/index.ts'
import {
  fairRepresentationAlgorithm,
  fairRepresentationMemberships,
  fairRepresentationProblem,
  learnFairRepresentation,
  massageLabels,
  optimisedLabelMapping,
  preferentialSample,
  repairFeatures,
  reweighingWeights,
} from './preprocessing.ts'

describe('preprocessing', () => {
  it('reweighing makes the weighted label rate equal across groups and keeps the total weight', () => {
    const labels = [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]
    const groups = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    const { weights, cells } = reweighingWeights(labels, groups)
    const rate = (g: number): number => {
      let num = 0
      let den = 0
      for (const [i, v] of groups.entries())
        if (v === g) {
          den += weights[i] ?? 0
          num += (weights[i] ?? 0) * (labels[i] ?? 0)
        }
      return num / den
    }
    expect(rate(0)).toBeCloseTo(rate(1), 12)
    expect(weights.reduce((a, b) => a + b, 0)).toBeCloseTo(10, 12)
    expect(cells).toHaveLength(4)
    expect(() => reweighingWeights([1], [0, 1])).toThrow(/one group/)
  })

  it('full repair gives the groups the same distribution; no repair changes nothing', () => {
    const x = [0, 5, 1, 5, 2, 5, 10, 5, 11, 5, 12, 5]
    const groups = [0, 0, 0, 1, 1, 1]
    const full = repairFeatures(x, 2, groups, { skip: [1] })
    expect(Array.from(full)).toEqual([5, 5, 6, 5, 7, 5, 5, 5, 6, 5, 7, 5])
    expect(Array.from(repairFeatures(x, 2, groups, { level: 0 }))).toEqual(x)
    const half = repairFeatures(x, 2, groups, { level: 0.5, skip: [1] })
    expect(half[0]).toBeCloseTo(2.5, 12)
    expect(() => repairFeatures(x, 2, groups, { level: 2 })).toThrow(/level/)
    expect(() => repairFeatures(x, 3, groups)).toThrow(/values/)
  })
})

describe('massaging, preferential sampling, label mapping and fair representations', () => {
  it('massaging equalises the label rates as nearly as whole swaps allow, swapping the least certain rows', () => {
    fc.assert(
      fc.property(
        fc.array(fc.tuple(fc.boolean(), fc.boolean(), fc.double({ min: 0, max: 1, noNaN: true })), {
          minLength: 4,
          maxLength: 60,
        }),
        (rows) => {
          const labels = rows.map(([y]) => (y ? 1 : 0))
          const groups = rows.map(([, g]) => (g ? 1 : 0))
          const scores = rows.map(([, , s]) => s)
          const m = massageLabels(labels, scores, groups)
          const rate = (ls: number[], g: number): number => {
            const idx = groups.flatMap((v, i) => (v === g ? [i] : []))
            return idx.length === 0 ? 0 : idx.reduce((s, i) => s + (ls[i] ?? 0), 0) / idx.length
          }
          const gap = (ls: number[]): number => rate(ls, 0) - rate(ls, 1)
          return m.promoted.length === m.demoted.length && Math.abs(gap(m.labels)) <= Math.abs(gap(labels)) + 1e-12
        },
      ),
      { numRuns: 100 },
    )
  })

  it('preferential sampling makes label and group independent in the sample', () => {
    const labels = [1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0]
    const groups = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    const scores = labels.map((y, i) => y * 0.5 + i * 0.01)
    const s = preferentialSample(labels, scores, groups)
    const rate = (g: number): number => {
      const rows = s.rows.filter((i) => groups[i] === g)
      return rows.filter((i) => labels[i] === 1).length / rows.length
    }
    expect(rate(0)).toBeCloseTo(rate(1), 12)
    expect(s.cells.map((c) => c.expected)).toEqual([4, 3, 4, 3])
  })

  it('the label mapping meets epsilon and costs nothing when the rates already agree', () => {
    const m = optimisedLabelMapping([1, 0, 1, 0], [0, 0, 1, 1], { epsilon: 0 })
    expect(m.distortion).toBeCloseTo(0, 9)
    const loose = optimisedLabelMapping([1, 1, 1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1], { epsilon: 0.1 })
    expect(Math.abs((loose.rates[0] ?? 0) - (loose.rates[1] ?? 0))).toBeLessThanOrEqual(0.2 + 1e-9)
    expect(loose.distortion).toBeCloseTo(0.15, 9)
    expect(() =>
      optimisedLabelMapping([1, 1, 1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1], { epsilon: 0, maxFlip: 0.1 }),
    ).toThrow(/constraints/)
  })

  it('fair representations trade parity of memberships for prediction as the parity weight grows', () => {
    const x = Array.from({ length: 40 }, (_, i) => [Math.sin(i), (i % 2) * 2 + Math.cos(i)])
    const labels = x.map((r) => ((r[1] ?? 0) > 1 ? 1 : 0))
    const groups = x.map((_, i) => i % 2)
    const free = learnFairRepresentation(x, labels, groups, { prototypes: 3, weights: { parity: 0 } })
    const fair = learnFairRepresentation(x, labels, groups, { prototypes: 3, weights: { parity: 100 } })
    expect(fair.losses.parity).toBeLessThan(free.losses.parity)
    const m = fairRepresentationMemberships(fair, x)
    expect(m.every((r) => Math.abs(r.reduce((a, b) => a + b, 0) - 1) < 1e-9)).toBe(true)
  })

  describe('the solver slot of fair representations', () => {
    const x = Array.from({ length: 40 }, (_, i) => [Math.sin(i), (i % 2) * 2 + Math.cos(i)])
    const labels = x.map((r) => ((r[1] ?? 0) > 1 ? 1 : 0))
    const groups = x.map((_, i) => i % 2)
    const options = { prototypes: 3, weights: { parity: 1 }, key: key(0) }

    it('reproduces the L-BFGS fit of the default solver', () => {
      const fit = learnFairRepresentation(x, labels, groups, options)
      // The L-BFGS fit of the default solver. The parity term is smoothed (sqrt(t^2 + 1e-12) for |t|) because it sits
      // at its kink at the optimum, where a plain abs stalled the line search after a few steps or after fifty,
      // depending on the last bit of the softmax. The fit now converges, and its objective (0.01 reconstruction +
      // prediction + parity) is 0.708001, below the 0.708101 of the stalled fit pinned before.
      // Retaken when softmax became one primitive (tensor review TB-21): its gradient y (g - sum(g y)) differs from the
      // composition's in the last bits, and the line search ends at another point of the same flat valley. The far
      // prototype moved from (3.548, 5.140) to (4.757, 6.175), the objective from 0.708001 to 0.707986 (lower), the
      // reconstruction from 1.48473 to 1.48359 and the prediction by 7e-7. The fit is that sensitive by itself: one unit in
      // the last place of one feature moves the fit of the composition between (3.50, 5.10) and (4.40, 5.89), with
      // objectives from 0.707986 to 0.708056.
      // Retaken again when the sums of the tensor library took numpy's pairwise order (TB-22), with the same result: the line
      // search ends at (3.645, 5.217), the objective at 0.707991, the reconstruction at 1.48395 and the prediction by 2e-7.
      // The prototypes and the losses are not checked to digits: the line search ends at a point of a flat valley that depends on
      // the last bits of the arithmetic (on x64 the far prototype ends near (9.9, ...) with the same objective). What is checked is
      // the objective, which every point of the valley shares.
      expect(0.01 * fit.losses.reconstruction + fit.losses.prediction + fit.losses.parity).toBeLessThan(0.7081005)
      expect(fit.losses.prediction).toBeCloseTo(Math.LN2, 2)
    })

    it('reaches a loss within 0.02 of the default (the objective is not convex) with BFGS and with Newton', () => {
      const problem = fairRepresentationProblem(x, labels, groups, options)
      const total = (fit: ReturnType<typeof learnFairRepresentation>): number =>
        0.01 * fit.losses.reconstruction + fit.losses.prediction + 1 * fit.losses.parity
      const start = problem.losses(Array.from(toFlat(problem.x0 as Tensor)))
      const reference = total(learnFairRepresentation(x, labels, groups, options))
      expect(reference).toBeLessThan(0.01 * start.reconstruction + start.prediction + start.parity)
      for (const solver of [
        { kind: 'bfgs', gradTol: 1e-7 },
        { kind: 'newton', gradTol: 1e-6 },
      ]) {
        const fit = learnFairRepresentation(x, labels, groups, { ...options, solver, maxIterations: 600 })
        expect(total(fit), solver.kind).toBeLessThan(reference + 0.02)
      }
    }, 60_000)

    it('is an algorithm whose state serialises and resumes', () => {
      const algorithm = fairRepresentationAlgorithm(x, labels, groups, options)
      const straight = runAlgorithm(algorithm, { maxSteps: 6 })
      const head = runAlgorithm(algorithm, { maxSteps: 3 })
      const json = encodeState(algorithm, head.state)
      const resumed = runAlgorithm(algorithm, {
        maxSteps: 6 - head.steps,
        start: { state: json, step: head.steps, serialised: true },
      })
      expect(resumed.state.x).toEqual(straight.state.x)
      expect(straight.state.objective).toBeLessThan(runAlgorithm(algorithm, { maxSteps: 0 }).state.objective)
    })
  })
})
