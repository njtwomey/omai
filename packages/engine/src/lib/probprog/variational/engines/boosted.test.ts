// Boosted variational inference. On an even mixture of two Gaussians the first component takes one mode and the second finds the
// other: the ELBO of the mixture rises with every component (never falls beyond the noise of its estimate), two components recover
// both modes and their weights (the weights of the modes come from a grid), and the ELBO is below the exact log evidence. On a
// Gaussian posterior, where one component is exact, the next ones add nothing. The weight schedules do what they say.
import { describe, expect, it } from 'vitest'
import { compose, normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { cast, exp, greater, item, linspace, mul, sum, toFlat } from '../../../tensor/index.ts'
import { runAlgorithm } from '../../../trace/index.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { type BoostedState, boostedAlgorithm, boostedParams } from './boosted.ts'

/** The log density of the target is normalised, so the log evidence is 0 and the ELBO is minus a KL divergence. */
const mixtureOf = (weight: number): Model => {
  const target = compose.mixtureSameFamily({ probs: [weight, 1 - weight] }, normal([-3, 3], 0.5))
  return () => {
    sample('z', target)
  }
}

/** The mass of the target above zero, found on a grid: the weight of the right-hand mode. */
function massAboveZero(weight: number): number {
  const grid = linspace(-9, 9, 4001)
  const density = exp(compose.mixtureSameFamily({ probs: [weight, 1 - weight] }, normal([-3, 3], 0.5)).logProb(grid))
  return item(sum(mul(density, cast(greater(grid, 0), 'float64')))) / item(sum(density))
}

/** The weight of the component added last. */
const newestWeight = (state: BoostedState): number =>
  toFlat(exp(boostedParams(state).auto_logits)).slice(-1)[0] ?? Number.NaN

const run = (program: Model, options: Parameters<typeof boostedAlgorithm>[1], seed = 1): BoostedState =>
  runAlgorithm(boostedAlgorithm(program, options), { seed, maxSteps: options?.components ?? 3 }).state

const sortedBy = (state: BoostedState): { readonly loc: number; readonly weight: number }[] => {
  const locs = toFlat(boostedParams(state).auto_locs)
  const weights = toFlat(exp(boostedParams(state).auto_logits))
  return locs.map((loc, i) => ({ loc, weight: weights[i] ?? 0 })).sort((a, b) => a.loc - b.loc)
}

describe('boosted variational inference on an even mixture of two Gaussians', () => {
  const program = mixtureOf(0.5)
  const state = run(program, { components: 3, inner: 400, elboDraws: 2000 })

  it('has an ELBO that rises with every component that has something to add, and never falls beyond its noise', () => {
    const elbos = toFlat(state.elbos as never)
    // One component takes one mode: the ELBO is minus log 2 (0.693) below the evidence. The second finds the other mode.
    expect(elbos[0] ?? 0).toBeLessThan(-0.6)
    expect(elbos[1] ?? 0).toBeGreaterThan((elbos[0] ?? 0) + 0.5)
    // The third has nothing left to find: it does not lower the ELBO beyond the noise of 2,000 draws (about 0.02).
    for (let i = 1; i < elbos.length; i++) expect(elbos[i] ?? 0).toBeGreaterThan((elbos[i - 1] ?? 0) - 0.03)
  })

  it('has two components at the two modes with the weights of the grid, and an ELBO below the log evidence', () => {
    const two = run(program, { components: 2, inner: 400, elboDraws: 2000 })
    const [left, right] = sortedBy(two)
    expect(Math.abs((left?.loc ?? 0) + 3)).toBeLessThan(0.15)
    expect(Math.abs((right?.loc ?? 0) - 3)).toBeLessThan(0.15)
    expect(Math.abs((right?.weight ?? 0) - massAboveZero(0.5))).toBeLessThan(0.06)
    // The target is normalised, so its log evidence is 0 and a bound is at most that.
    const elbos = toFlat(two.elbos as never)
    expect(elbos[1] ?? 0).toBeLessThan(0.03)
    expect(elbos[1] ?? 0).toBeGreaterThan(-0.1)
  })

  it('finds the weights of an uneven mixture, 0.3 and 0.7, with the learned weight', () => {
    const uneven = mixtureOf(0.3)
    const grid = massAboveZero(0.3)
    expect(grid).toBeCloseTo(0.7, 6)
    for (const seed of [1, 2]) {
      const [, right] = sortedBy(run(uneven, { components: 2, inner: 400, elboDraws: 1000 }, seed))
      expect(Math.abs((right?.weight ?? 0) - grid)).toBeLessThan(0.08)
    }
  })

  it('weights the new component by the Frank-Wolfe step 2 / (t + 2), or a constant, when it is not learned', () => {
    // A fixed weight is exact whatever the fit, and the learned one beats it by twice the margin asked from 150 steps on.
    const size = { components: 2, inner: 150, elboDraws: 1000 }
    const fw = run(program, { ...size, stepSchedule: 'frankWolfe' })
    expect(newestWeight(fw)).toBeCloseTo(2 / 3, 8)
    const constant = run(program, { ...size, stepSchedule: 'constant', weight: 0.4 })
    expect(newestWeight(constant)).toBeCloseTo(0.4, 8)
    // The learned weight is no worse than the fixed one: the exact weights of the modes are 0.5 and 0.5.
    const learned = run(program, size)
    expect(toFlat(learned.elbos as never)[1] ?? 0).toBeGreaterThan((toFlat(fw.elbos as never)[1] ?? 0) + 0.02)
  })
})

describe('boosted variational inference on a Gaussian posterior', () => {
  // z ~ N(0, 2^2), y | z ~ N(z, 1), y = 1.5: the posterior is N(1.2, 0.8) and the evidence is closed form.
  const Y = 1.5
  const normalModel: Model = () => {
    const z = sample('z', normal(0, 2))
    observe('y', normal(z, 1), Y)
  }
  const logEvidence = Math.log(1 / Math.sqrt(2 * Math.PI * 5)) - (0.5 * Y * Y) / 5

  it('is exact with one component, and further components neither help nor go above the evidence', () => {
    // The steps are what this needs: at 500 per component 2 seeds of 16 are outside the bounds, at 400 6 are. 1,000 draws of
    // the ELBO do as well as 4,000.
    const state = run(normalModel, { components: 3, inner: 500, elboDraws: 1000 })
    const elbos = toFlat(state.elbos as never)
    expect(Math.abs((elbos[0] ?? 0) - logEvidence)).toBeLessThan(0.03)
    for (const e of elbos) expect(e).toBeLessThan(logEvidence + 0.03)
    expect(Math.abs((elbos[2] ?? 0) - (elbos[0] ?? 0))).toBeLessThan(0.03)
    const [first] = sortedBy(state).sort((a, b) => b.weight - a.weight)
    expect(Math.abs((first?.loc ?? 0) - 1.2)).toBeLessThan(0.15)
  })
})

describe('boostedAlgorithm', () => {
  it('refuses what it cannot do', () => {
    const program = mixtureOf(0.5)
    expect(() => boostedAlgorithm(program, { components: 0 })).toThrow(/components must be a positive integer/)
    expect(() => boostedAlgorithm(program, { stepSchedule: 'nope' as never })).toThrow(
      /not learned, frankWolfe or constant/,
    )
    expect(() => boostedAlgorithm(program, { weight: 1 })).toThrow(/between 0 and 1/)
    expect(() => boostedParams(boostedAlgorithm(program).init(key(0)))).toThrow(/no component yet/)
  })
})
