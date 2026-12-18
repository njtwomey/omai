import { describe, expect, it } from 'vitest'
import { square, sum, toFlat, type Value } from '../tensor/index.ts'
import { type ChannelTable, observedRun, type RealSteps, runAlgorithm, stepChannels } from '../trace/index.ts'
import { problemOf, type SlotState, slotAlgorithm, slotChannels, slotted } from './slot.ts'

interface BowlState extends SlotState {
  readonly distance: number
}
interface BowlChannels {
  readonly distance: RealSteps
}
const table: ChannelTable<BowlChannels> = { distance: stepChannels.real('distance from the minimum') }
const distanceOf = (x: ArrayLike<number>): number => Math.hypot(x[0] ?? 0, x[1] ?? 0)

const spec = () => ({
  name: 'bowl',
  config: {},
  channels: table,
  problem: { objective: (x: Value) => sum(square(x)), x0: [3, 4] },
  tol: 1e-6,
  view: (r: { readonly x: ArrayLike<number> }) => ({ distance: distanceOf(r.x) }),
  observe: (s: BowlState) => ({ metrics: { distance: s.distance } }),
})

describe('a slotted model with a table', () => {
  it('declares its channels and the solver’s, and reads them typed', () => {
    const algorithm = slotAlgorithm<BowlState, ReturnType<typeof spec>['problem'], BowlChannels>({
      ...spec(),
      solver: { kind: 'lbfgs' },
    })
    expect(Object.keys(algorithm.schema?.metrics ?? {})).toEqual(['distance', 'gradNorm', 'step'])
    const run = observedRun(algorithm, slotChannels(table), 'all', { maxSteps: 3 })
    expect(toFlat(run.observed.distance.values).length).toBe(toFlat(run.observed.gradNorm.values).length)
    expect(toFlat(run.observed.lr.values).length).toBe(0)
  })

  it('declares the learning rate of the gradient solver', () => {
    const algorithm = slotAlgorithm<BowlState, ReturnType<typeof spec>['problem'], BowlChannels>({
      ...spec(),
      solver: { kind: 'gradient' },
    })
    const run = observedRun(algorithm, slotChannels(table), { lr: true }, { maxSteps: 3 })
    expect(toFlat(run.observed.lr.values).length).toBeGreaterThan(0)
  })

  it('does the same through slotted, in closed form too', () => {
    const smooth = {
      value: (x: ArrayLike<number>) => (x[0] ?? 0) ** 2 + (x[1] ?? 0) ** 2,
      gradient: (x: ArrayLike<number>) => [2 * (x[0] ?? 0), 2 * (x[1] ?? 0)],
    }
    const { observe, view, ...rest } = spec()
    const algorithm = slotted<BowlState, BowlChannels>({
      ...rest,
      view,
      observe,
      problem: problemOf(smooth, [3, 4]),
      smooth,
      solver: 'closed-form',
      direct: () => [0, 0],
    })
    const run = observedRun(algorithm, slotChannels(table), 'all', { maxSteps: 3 })
    expect(run.status).toBe('converged')
    expect(toFlat(run.observed.distance.values).at(-1)).toBe(0)
    expect(runAlgorithm(algorithm, { maxSteps: 3 }).state.distance).toBe(0)
  })

  it('takes schema or channels, one of them', () => {
    const { channels: _, ...bare } = spec()
    expect(() => slotAlgorithm<BowlState>({ ...bare, solver: { kind: 'lbfgs' } })).toThrow('one of them')
    expect(() =>
      slotAlgorithm<BowlState>({ ...bare, schema: { metrics: {}, tensors: {} }, solver: { kind: 'lbfgs' } }),
    ).not.toThrow()
  })
})
