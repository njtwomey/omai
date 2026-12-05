import { describe, expect, it } from 'vitest'
import { jacfwd } from '../../autodiff/index.ts'
import { key as seedKey } from '../../random/index.ts'
import { dict } from '../../space/index.ts'
import { mul, reshape, tensor, toFlat, type Value } from '../../tensor/index.ts'
import {
  type Algorithm,
  defineMethod,
  runAlgorithm,
  type StepContext,
  session,
  stateFromJson,
  stateToJson,
} from '../../trace/index.ts'
import { fieldDivergence } from '../fields.ts'
import { cliffordMap, deJongMap, henonMap, ikedaMap, lyapunovExponents } from '../maps.ts'
import { rosslerField, thomasField } from '../named-systems.ts'
import { numbersOf } from '../ode/_vec.ts'
import * as f from './index.ts'

describe('planar maps for attractors', () => {
  it('give the hand-worked images of the origin and of a second point', () => {
    expect(toFlat(deJongMap()(tensor([0, 0])))).toEqual([-1, -1])
    expect(toFlat(cliffordMap()(tensor([0, 0])))).toEqual([1, 0.7])
    expect(toFlat(ikedaMap()(tensor([0, 0])))).toEqual([1, 0])
    const [x, y] = toFlat(deJongMap(1, 2, 3, 4)(tensor([0.5, 0.25]))) as [number, number]
    expect(x).toBeCloseTo(Math.sin(0.25) - Math.cos(1), 14)
    expect(y).toBeCloseTo(Math.sin(1.5) - Math.cos(1), 14)
  })
  it('the Ikeda map contracts area by exactly u^2 everywhere', () => {
    for (const u of [0.6, 0.9]) {
      const J = toFlat(jacfwd((s) => reshape(ikedaMap(u)(s), [2]))(tensor([0.7, -0.4])))
      expect((J[0] ?? 0) * (J[3] ?? 0) - (J[1] ?? 0) * (J[2] ?? 0)).toBeCloseTo(u * u, 12)
    }
  })
  it('the Henon cloud has a positive Lyapunov exponent: it is chaotic, and stays bounded', () => {
    const s = runAlgorithm(f.mapCloud(henonMap(), { batch: 200 }), { seed: 0, maxSteps: 10 }).state
    expect(s.cloud.length).toBe(4000)
    for (let i = 0; i < s.cloud.length; i += 2) {
      expect(Math.abs(s.cloud[i] ?? 9)).toBeLessThan(1.5)
      expect(Math.abs(s.cloud[i + 1] ?? 9)).toBeLessThan(0.5)
    }
    expect(lyapunovExponents(henonMap(), [0.1, 0.1], { n: 3000, count: 1 })[0]).toBeGreaterThan(0.3)
  })
  it('the Henon attractor has a box-counting dimension near the known 1.26', () => {
    const s = runAlgorithm(f.mapCloud(henonMap(), { batch: 2000 }), { seed: 0, maxSteps: 10 }).state
    const d = f.boxCountingDimension(s.cloud, { minLevel: 3, maxLevel: 7 }).dimension
    expect(d).toBeGreaterThan(1.1)
    expect(d).toBeLessThan(1.45)
  })
  it('the cloud algorithm stops, as diverged, when the orbit escapes', () => {
    const run = runAlgorithm(
      f.mapCloud((x) => mul(x, 10), { start: [1], batch: 400 }),
      { seed: 0, maxSteps: 5 },
    )
    expect(run.status).toBe('diverged')
    expect(run.state.diverged).toBe(true)
  })
  it('counts the switches between the lobes of a series', () => {
    expect(f.lobeSwitches([1, 2, -1, -3, 4, 5, -2])).toBe(3)
    expect(f.lobeSwitches([1, 1, 1])).toBe(0)
  })
})

describe('flows for attractors', () => {
  it("Rossler's divergence is a + x - c and Thomas' is the constant -3b", () => {
    expect(fieldDivergence(rosslerField(), [2, 0.5, 1])).toBeCloseTo(0.2 + 2 - 5.7, 9)
    expect(fieldDivergence(thomasField({ b: 0.3 }), [1, -2, 0.5])).toBeCloseTo(-0.9, 9)
  })
  it('Thomas has the origin as an equilibrium', () => {
    expect(toFlat(thomasField()(0, tensor([0, 0, 0])))).toEqual([0, 0, 0])
  })
})

// The cloud of a map before it was kept in a shared buffer (every step copied the whole cloud), as the reference.
function referenceMapCloud(
  map: (x: Value) => Value,
  options: f.MapCloudOptions = {},
): Pick<Algorithm<f.MapCloudState>, 'init' | 'step'> {
  const start = options.start ?? [0.1, 0.1]
  const batch = options.batch ?? 100
  const transient = options.transient ?? 100
  const keep = options.keep ?? 200_000
  const d = start.length
  const next = (x: Float64Array): Float64Array => Float64Array.from(numbersOf(map(tensor(Array.from(x)) as Value)))
  return {
    init: () => {
      let x: Float64Array = Float64Array.from(start)
      for (let i = 0; i < transient; i++) x = next(x)
      return { point: x, cloud: new Float64Array(0), generated: 0, diverged: !x.every(Number.isFinite) }
    },
    step: (s) => {
      const room = Math.max(0, Math.min(batch, keep - s.cloud.length / d))
      const cloud = new Float64Array(s.cloud.length + d * room)
      cloud.set(s.cloud)
      let x: Float64Array = s.point
      let diverged = s.diverged
      for (let i = 0; i < batch && !diverged; i++) {
        x = next(x)
        diverged = !x.every(Number.isFinite)
        if (!diverged && i < room) cloud.set(x, s.cloud.length + d * i)
      }
      return { point: x, cloud, generated: s.generated + batch, diverged }
    },
  }
}

const stepAt = (t: number): StepContext => ({ t }) as unknown as StepContext

const plainCloud = (
  s: f.MapCloudState,
): { point: number[]; cloud: number[]; generated: number; diverged: boolean } => ({
  point: Array.from(s.point),
  cloud: Array.from(s.cloud),
  generated: s.generated,
  diverged: s.diverged,
})

describe('the map cloud against the version that copied the cloud at every step', () => {
  const configs: { name: string; map: (x: Value) => Value; options: f.MapCloudOptions }[] = [
    { name: 'Henon', map: henonMap(), options: { batch: 100, keep: 100_000 } },
    { name: 'Henon, small cap', map: henonMap(), options: { batch: 7, keep: 50 } },
    { name: 'de Jong', map: deJongMap(), options: { batch: 100, keep: 250, start: [0.3, -0.2] } },
    { name: 'Clifford, one point a step', map: cliffordMap(), options: { batch: 1, keep: 3 } },
    { name: 'Ikeda, batch equal to the cap', map: ikedaMap(), options: { batch: 40, keep: 40, transient: 10 } },
    { name: 'Henon, a cap of one', map: henonMap(), options: { batch: 64, keep: 1 } },
    {
      name: 'a doubling map in one dimension',
      map: (x) => mul(x, 1.0001),
      options: { start: [1], batch: 9, keep: 30 },
    },
    // The orbit leaves the finite numbers in the middle of a step with room: the points after it stay zero.
    { name: 'an escaping map', map: (x) => mul(x, 10), options: { start: [1], batch: 400, keep: 1000, transient: 2 } },
    {
      name: 'an escaping map, cap reached first',
      map: (x) => mul(x, 10),
      options: { start: [1], batch: 50, keep: 20 },
    },
  ]

  it('gives the same clouds, points and counts at every step, through the cap and past a divergence', () => {
    for (const { name, map, options } of configs) {
      const now = f.mapCloud(map, options)
      const before = referenceMapCloud(map, options)
      let s = now.init(seedKey(5))
      let r = before.init(seedKey(5))
      const states: f.MapCloudState[] = []
      const seen: ReturnType<typeof plainCloud>[] = []
      for (let t = 0; t < 12; t++) {
        s = now.step(s, stepAt(t))
        r = before.step(r, stepAt(t))
        expect(plainCloud(s), `${name} step ${t}`).toEqual(plainCloud(r))
        states.push(s)
        seen.push(plainCloud(s))
      }
      // No later step changed what an earlier state shows.
      for (const [t, state] of states.entries())
        expect(plainCloud(state), `${name} state ${t} afterwards`).toEqual(seen[t])
    }
  })

  it('shares the full cloud between states instead of copying it, and keeps every state valid when a state is stepped twice', () => {
    const options = { batch: 10, keep: 40 }
    const alg = f.mapCloud(henonMap(), options)
    const states = [alg.init(seedKey(6))]
    for (let t = 0; t < 8; t++) states.push(alg.step(states[t] as f.MapCloudState, stepAt(t)))
    // 40 points are kept after four steps; from then on the cloud is the very same array.
    expect((states[4] as f.MapCloudState).cloud.length).toBe(80)
    expect((states[8] as f.MapCloudState).cloud).toBe((states[4] as f.MapCloudState).cloud)
    const before = referenceMapCloud(henonMap(), options)
    let r = before.init(seedKey(6))
    const wanted = [plainCloud(r)]
    for (let t = 0; t < 8; t++) {
      r = before.step(r, stepAt(t))
      wanted.push(plainCloud(r))
    }
    // Step the same earlier states again, in another order: each result is that of the reference from the same state,
    // and no state of the first pass changes.
    const snapshots = states.map(plainCloud)
    for (const t of [2, 1, 3, 0, 5, 2]) {
      const again = alg.step(states[t] as f.MapCloudState, stepAt(t))
      expect(plainCloud(again), `step ${t} again`).toEqual(wanted[t + 1])
      expect(plainCloud(states[t] as f.MapCloudState), `state ${t} after stepping it again`).toEqual(snapshots[t])
      expect(plainCloud(states[t + 1] as f.MapCloudState), `state ${t + 1} after stepping state ${t} again`).toEqual(
        snapshots[t + 1],
      )
    }
    for (const [t, state] of states.entries()) expect(plainCloud(state)).toEqual(wanted[t])
  })

  it('resumes from a state read back from its serialised form', () => {
    const options = { batch: 20, keep: 130 }
    const alg = f.mapCloud(henonMap(), options)
    const before = referenceMapCloud(henonMap(), options)
    let s = alg.init(seedKey(8))
    let r = before.init(seedKey(8))
    for (let t = 0; t < 3; t++) {
      s = alg.step(s, stepAt(t))
      r = before.step(r, stepAt(t))
    }
    let back = stateFromJson(stateToJson(s)) as f.MapCloudState
    for (let t = 3; t < 9; t++) {
      s = alg.step(s, stepAt(t))
      back = alg.step(back, stepAt(t))
      r = before.step(r, stepAt(t))
      expect(plainCloud(s)).toEqual(plainCloud(r))
      expect(plainCloud(back)).toEqual(plainCloud(r))
    }
  })

  it('records the same tape through runAlgorithm and a session stepped, sought back, forked and resumed', () => {
    const options = { batch: 15, keep: 100 }
    const method = (reference: boolean) =>
      defineMethod<f.MapCloudState, Record<string, never>, f.MapCloudPath>({
        name: 'cloud',
        config: dict({}),
        make: () => ({
          ...f.mapCloud(henonMap(), options),
          ...(reference ? referenceMapCloud(henonMap(), options) : {}),
        }),
        contract: f.mapCloudContract,
      })
    const ran = runAlgorithm(f.mapCloud(henonMap(), options), { seed: 3, maxSteps: 9 })
    // 100 points are kept (the cap), 135 generated.
    expect(ran.state.cloud.length).toBe(200)
    expect(ran.state.generated).toBe(135)
    const walk = (reference: boolean) => {
      const s = session(method(reference), { mode: 'live', steps: 30, logs: 'all', checkpointEvery: 4 })
      s.advance({ steps: 11 })
      const at = [plainCloud(s.stateAt(3)), plainCloud(s.stateAt(10)), plainCloud(s.state)]
      const branch = s.fork(6)
      branch.advance({ steps: 8 })
      at.push(plainCloud(branch.state))
      s.advance()
      at.push(plainCloud(s.stateAt(5)), plainCloud(s.stateAt(10)), plainCloud(s.state))
      return { at, run: s.run(), branch: branch.run() }
    }
    const now = walk(false)
    const before = walk(true)
    expect(now.at).toEqual(before.at)
    expect(now.run).toEqual(before.run)
    expect(now.branch).toEqual(before.branch)
  })
})
