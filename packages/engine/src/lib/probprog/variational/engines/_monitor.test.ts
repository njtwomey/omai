// The convergence monitor of the SVI drivers, pinned. The expected numbers were taken from the earlier implementation
// (the window kept and read through tensor operations: `concat`, `sort`, `abs`, `sub`), so a change of the monitor's
// internals must keep every value, every flag and the state the run records bit for bit.
import { describe, expect, it } from 'vitest'
import { MODELS } from '../../../../testing/probprog.ts'
import { adam } from '../../../optim/index.ts'
import { abs, item, sort, sub, type Tensor, toFlat } from '../../../tensor/index.ts'
import { runAlgorithm } from '../../../trace/index.ts'
import type { Model } from '../../primitives.ts'
import { traceElbo } from '../estimators/elbo.ts'
import { toRecord } from '../params/guide-params.ts'
import {
  blowsUp,
  isSettled,
  look,
  type Monitor,
  recentCentre,
  recentMean,
  recentMedian,
  startMonitor,
} from './_monitor.ts'
import { sviAlgorithm } from './svi.ts'
import { gaussianNaturalGradientAlgorithm } from './svi-natural.ts'

const normalMean = MODELS['normalMean'] as Model
const decaying = (lr: number) => adam({ learningRate: (t: number) => lr / (1 + t / 100) })
const total = (values: readonly number[]): number => values.reduce((a, b) => a + b, 0)

/** A smooth rise to a plateau with two oscillations, the shape of an ELBO trace. */
const rising = (i: number): number =>
  -200 + 150 * (1 - Math.exp(-i / 80)) + 4 * Math.sin(i * 1.3) + 3 * Math.cos(i * 0.37 + 1)

/** The median of a vector by the tensor route of the earlier implementation. */
function tensorMedian(t: Tensor): number {
  const v = toFlat(sort(t) as Tensor)
  const n = v.length
  return n % 2 === 1 ? (v[(n - 1) / 2] ?? Number.NaN) : ((v[n / 2 - 1] ?? 0) + (v[n / 2] ?? 0)) / 2
}

/** The centre and spread of a window by the tensor route of the earlier implementation. */
function tensorCentre(recent: Tensor): { centre: number; spread: number } {
  const centre = tensorMedian(recent)
  return { centre, spread: 1.4826 * tensorMedian(abs(sub(recent, centre)) as Tensor) }
}

/** Rows: i, blowsUp at three (estimate, factor) pairs, stop, fast, checked, calm, count, blockSize, partialSum, partialCount, recent length and sum, blocks length and sum, centre, spread, settled, mean, median. */
type Row = readonly [
  number,
  readonly [boolean, boolean, boolean],
  boolean,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  boolean,
  number,
  number,
]

// biome-ignore format: pinned rows, one per line
const PLAIN: readonly Row[] = [
  [0, [false, false, false], false, -198.37909308239557, Number.NaN, 0, 1, 1, 0, 0, 1, -198.37909308239557, 1, -198.37909308239557, Number.NaN, Number.NaN, false, -198.37909308239557, -198.37909308239557],
  [8, [false, false, false], false, -195.1863173986394, Number.NaN, 0, 9, 1, 0, 0, 9, -1745.1886175086809, 9, -1745.1886175086809, Number.NaN, Number.NaN, false, -193.90984638985344, -193.68408816942073],
  [9, [false, false, false], false, -194.48838069010216, Number.NaN, 0, 10, 1, 0, 0, 10, -1933.3955678219477, 10, -1933.3955678219477, -193.30446467587507, 7.056612356815375, false, -193.33955678219476, -193.30446467587507],
  [10, [false, false, false], false, -193.1126459441691, Number.NaN, 0, 11, 1, 0, 0, 11, -2114.1266010527193, 11, -2114.1266010527193, -192.92484118232937, 6.994745002471979, false, -192.193327368429, -192.92484118232937],
  [11, [false, false, false], false, -191.37467659670153, Number.NaN, 0, 12, 1, 0, 0, 12, -2289.859553522213, 12, -2289.859553522213, -192.00595708740795, 5.668595922891339, false, -190.82162946018443, -192.00595708740795],
  [30, [false, false, false], false, -165.25260530233135, Number.NaN, 0, 31, 1, 0, 0, 31, -5433.465815942035, 31, -5433.465815942035, -173.14679293925607, 20.804176898970525, false, -175.27309083683983, -173.14679293925607],
  [31, [false, false, false], false, -163.40411525555723, Number.NaN, 0, 32, 1, 0, 0, 31, -5381.854427694229, 32, -5580.2335207766255, -170.49230988902687, 16.868640328700707, false, -173.6082073449752, -170.49230988902687],
  [32, [false, false, false], false, -162.10502972849775, Number.NaN, 0, 33, 1, 0, 0, 31, -5338.583599509772, 33, -5730.646780761588, -170.11492751533822, 16.30913322146992, false, -172.21237417773463, -170.11492751533822],
  [99, [false, true, false], false, -98.47299962578657, Number.NaN, 0, 100, 2, 0, 0, 31, -3189.724401568544, 50, -6807.5500252817255, -102.3757764434015, 7.859056141693595, false, -102.89433553446919, -102.3757764434015],
  [100, [true, true, false], false, -98.00879190297128, Number.NaN, 0, 101, 2, -93.83092239763369, 1, 31, -3174.70343250555, 50, -6807.5500252817255, -101.6781814692988, 6.824801833088934, false, -102.40978814534033, -101.6781814692988],
  [255, [true, true, false], false, -56.39965656073957, Number.NaN, 0, 256, 8, 0, 0, 31, -1786.0347318279566, 32, -3047.5724888463633, -57.707347308935724, 4.5765225246213905, false, -57.61402360735344, -57.707347308935724],
  [256, [true, true, false], false, -56.42452182738875, Number.NaN, 0, 257, 8, -56.64830922723134, 1, 31, -1779.8507124510775, 32, -3047.5724888463633, -57.68683982492816, 3.6175404115362344, false, -57.414539111325084, -57.68683982492816],
  [699, [true, true, false], false, -49.493589107344825, Number.NaN, 0, 700, 16, -586.7459158294274, 12, 31, -1543.8624686527476, 43, -2905.1727431023282, -49.20315584783114, 3.720973572169133, true, -49.80201511783056, -49.20315584783114],
]

// biome-ignore format: pinned rows, one per line
const STOPS: readonly Row[] = [
  [0, [false, false, false], false, -198.37909308239557, Number.NaN, 0, 1, 1, 0, 0, 1, -198.37909308239557, 1, -198.37909308239557, Number.NaN, Number.NaN, false, -198.37909308239557, -198.37909308239557],
  [8, [false, false, false], false, -195.1863173986394, Number.NaN, 0, 9, 1, 0, 0, 9, -1745.1886175086809, 9, -1745.1886175086809, Number.NaN, Number.NaN, false, -193.90984638985344, -193.68408816942073],
  [9, [false, false, false], false, -194.48838069010216, -194.48838069010216, 0, 10, 1, 0, 0, 10, -1933.3955678219477, 10, -1933.3955678219477, -193.30446467587507, 7.056612356815375, false, -193.33955678219476, -193.30446467587507],
  [10, [false, false, false], false, -193.1126459441691, -194.48838069010216, 0, 11, 1, 0, 0, 11, -2114.1266010527193, 11, -2114.1266010527193, -192.92484118232937, 6.994745002471979, false, -192.193327368429, -192.92484118232937],
  [11, [false, false, false], false, -191.37467659670153, -194.48838069010216, 0, 12, 1, 0, 0, 12, -2289.859553522213, 12, -2289.859553522213, -192.00595708740795, 5.668595922891339, false, -190.82162946018443, -192.00595708740795],
  [30, [false, false, false], false, -165.25260530233135, -167.3297178982591, 0, 31, 1, 0, 0, 31, -5433.465815942035, 31, -5433.465815942035, -173.14679293925607, 20.804176898970525, false, -175.27309083683983, -173.14679293925607],
  [31, [false, false, false], false, -163.40411525555723, -167.3297178982591, 0, 32, 1, 0, 0, 31, -5381.854427694229, 32, -5580.2335207766255, -170.49230988902687, 16.868640328700707, false, -173.6082073449752, -170.49230988902687],
  [32, [false, false, false], false, -162.10502972849775, -167.3297178982591, 0, 33, 1, 0, 0, 31, -5338.583599509772, 33, -5730.646780761588, -170.11492751533822, 16.30913322146992, false, -172.21237417773463, -170.11492751533822],
  [99, [false, true, false], false, -98.47299962578657, -98.47299962578657, 0, 100, 2, 0, 0, 31, -3189.724401568544, 50, -6807.5500252817255, -102.3757764434015, 7.859056141693595, false, -102.89433553446919, -102.3757764434015],
  [100, [true, true, false], false, -98.00879190297128, -98.47299962578657, 0, 101, 2, -93.83092239763369, 1, 31, -3174.70343250555, 50, -6807.5500252817255, -101.6781814692988, 6.824801833088934, false, -102.40978814534033, -101.6781814692988],
  [255, [true, true, false], false, -56.39965656073957, -57.798176245199, 1, 256, 8, 0, 0, 31, -1786.0347318279566, 32, -3047.5724888463633, -57.707347308935724, 4.5765225246213905, false, -57.61402360735344, -57.707347308935724],
  [256, [true, true, false], false, -56.42452182738875, -57.798176245199, 1, 257, 8, -56.64830922723134, 1, 31, -1779.8507124510775, 32, -3047.5724888463633, -57.68683982492816, 3.6175404115362344, false, -57.414539111325084, -57.68683982492816],
  [699, [true, true, false], false, -49.493589107344825, -49.493589107344825, 0, 700, 16, -586.7459158294274, 12, 31, -1543.8624686527476, 43, -2905.1727431023282, -49.20315584783114, 3.720973572169133, true, -49.80201511783056, -49.20315584783114],
]

describe('the SVI monitor', () => {
  const walk = (
    rules: { tol: number; patience: number; minSteps: number },
    expected: readonly Row[],
    stopAt: number,
  ): void => {
    const at = new Map(expected.map((r) => [r[0], r]))
    let m: Monitor = startMonitor(10)
    let first = -1
    for (let i = 0; i < 700; i++) {
      const e = rising(i)
      const blow = [blowsUp(m, e - 20, 0.1), blowsUp(m, e - 60, 0.3), blowsUp(m, e + 500, 0.1)]
      const l = look(m, e, rules)
      m = l.monitor
      if (l.stop && first < 0) first = i
      const row = at.get(i)
      if (row === undefined) continue
      const c = recentCentre(m)
      const recent = toFlat(m.recent)
      const blocks = toFlat(m.blocks)
      expect(
        [
          i,
          blow,
          l.stop,
          m.fast,
          m.checked,
          m.calm,
          m.count,
          m.blockSize,
          m.partialSum,
          m.partialCount,
          recent.length,
          total(recent),
          blocks.length,
          total(blocks),
          c?.centre ?? Number.NaN,
          c?.spread ?? Number.NaN,
          isSettled(m),
          recentMean(m),
          recentMedian(m),
        ],
        `step ${i}`,
      ).toEqual([...row])
    }
    expect(first).toBe(stopAt)
  }

  it('keeps every number it reports for a run without a stopping rule', () => {
    walk({ tol: 0, patience: 3, minSteps: 20 }, PLAIN, -1)
  })

  it('keeps every number it reports, and the step it stops at, with a stopping rule', () => {
    walk({ tol: 0.02, patience: 2, minSteps: 30 }, STOPS, 279)
  })

  it('holds the last 31 estimates, oldest first', () => {
    let m = startMonitor(10)
    const fed: number[] = []
    for (let i = 0; i < 80; i++) {
      fed.push(rising(i))
      m = look(m, rising(i), { tol: 0, patience: 1, minSteps: 0 }).monitor
      expect(toFlat(m.recent)).toEqual(fed.slice(-31))
    }
    expect(recentMedian(m)).toBe(tensorMedian(m.recent))
  })

  it('reads the centre and the spread as the tensor route does, on ties and on a wide range', () => {
    // Three streams: smooth, a few repeated values (every median is a tie), and a spread over many scales.
    let state = 12345
    const next = (): number => {
      state = (Math.imul(state, 1103515245) + 12345) >>> 0
      return state / 4294967296
    }
    const streams: ((i: number) => number)[] = [
      rising,
      () => [3, 1, 2, 2, 3, 1, 5][Math.floor(next() * 7)] ?? 0,
      (i) => (next() - 0.5) * 10 ** (i % 9) + 1e6 * Math.sin(i),
    ]
    for (const [which, stream] of streams.entries()) {
      let m = startMonitor(10)
      for (let i = 0; i < 120; i++) {
        const e = stream(i)
        const c = recentCentre(m)
        if (c === undefined) expect(m.recent.shape[0]).toBeLessThan(10)
        else {
          const reference = tensorCentre(m.recent)
          expect(c.centre, `stream ${which}, step ${i}`).toBe(reference.centre)
          expect(c.spread, `stream ${which}, step ${i}`).toBe(reference.spread)
          // The blow-up rule is the same comparison with the same numbers.
          for (const factor of [-1, 0, 0.5, 3]) {
            const expected = reference.centre - e > factor * Math.max(Math.abs(reference.centre), reference.spread, 1)
            expect(blowsUp(m, e, factor)).toBe(expected)
          }
        }
        m = look(m, e, { tol: 0, patience: 1, minSteps: 0 }).monitor
      }
    }
  })

  it('does not write into the monitor it was given', () => {
    const before = look(startMonitor(5), 1, { tol: 0, patience: 1, minSteps: 0 }).monitor
    const copy = toFlat(before.recent)
    look(before, 2, { tol: 0, patience: 1, minSteps: 0 })
    recentCentre(before)
    recentMedian(before)
    expect(toFlat(before.recent)).toEqual(copy)
  })
})

describe('the state an SVI run records', () => {
  const stateOf = (m: Monitor): { recent: number; recentSum: number; blocks: number; blocksSum: number } => ({
    recent: toFlat(m.recent).length,
    recentSum: total(toFlat(m.recent)),
    blocks: toFlat(m.blocks).length,
    blocksSum: total(toFlat(m.blocks)),
  })

  it('is unchanged for a plain run', () => {
    const r = runAlgorithm(sviAlgorithm(normalMean, undefined, { optimizer: decaying(0.02) }), {
      seed: 0,
      maxSteps: 300,
    })
    const p = toRecord(r.state.params)
    expect([
      r.steps,
      r.status,
      r.state.elbo,
      r.state.smoothed,
      item(p['mu_auto_loc'] as Tensor),
      item(p['mu_auto_scale'] as Tensor),
    ]).toEqual([300, 'completed', -7.664451148163371, -7.630835034741836, 0.4219446147555811, -0.40584520531124213])
    const m = r.state.monitor
    expect([m.count, m.fast, m.blockSize, m.checked, m.calm]).toEqual([300, -7.650133577765762, 8, NaN, 0])
    expect(stateOf(m)).toEqual({
      recent: 31,
      recentSum: -236.36995444767012,
      blocks: 37,
      blocksSum: -294.8192997350279,
    })
  })

  it('is unchanged for a run that the stopping rule ends', () => {
    const options = { optimizer: decaying(0.02), tol: 0.002, patience: 2, window: 20 }
    const r = runAlgorithm(sviAlgorithm(normalMean, undefined, options), { seed: 1, maxSteps: 600 })
    const p = toRecord(r.state.params)
    expect([
      r.steps,
      r.status,
      r.state.elbo,
      item(p['mu_auto_loc'] as Tensor),
      item(p['mu_auto_scale'] as Tensor),
    ]).toEqual([580, 'converged', -7.630985424822477, 0.41012446360127625, -0.36351297886723954])
    const m = r.state.monitor
    expect([m.count, m.fast, m.blockSize, m.checked, m.calm]).toEqual([
      580, -7.639461300726595, 16, -7.639461300726595, 2,
    ])
    expect(stateOf(m)).toEqual({
      recent: 31,
      recentSum: -236.96869009946786,
      blocks: 36,
      blocksSum: -296.9006830000891,
    })
  })

  it('is unchanged for the natural-gradient driver', () => {
    const algorithm = gaussianNaturalGradientAlgorithm(normalMean, undefined, {
      elbo: traceElbo({ numParticles: 8 }),
      forgetting: 0.6,
    })
    const r = runAlgorithm(algorithm, { seed: 3, maxSteps: 120 })
    const p = toRecord(r.state.params)
    expect([
      r.steps,
      r.status,
      r.state.elbo,
      item(p['mu_auto_loc'] as Tensor),
      item(p['mu_auto_scale'] as Tensor),
    ]).toEqual([120, 'completed', -7.696828484073476, 0.44396866744943336, 0.736847380756196])
    const m = r.state.monitor
    expect([m.count, m.fast, m.blockSize]).toEqual([120, -7.8157076425881185, 2])
    expect(stateOf(m)).toEqual({
      recent: 31,
      recentSum: -236.2431857121787,
      blocks: 60,
      blocksSum: -459.74386615016203,
    })
  })
})
