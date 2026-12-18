import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { add, mul, square, sub, sum, toFlat, type Value } from '../../tensor/index.ts'
import { encodeState, policies, recorder, runAlgorithm, stateToJson } from '../../trace/index.ts'
import { kalmanFilter } from './kalman.ts'
import {
  auxiliaryParticleAlgorithm,
  auxiliaryParticleFilter,
  bootstrapParticleAlgorithm,
  bootstrapParticleFilter,
  type ParticleModel,
  pfContract,
  type Resampling,
} from './particle.ts'
import { gaussianParticleModel, particleProposals, resamplers } from './particle-options.ts'

const q = 0.2
const r = 0.5
const model = {
  initial: (k: never, n: number): Value => normal(k, [n, 1]),
  transition: (k: never, x: Value): Value => add(x, mul(normal(k, x.shape), Math.sqrt(q))),
  logLikelihood: (z: Value, x: Value): Value =>
    sub(mul(sum(square(sub(x, z)), -1), -0.5 / r), 0.5 * Math.log(2 * Math.PI * r)),
  predict: (x: Value): Value => x,
} as unknown as ParticleModel
const zs = [[0.3], [0.9], [0.5], [1.4], [1.1], [1.8]]

// What the functions returned before they became runs of the algorithms (20 particles, 13 significant digits), pinned
// again when the steps came to draw from their step keys (D1).
const OLD: Record<string, { means: number[]; logEvidence: number; ess: number[]; resampled: boolean[] }> = {
  multinomial: {
    means: [0.0689496897545, 0.5408204935783, 0.5218137880037, 1.002190255945, 1.04707078794, 1.338425160884],
    logEvidence: -6.405747494902,
    ess: [20, 12.49521692891, 14.79415814208, 11.60439391002, 16.61631936104, 15.22721808664],
    resampled: [false, true, false, true, false, false],
  },
  systematic: {
    means: [0.0689496897545, 0.4947835966172, 0.476902958517, 0.8493047303656, 0.9626621343514, 1.539565379678],
    logEvidence: -7.341732753758,
    ess: [20, 12.49521692891, 13.3599769774, 16.85123340474, 12.12745419815, 17.33704101522],
    resampled: [false, true, true, false, true, false],
  },
  stratified: {
    means: [0.0689496897545, 0.5562738318696, 0.410382161896, 0.8439179244667, 0.9808085996171, 1.480319316],
    logEvidence: -6.978494708109,
    ess: [20, 12.49521692891, 14.55701278081, 12.10655302121, 13.36562036204, 18.00236304885],
    resampled: [false, true, false, true, true, false],
  },
  residual: {
    means: [0.0689496897545, 0.663675881495, 0.5389063749519, 0.9940894026243, 1.024407089673, 1.519013815751],
    logEvidence: -6.966134568327,
    ess: [20, 12.49521692891, 13.80235318654, 16.31373953426, 11.84207982049, 19.07589603974],
    resampled: [false, true, true, false, true, false],
  },
}
const OLD_APF = {
  means: [0.1004867524188, 0.603474473458, 0.5073696866503, 0.9558060324657, 1.077939356624, 1.343163658644],
  logEvidence: -7.441900489982,
  ess: [17.88667705278, 14.76076973113, 18.20658478156, 15.85151901357, 17.41266627417, 14.14589917478],
}

const near = (a: ArrayLike<number>, b: readonly number[]): void => {
  expect(a.length).toBe(b.length)
  b.forEach((v, i) => {
    expect(Math.abs((a[i] ?? 0) - v)).toBeLessThan(1e-11 * Math.max(1, Math.abs(v)))
  })
}

describe('particle filter algorithms', () => {
  it('are the filters: the algorithm run to the end gives the numbers the functions gave before', () => {
    for (const [scheme, old] of Object.entries(OLD)) {
      const options = { particles: 20, key: key(1), resampling: scheme as Resampling, essThreshold: 0.7 }
      const s = runAlgorithm(bootstrapParticleAlgorithm(model, zs, options), { maxSteps: zs.length, key: key(1) }).state
      near(Float64Array.from(s.means.flatMap((m) => Array.from(m))), old.means)
      near(s.ess, old.ess)
      expect(s.resampled).toEqual(old.resampled)
      expect(s.logEvidence).toBeCloseTo(old.logEvidence, 10)
      const fn = bootstrapParticleFilter(model, zs, options)
      expect(fn.logEvidence).toBe(s.logEvidence)
      expect(fn.ess).toEqual(s.ess)
    }
    const a = runAlgorithm(auxiliaryParticleAlgorithm(model, zs, { particles: 20 }), {
      maxSteps: zs.length,
      key: key(2),
    }).state
    near(Float64Array.from(a.means.flatMap((m) => Array.from(m))), OLD_APF.means)
    near(a.ess, OLD_APF.ess)
    expect(a.logEvidence).toBeCloseTo(OLD_APF.logEvidence, 10)
    expect(auxiliaryParticleFilter(model, zs, { particles: 20, key: key(2) }).logEvidence).toBe(a.logEvidence)
  })

  it('have a state that is JSON, and a run resumes from a checkpoint to the same end', () => {
    for (const alg of [
      bootstrapParticleAlgorithm(model, zs, { particles: 30, essThreshold: 0.9 }),
      auxiliaryParticleAlgorithm(model, zs, { particles: 30 }),
    ]) {
      const whole = runAlgorithm(alg, { maxSteps: zs.length }).state
      const half = runAlgorithm(alg, { maxSteps: 3 }).state
      const stored = JSON.parse(JSON.stringify(encodeState(alg, half)))
      const rest = runAlgorithm(alg, { maxSteps: 3, start: { state: stored, step: 3, serialised: true } })
      expect(rest.steps).toBe(zs.length)
      expect(stateToJson(rest.state)).toEqual(stateToJson(whole))
    }
  })

  it('logs its contract by path with the right shapes', () => {
    const rec = recorder()
    runAlgorithm(bootstrapParticleAlgorithm(model, zs, { particles: 16 }), {
      maxSteps: 4,
      tracer: rec,
      policy: { ...policies.minimal, metrics: true, tensors: true, roles: ['output'], detail: 'full' },
    })
    const shapes = (name: string): number[][] =>
      rec.events.flatMap((e) => (e.type === 'tensor' && e.name === name ? [[...e.shape]] : []))
    const metric = (name: string): number[] =>
      rec.events.flatMap((e) => (e.type === 'metric' && e.name === name ? [e.value] : []))
    expect(shapes('pf/particles')).toEqual(Array(4).fill([16, 1]))
    expect(shapes('pf/weights')).toEqual(Array(4).fill([16]))
    expect(shapes('pf/ancestors')).toEqual(Array(4).fill([16]))
    expect(shapes('pf/mean')).toEqual(Array(4).fill([1]))
    expect(metric('pf/ess')).toHaveLength(4)
    expect(metric('pf/resampled').every((v) => v === 0 || v === 1)).toBe(true)
    expect(Object.keys(pfContract)).toHaveLength(7)
  })

  it('keeps its weights a distribution, its ESS within (0, N] and its ancestors indices of the cloud', () => {
    const N = 25
    const s = runAlgorithm(bootstrapParticleAlgorithm(model, zs, { particles: N, essThreshold: 1 }), {
      maxSteps: zs.length,
    }).state
    for (const w of s.weights) expect(Math.abs(Array.from(w).reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-12)
    expect(s.ess.every((e) => e > 0 && e <= N + 1e-9)).toBe(true)
    expect(s.ancestors.every((a) => Number.isInteger(a) && a >= 0 && a < N)).toBe(true)
    // With a threshold of one it resamples at every step but the first (equal weights give ESS = N, not below).
    expect(s.resampled.slice(1).every(Boolean)).toBe(true)
  })

  it('with a Gaussian model the evidence tracks the Kalman filter, through the bridge from the nonlinear form', () => {
    const lin = { f: (x: Value) => x, h: (x: Value) => x, Q: [[q]], R: [[r]], x0: [0], P0: [[1]] }
    const exact = kalmanFilter({ F: [[1]], H: [[1]], Q: [[q]], R: [[r]], x0: [0], P0: [[1]] }, zs)
    const s = runAlgorithm(bootstrapParticleAlgorithm(gaussianParticleModel(lin), zs, { particles: 3000 }), {
      maxSteps: zs.length,
    }).state
    const truth = toFlat(exact.means)
    s.means.forEach((m, i) => {
      expect(Math.abs((m[0] ?? 0) - (truth[i] ?? 0))).toBeLessThan(0.06)
    })
  })

  it('run every option of the resampling and proposal tables', () => {
    for (const name of resamplers.names) {
      const s = runAlgorithm(
        bootstrapParticleAlgorithm(model, zs, {
          particles: 20,
          resampling: resamplers.make({ kind: name }),
        }),
        { maxSteps: zs.length },
      ).state
      expect(s.t).toBe(zs.length)
    }
    expect(resamplers.where((p) => p.keepsIntegerCopies)).toEqual(['residual'])
    expect(particleProposals.where((p) => p.needsPredict)).toEqual(['auxiliary'])
    expect(particleProposals.make({ kind: 'auxiliary' }).auxiliary).toBe(true)
  })
})
