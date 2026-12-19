import { describe, expect, it } from 'vitest'
import { filtering } from '../dynamics/index.ts'
import { rocAucScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { stump } from '../timeseries/index.ts'
import { changePointDetector, matrixProfileDetector } from './series-detectors.ts'

const noise = toFlat(normal(key(1), [300]))
const wave = Array.from(noise, (e, t) => Math.sin((2 * Math.PI * t) / 20) + 0.1 * e)
/** The wave with twenty values of another rhythm in it. */
const broken = wave.map((v, t) =>
  t >= 140 && t < 160 ? 0.8 * Math.sin((2 * Math.PI * t) / 7) + 0.2 * (noise[t] as number) : v,
)
const inside = broken.map((_, t) => (t >= 140 && t < 160 ? 1 : 0))

/** Three levels, and two lone spikes. */
const levels = Array.from(noise, (e, t) => (t < 80 ? 0 : t < 190 ? 3 : -1) + 0.5 * e)
levels[40] = (levels[40] as number) + 6
levels[250] = (levels[250] as number) - 5

const auc = (y: readonly number[], scores: Tensor | number[]): number => rocAucScore(y, scores).estimate.value

describe('the matrix profile detector', () => {
  const estimator = matrixProfileDetector({ window: 20, contamination: 20 / 300 })

  it('finds a stretch of another rhythm, which the size of the value does not', () => {
    const fitted = estimator.fit({ x: broken })
    expect(auc(inside, broken.map(Math.abs))).toBeLessThan(0.6)
    expect(auc(inside, fitted.anomalyScores(broken))).toBeGreaterThan(0.99)
  })

  it('takes a training score as the mean of the profile over the windows that hold the value', () => {
    const profile = stump(broken, 20).P
    const scores = toFlat(estimator.fit({ x: broken }).anomalyScores(broken))
    for (const t of [0, 19, 150, 299]) {
      const windows = Array.from(profile).filter((_, i) => i <= t && t < i + 20)
      expect(scores[t]).toBeCloseTo(windows.reduce((a, v) => a + v, 0) / windows.length, 10)
    }
  })

  it('compares a new series with the training windows', () => {
    const fitted = estimator.fit({ x: wave })
    expect(auc(inside, fitted.anomalyScores(broken))).toBeGreaterThan(0.99)
  })

  it('is stepped a batch of diagonals at a time', () => {
    const session = estimator.session({ x: broken }, { key: key(0), logs: 'all' })
    session.advance()
    const progress = session
      .run()
      .events.flatMap((e) => (e.type === 'metric' && e.name === 'matrixProfile/progress' ? [e.value] : []))
    expect(progress.length).toBeGreaterThan(5)
    expect(progress.at(-1)).toBe(1)
    const fitted = estimator.fit({ x: broken })
    const revived = estimator.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(revived.anomalyScores(broken))).toEqual(toFlat(fitted.anomalyScores(broken)))
  })
})

describe('the change-point detector', () => {
  const flagged = (labels: Tensor): number[] => Array.from(toFlat(labels)).flatMap((v, t) => (v === -1 ? [t] : []))

  it('flags where the level changes, and the value after a spike', () => {
    const fitted = changePointDetector().fit({ x: levels })
    expect(flagged(fitted.predict(levels))).toEqual([41, 80, 190, 251])
  })

  it('scores a start by the run-length posterior a delay later', () => {
    const fitted = changePointDetector({ delay: 5 }).fit({ x: levels })
    const { centre, noise: scale, segment, hazard } = fitted.params.model
    const reference = filtering.bocpd(
      levels.map((v) => (v - centre) / scale),
      segment,
      hazard,
    )
    const scores = toFlat(fitted.anomalyScores(levels))
    // The detector keeps no run-length rows: these are read from the full filter, which does.
    const rows = reference.runLength as readonly ArrayLike<number>[]
    for (let s = 1; s < levels.length; s++) {
      const at = Math.min(levels.length - 1, s + 4)
      expect(scores[s]).toBeCloseTo((rows[at] as ArrayLike<number>)[at - s + 1] as number, 10)
    }
    expect(scores[0]).toBe(0)
    expect(fitted.params.model.starts).toEqual(scores)
  })

  it('is stepped an observation at a time, and can look for a change of spread', () => {
    const estimator = changePointDetector({ shift: 'mean-and-variance' })
    const session = estimator.session({ x: levels }, { key: key(0), logs: 'all' })
    session.advance()
    const lengths = session
      .run()
      .events.flatMap((e) => (e.type === 'metric' && e.name === 'change/runLength' ? [e.value] : []))
    expect(lengths.length).toBe(301)
    expect(session.fittedAt(100).params.model.starts.length).toBe(100)
    expect(() => changePointDetector({ hazard: 1 })).toThrow(/hazard/)
    expect(() => changePointDetector({ delay: 0 })).toThrow(/delay/)
  })
})
