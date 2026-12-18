import { expectMatches } from '../../testing/golden.ts'
import { learnGolden, num } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import { type Tensor, tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { cStepAlgorithm, ellipticEnvelope, fastMcdAlgorithm, minCovDet } from './robust.ts'

learnGolden('the minimum covariance determinant and elliptic envelope against scikit-learn', 'covariance/robust', {
  mcd: (inputs, p, c) => {
    const [x] = inputs as [Tensor]
    const fraction = num(p, 'fraction')
    const f = minCovDet({ ...(fraction > 0 ? { supportFraction: fraction } : {}), nTrials: 30 }).fit(
      { x },
      { key: key(0) },
    )
    // The stepped algorithm that the estimator runs, driven directly: its raw and reweighted estimates.
    const s = runAlgorithm(
      fastMcdAlgorithm(x, { ...(fraction > 0 ? { supportFraction: fraction } : {}), nTrials: 30 }),
      {
        key: key(0),
        maxSteps: 200,
      },
    ).state
    const want = c.output as Record<string, unknown>
    expectMatches(tensor(s.rawLocation), want['rawLocation'], c.rtol, c.atol, `${c.name}/rawLocation (algorithm)`)
    expectMatches(tensor(s.rawCovariance), want['rawCovariance'], c.rtol, c.atol, `${c.name}/rawCovariance (algorithm)`)
    expectMatches(tensor(s.location), want['location'], c.rtol, c.atol, `${c.name}/location (algorithm)`)
    expectMatches(tensor(s.covariance), want['covariance'], c.rtol, c.atol, `${c.name}/covariance (algorithm)`)
    expectMatches(
      tensor(s.support.map((v) => (v ? 1 : 0))),
      want['support'],
      c.rtol,
      c.atol,
      `${c.name}/support (algorithm)`,
    )
    return {
      location: f.params.location,
      covariance: f.params.covariance,
      rawLocation: f.params.rawLocation,
      rawCovariance: f.params.rawCovariance,
      support: f.params.support.map((s) => (s ? 1 : 0)),
      mahalanobis: Array.from(toFlat(f.mahalanobis(x))),
    }
  },
  cstep: (inputs) => {
    const [x, start] = inputs as [Tensor, Tensor]
    const run = runAlgorithm(cStepAlgorithm(x, Array.from(toFlat(start))), { maxSteps: 100 })
    const n = x.shape[0] ?? 0
    const inside = new Set(run.state.support)
    return {
      location: run.state.location,
      covariance: run.state.covariance,
      support: Array.from({ length: n }, (_, i) => (inside.has(i) ? 1 : 0)),
    }
  },
  envelope: (inputs, p) => {
    const [x] = inputs as [Tensor]
    const f = ellipticEnvelope({ contamination: num(p, 'contamination'), nTrials: 30 }).fit({ x }, { key: key(0) })
    return {
      decision: Array.from(toFlat(f.decisionFunction(x))),
      predict: Array.from(toFlat(f.predict(x))),
      offset: -f.params.threshold,
    }
  },
})
