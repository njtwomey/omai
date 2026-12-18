import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../../testing/golden.ts'
import { key } from '../../random/index.ts'
import { add, mul, reshape, square, sub, type Tensor, tensor, toFlat } from '../../tensor/index.ts'
import { leaveFutureOut } from './lfo.ts'
import { looPit } from './loo-pit.ts'
import { powerScaleSensitivity } from './power-scaling.ts'
import { bayesianR2, residualR2 } from './r-squared.ts'

/** The series of the leave-future-out cases: the posterior of the level of a N(level, 1) series, from fixed normals. */
function normalRefit(y: Tensor, z: Tensor): (cutoff: number) => Tensor {
  const series = toFlat(y)
  return (cutoff) => {
    const precision = cutoff + 0.01
    const centre = series.slice(0, cutoff).reduce((a, b) => a + b, 0) / precision
    const mu = add(mul(z, 1 / Math.sqrt(precision)), centre)
    return sub(mul(square(sub(y, reshape(mu, [-1, 1]))), -0.5), 0.5 * Math.log(2 * Math.PI)) as Tensor
  }
}

describe('probprog/validation checks of a fitted model against ArviZ', () => {
  for (const c of loadFixture('probprog/validation/model_checks').cases) {
    it(c.name, () => {
      const inputs = c.inputs.map((x) => decode(x) as Tensor)
      const [a, b, d, e] = inputs as [Tensor, Tensor, Tensor, Tensor]
      const out = c.output as Record<string, unknown>
      switch (c.fn) {
        case 'looPit':
          expectMatches(looPit(a, b, d).pit, c.output, c.rtol, c.atol, c.name)
          return
        case 'looPitTies': {
          const r = looPit(a, b, d)
          expectMatches(add(r.below, mul(r.tied, e)) as Tensor, c.output, c.rtol, c.atol, c.name)
          return
        }
        case 'r2Sigma':
          expectMatches(bayesianR2(a, { sigma: b }).draws, c.output, c.rtol, c.atol, c.name)
          return
        case 'r2Variance':
          expectMatches(bayesianR2(a, { variance: b }).draws, c.output, c.rtol, c.atol, c.name)
          return
        case 'r2Bernoulli':
          expectMatches(bayesianR2(a).draws, c.output, c.rtol, c.atol, c.name)
          return
        case 'r2Residual':
          expectMatches(residualR2(a, b).draws, c.output, c.rtol, c.atol, c.name)
          return
        case 'psense': {
          const r = powerScaleSensitivity({ draws: { theta: a }, logPrior: b, logLik: d })
          expectMatches(tensor(r.rows.map((row) => row.prior)), out['prior'], c.rtol, c.atol, `${c.name}.prior`)
          expectMatches(
            tensor(r.rows.map((row) => row.likelihood)),
            out['likelihood'],
            c.rtol,
            c.atol,
            `${c.name}.likelihood`,
          )
          expect(r.rows.map((row) => row.diagnosis)).toEqual(out['diagnosis'])
          return
        }
        case 'lfo': {
          const params = c.params as { method: 'exact' | 'approx'; horizon: number; minObservations: number }
          const r = leaveFutureOut({
            observations: a.shape[0] ?? 0,
            minObservations: params.minObservations,
            horizon: params.horizon,
            method: params.method,
            refit: normalRefit(a, b),
            key: key(0),
          })
          expectMatches(tensor([r.elpd, r.se, r.p]), out['estimate'], c.rtol, c.atol, `${c.name}.estimate`)
          expectMatches(tensor(Array.from(r.pointwise)), out['pointwise'], c.rtol, c.atol, `${c.name}.pointwise`)
          expect([...r.refits]).toEqual(toFlat(decode(out['refits'] as never) as Tensor))
          if (params.method === 'approx') {
            const k = tensor(Array.from(r.paretoK ?? [], (v) => (Number.isNaN(v) ? -99 : v)))
            expectMatches(k, out['paretoK'], 1e-8, 1e-10, `${c.name}.paretoK`)
          }
          return
        }
        default:
          throw new Error(`no function ${c.fn}`)
      }
    })
  }
})
