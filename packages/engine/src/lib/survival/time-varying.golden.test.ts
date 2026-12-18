import { goldenSuite, type Params } from '../../testing/suite.ts'
import { asTensor, type Tensor, toFlat } from '../tensor/index.ts'
import * as S from './index.ts'

const ties = (p: Params): S.CoxTies => p['ties'] as S.CoxTies
const vec = (...parts: readonly (readonly number[])[]): Tensor => asTensor(parts.flat()) as Tensor

const fitted = (fit: S.CoxFit): Tensor =>
  vec(
    fit.beta,
    fit.coefficients.map((c) => c.standardError),
    [fit.logLikelihood],
  )

goldenSuite('survival with late entry and changing covariates', 'survival/time_varying', {
  startStopRows: ([time, event, entry, z, switchAt]) => {
    const n = toFlat(asTensor(time)).length
    const at = toFlat(asTensor(switchAt ?? time))
    // Every subject starts switched off at time 0 and switches on at its own time.
    const ids = Array.from({ length: n }, (_, i) => i)
    const rows = S.startStopRows(
      { time, event: event ?? time, entry: entry ?? time, x: z ?? time },
      { id: [...ids, ...ids], time: [...ids.map(() => 0), ...at], x: [...ids.map(() => 0), ...ids.map(() => 1)] },
    )
    return vec(toFlat(rows.id), toFlat(rows.entry), toFlat(rows.time), toFlat(rows.event), toFlat(rows.x))
  },
  coxEntry: ([entry, time, event, x], p) =>
    fitted(S.coxPh(S.coxData(time, event, x ?? time, { entry: entry ?? time }), { ties: ties(p) })),
  coxEntryStrata: ([entry, time, event, x, strata]) =>
    fitted(S.coxPh(S.coxData(time, event, x ?? time, { entry: entry ?? time, strata: strata ?? time }))),
  coxEntryBaseline: ([entry, time, event, x, beta]) => {
    const data = S.coxData(time, event, x ?? time, { entry: entry ?? time })
    const b = toFlat(asTensor(beta ?? time))
    const eta = toFlat(asTensor(x ?? time)).reduce<number[]>((out, v, i) => {
      const row = Math.floor(i / b.length)
      out[row] = (out[row] ?? 0) + v * (b[i % b.length] as number)
      return out
    }, [])
    const baseline = S.breslowBaseline(eta, time, event ?? time, { entry: entry ?? time })
    const residual = S.martingaleResiduals(data, { beta: [...b], baseline })
    return vec(baseline[0]?.cumulativeHazard ?? [], residual)
  },
  kmEntry: ([entry, time, event]) => {
    const c = S.kaplanMeier(time, event, { entry: entry ?? time })
    return vec(c.time, c.survival, c.standardError, c.atRisk, c.events)
  },
  concordanceEntry: ([entry, time, event, score]) => {
    const c = S.concordanceIndex(time, event, score ?? time, { entry: entry ?? time })
    return vec([c.concordance, c.concordant, c.discordant, c.tied, c.comparable])
  },
  aftEntry: ([entry, time, event, x], p) => {
    const data = S.aftData(time, event, x, undefined, { entry: entry ?? time })
    const fit = S.aft(data, { distribution: p['distribution'] as S.AftDistribution })
    return vec(
      fit.theta,
      fit.coefficients.map((c) => c.standardError),
      [fit.logLikelihood],
    )
  },
})
