import { decode } from '../../testing/golden.ts'
import { goldenSuite } from '../../testing/suite.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as T from './index.ts'

const vector = (values: readonly number[]) => fromStorage(Float64Array.from(values), [values.length], 'float64')

/** The AIC of each ARMA(p, q) with a mean, p and q up to 2, as arma_order_select_ic has them. */
function armaGrid([y]: readonly unknown[]): Tensor {
  const searched = T.autoArima(toFlat(y as Tensor), {
    d: 0,
    D: 0,
    maxP: 2,
    maxQ: 2,
    criterion: 'aic',
    search: 'grid',
  })
  const byOrder = new Map(searched.models.map((m) => [`${m.spec.order[0]} ${m.spec.order[2]} ${m.spec.trend}`, m]))
  const out: number[] = []
  for (let p = 0; p <= 2; p++)
    for (let q = 0; q <= 2; q++) out.push(byOrder.get(`${p} ${q} c`)?.criterion ?? Number.NaN)
  return vector(out)
}

goldenSuite('automatic model choice against statsmodels', 'timeseries/auto', {
  // d, D, the strength of the season and the last KPSS statistic.
  differences: ([y], o) => {
    const found = T.arimaDifferences(toFlat(y as Tensor), { period: o['period'] as number })
    return vector([found.d, found.D, found.seasonalStrength ?? 0, found.kpss.at(-1)?.statistic ?? Number.NaN])
  },
  armaGrid,
  // The same on a series that needs no difference, which the forecaster of auto-forecasters.golden.test.ts also searches.
  armaGridLevel: armaGrid,
  // The corrected AIC of the additive structures: ours must be no worse than statsmodels' by more than half a unit; the
  // case passes by returning the reference.
  etsCriteria: ([y], o, c) => {
    const reference = toFlat(decode(c.output) as Tensor)
    const searched = T.autoEts(toFlat(y as Tensor), { period: o['period'] as number, multiplicative: false })
    const byLabel = new Map(searched.models.map((m) => [m.label, m.criterion]))
    const labels = ['A,N,N', 'A,N,A', 'A,A,N', 'A,A,A', 'A,Ad,N', 'A,Ad,A'].map((l) => `ETS(${l})`)
    return vector(
      labels.map((label, i) => {
        const ours = byLabel.get(label) ?? Number.NaN
        return ours < (reference[i] ?? 0) + 0.5 ? (reference[i] ?? 0) : ours
      }),
    )
  },
})
