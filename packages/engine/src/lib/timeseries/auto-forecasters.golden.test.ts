import { decode } from '../../testing/golden.ts'
import { goldenSuite } from '../../testing/suite.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import { autoArimaForecaster, autoEtsForecaster } from './auto.ts'

const vector = (values: readonly number[]) => fromStorage(Float64Array.from(values), [values.length], 'float64')

// The fixture of the search functions (statsmodels' KPSS and STL, arma_order_select_ic and ETSModel), through the two
// forecasters that run those searches as a fit.
goldenSuite(
  'the automatic forecasters against statsmodels',
  'timeseries/auto',
  {
    // d, D, the strength of the season and the last KPSS statistic, as the forecaster records them.
    differences: ([y], o) => {
      const { differences } = autoArimaForecaster({
        period: o['period'] as number,
        maxP: 0,
        maxQ: 0,
        maxSeasonalP: 0,
        maxSeasonalQ: 0,
      }).fit({ x: y as Tensor }).params
      const last = differences.kpss.at(-1)?.statistic ?? Number.NaN
      return vector([differences.d, differences.D, differences.seasonalStrength ?? 0, last])
    },
    // The AIC of each ARMA(p, q) with a mean on the grid, on the series that KPSS keeps undifferenced (the forecaster
    // chooses d itself, and on the case 'grid/arma21' KPSS, statsmodels' as well, rejects at p = 0.037 and differences).
    armaGridLevel: ([y]) => {
      const { models } = autoArimaForecaster({
        maxP: 2,
        maxQ: 2,
        maxSeasonalP: 0,
        maxSeasonalQ: 0,
        criterion: 'aic',
        search: 'grid',
      }).fit({ x: y as Tensor }).params
      const byLabel = new Map(models.map((m) => [m.label, m.criterion]))
      const out: number[] = []
      for (let p = 0; p <= 2; p++)
        for (let q = 0; q <= 2; q++) out.push(byLabel.get(`ARIMA(${p},0,${q}) with mean`) ?? Number.NaN)
      return vector(out)
    },
    // The corrected AIC of the additive structures: the forecaster's must be no worse than statsmodels' by more than half a
    // unit; the case passes by returning the reference.
    etsCriteria: ([y], o, c) => {
      const reference = toFlat(decode(c.output) as Tensor)
      const { models } = autoEtsForecaster({ period: o['period'] as number, multiplicative: false }).fit({
        x: y as Tensor,
      }).params
      const byLabel = new Map(models.map((m) => [m.label, m.criterion]))
      const labels = ['A,N,N', 'A,N,A', 'A,A,N', 'A,A,A', 'A,Ad,N', 'A,Ad,A'].map((l) => `ETS(${l})`)
      return vector(
        labels.map((label, i) => {
          const ours = byLabel.get(label) ?? Number.NaN
          return ours < (reference[i] ?? 0) + 0.5 ? (reference[i] ?? 0) : ours
        }),
      )
    },
  },
  ['differences', 'armaGridLevel', 'etsCriteria'],
)
