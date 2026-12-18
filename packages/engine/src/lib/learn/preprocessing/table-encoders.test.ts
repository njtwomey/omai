/** The date, cyclical and target-statistic encoders: in pipelines on a table, on known truths and on refusals. */

import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { table, tableToXy } from '../../data/index.ts'
import { bikeSharingDaily } from '../../datasets/index.ts'
import { linearModel } from '../../linear/index.ts'
import { arange, reshape, type TensorLike, toArray, toFlat } from '../../tensor/index.ts'
import { columnTransformer, pipeline } from '../compose.ts'
import { kFold } from '../model-selection/splitters.ts'
import { leaveOneOutEncoder, quantileEncoder, weightOfEvidenceEncoder } from './supervised-encoders.ts'
import { cyclicalEncoder, datePartsEncoder, epochDays } from './time-features.ts'

/** The encoding of the training rows that `fitTransform` returns. */
const trained = (
  encoder: ReturnType<typeof quantileEncoder | typeof leaveOneOutEncoder | typeof weightOfEvidenceEncoder>,
  data: { readonly x: TensorLike; readonly y: TensorLike },
): number[] => {
  const run = encoder.fitTransform
  if (run === undefined) throw new Error('no fitTransform')
  return toFlat(run(data).transformed)
}

/** The bike sharing table with its date text as days since 1970. */
const bikes = () => {
  const t = bikeSharingDaily()
  const date = t.columns['dteday']
  if (date?.kind !== 'text') throw new Error('expected a text date column')
  // The counts of casual and registered users add to the target, so they stay out.
  const kept = Object.entries(t.columns).filter(([name]) => name !== 'casual' && name !== 'registered')
  const columns = { ...Object.fromEntries(kept), dteday: { kind: 'numeric' as const, values: epochDays(date.values) } }
  return table(columns, { target: 'cnt' })
}

describe('encoders on a table from the data module', () => {
  it('turns a date column and category columns into features of a pipeline', () => {
    const data = tableToXy(bikes())
    const at = (name: string): number => data.featureNames.indexOf(name)
    const model = pipeline([
      [
        'features',
        columnTransformer(
          [
            [
              'date',
              datePartsEncoder({ unit: 'day', parts: ['year', 'month', 'dayOfYear'], cyclical: true }),
              [at('dteday')],
            ],
            ['weather', quantileEncoder(), [at('weathersit')]],
            ['week', cyclicalEncoder({ periods: 7 }), [at('weekday')]],
          ],
          { remainder: 'passthrough' },
        ),
      ],
      ['model', linearModel({ alpha: 1e-6 })],
    ])
    const fitted = model.fit({ x: data.x, y: data.y })
    expect(fitted.score?.({ x: data.x, y: data.y })).toBeGreaterThan(0.7)
    // Saved and read back, the pipeline answers the same.
    const reread = model.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(reread.predict?.(data.x) as never)).toEqual(toFlat(fitted.predict?.(data.x) as never))
  })

  it('encodes a text column of the table by the target', () => {
    const t = table(
      { city: ['Cork', 'Bray', 'Cork', 'Trim', 'Bray', 'Cork'], label: ['yes', 'no', 'yes', 'no', 'no', 'no'] },
      { target: 'label' },
    )
    const data = tableToXy(t, { categorical: 'codes' })
    const e = weightOfEvidenceEncoder({ scheme: 'greedy', smooth: 0.5 }).fit({ x: data.x, y: data.y })
    // Cork has two of the two positives and one of the four negatives.
    const cork = Math.log((2 + 0.5) / (2 + 1) / ((1 + 0.5) / (4 + 1)))
    expect(toFlat(e.transform([[1]]))[0]).toBeCloseTo(cork, 12)
    expect(e.params.priorLogOdds).toBeCloseTo(Math.log(2 / 4), 12)
  })
})

describe('encoding the training rows', () => {
  const x = Array.from({ length: 40 }, (_, i) => [i % 4])
  const y = x.map((_, i) => (i * 7) % 11)

  it('never uses a row’s own target out of fold or leaving it out', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 39 }), (row) => {
        const moved = y.map((v, i) => (i === row ? v + 1000 : v))
        for (const make of [
          () => quantileEncoder({ cv: kFold(5), quantile: 0.9 }),
          () => leaveOneOutEncoder(),
          () => leaveOneOutEncoder({ smooth: 3 }),
        ]) {
          const before = trained(make(), { x, y })[row]
          const after = trained(make(), { x, y: moved })[row]
          expect(after).toBe(before)
        }
      }),
      { numRuns: 10 },
    )
  })

  it('keeps a row’s own class out of its weight of evidence', () => {
    const labels = y.map((v) => (v > 5 ? 1 : 0))
    const flipped = labels.map((v, i) => (i === 3 ? 1 - v : v))
    const make = () => weightOfEvidenceEncoder({ cv: kFold(5) })
    expect(trained(make(), { x, y: flipped })[3]).toBe(trained(make(), { x, y: labels })[3])
  })

  it('reports the category of each query', () => {
    const e = leaveOneOutEncoder()
      .withObservables({ predict: { 'query/codes': true } })
      .fit({ x, y })
    expect(toArray(e.query([[2], [9]]).observed['query/codes'])).toEqual([[2], [-1]])
  })

  it('refuses what it cannot encode', () => {
    expect(() => weightOfEvidenceEncoder().fit({ x, y })).toThrow(/two classes/)
    expect(() => quantileEncoder({ quantile: 2 }).fit({ x, y })).toThrow(/within/)
    expect(() => epochDays(['2025-02-29'])).toThrow(/not an ISO date/)
    expect(() => datePartsEncoder({ parts: ['week' as 'day'] }).fit({ x })).toThrow(/parts are/)
    expect(() => cyclicalEncoder({ periods: [7, 24] }).fit({ x })).toThrow(/2 periods for 1/)
    expect(() => cyclicalEncoder({ periods: 0 }).fit({ x })).toThrow(/positive/)
  })
})

describe('time features', () => {
  it('keeps a missing time missing', () => {
    const x = reshape(epochDays([null, '2000-02-29T23:59:59']), [2, 1])
    const e = datePartsEncoder({ unit: 'day', parts: ['day', 'hour', 'second'] }).fit({ x })
    expect(toArray(e.transform(x))).toEqual([
      [Number.NaN, Number.NaN, Number.NaN],
      [29, 23, 59],
    ])
  })

  it('walks the calendar one day at a time', () => {
    const x = reshape(arange(-800, 800), [1600, 1])
    const fitted = datePartsEncoder({ unit: 'day', parts: ['year', 'month', 'day', 'dayOfYear', 'dayOfWeek'] }).fit({
      x,
    })
    const rows = toArray(fitted.transform(x)) as number[][]
    for (const [i, row] of rows.entries()) {
      const before = rows[i - 1]
      if (before === undefined) continue
      const [year = 0, month = 0, day = 0, ofYear = 0, weekday = 0] = row
      expect(weekday).toBe(((before[4] as number) + 1) % 7)
      if (day !== 1) expect([year, month, day - 1, ofYear - 1]).toEqual(before.slice(0, 4))
      else if (month !== 1) expect([year, month - 1, ofYear - 1]).toEqual([before[0], before[1], before[3]])
      else expect([year - 1, ofYear]).toEqual([before[0], 1])
    }
  })

  it('brings the value back from the circle, within one period', () => {
    fc.assert(
      fc.property(fc.double({ min: -1000, max: 1000, noNaN: true }), fc.integer({ min: 1, max: 365 }), (v, period) => {
        const e = cyclicalEncoder({ periods: period }).fit({ x: [[0]] })
        const back = toFlat(e.inverseTransform(e.transform([[v]])))[0] as number
        const turns = (back - v) / period
        expect(Math.abs(turns - Math.round(turns))).toBeLessThan(1e-9)
      }),
    )
  })

  it('reports the parts and the phase behind its answers', () => {
    const x = [[90_000]]
    const parts = datePartsEncoder({ parts: ['hour', 'year'], cyclical: true })
      .withObservables({ predict: { 'query/parts': true } })
      .fit({ x })
    const answered = parts.query(x)
    expect(toArray(answered.observed['query/parts'].values)).toEqual([[1, 1970]])
    const phase = cyclicalEncoder({ periods: [86_400] })
      .withObservables({ predict: { 'query/phase': true } })
      .fit({ x })
    expect(toFlat(phase.query(x).observed['query/phase'].values)[0]).toBeCloseTo(3600 / 86_400, 12)
  })
})
