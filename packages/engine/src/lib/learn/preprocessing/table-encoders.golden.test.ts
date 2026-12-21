import { learnGolden, num, str } from '../../../testing/learn.ts'
import { type Tensor, toFlat } from '../../tensor/index.ts'
import { kFold, stratifiedKFold } from '../model-selection/splitters.ts'
import { leaveOneOutEncoder, quantileEncoder, weightOfEvidenceEncoder } from './supervised-encoders.ts'
import { cyclicalEncoder, type DatePart, datePartsEncoder, epochDays } from './time-features.ts'

type In = readonly [Tensor, Tensor, Tensor]

const trained = <T extends { readonly transformed: Tensor }>(run: T | undefined): Tensor => {
  if (run === undefined) throw new Error('no fitTransform')
  return run.transformed
}

learnGolden('target encoders against pandas and statsmodels', 'learn/preprocessing/supervised_encoders', {
  leave_one_out: (inputs, p) => {
    const [x, y, queries] = inputs as In
    const encoder = leaveOneOutEncoder({ smooth: num(p, 'smooth') })
    return {
      train: trained(encoder.fitTransform?.({ x, y })),
      transform: encoder.fit({ x, y }).transform(queries),
    }
  },
  quantile: (inputs, p) => {
    const [x, y, queries] = inputs as In
    const encoder = quantileEncoder({
      quantile: num(p, 'quantile'),
      smooth: num(p, 'smooth'),
      cv: kFold(num(p, 'folds')),
    })
    return {
      train: trained(encoder.fitTransform?.({ x, y })),
      transform: encoder.fit({ x, y }).transform(queries),
    }
  },
  evidence: (inputs, p) => {
    const [x, y, queries] = inputs as In
    const encoder = weightOfEvidenceEncoder({ smooth: num(p, 'smooth'), cv: stratifiedKFold(num(p, 'folds')) })
    const fitted = encoder.fit({ x, y })
    return {
      train: trained(encoder.fitTransform?.({ x, y })),
      transform: fitted.transform(queries),
      value: fitted.params.informationValue,
    }
  },
  evidence_logistic: (inputs) => {
    const [x, y, queries] = inputs as In
    return { transform: weightOfEvidenceEncoder({ smooth: 0 }).fit({ x, y }).transform(queries) }
  },
})

const EVERY: readonly DatePart[] = [
  'year',
  'quarter',
  'month',
  'day',
  'dayOfWeek',
  'dayOfYear',
  'hour',
  'minute',
  'second',
]

learnGolden('date parts against pandas, and periodic columns against numpy', 'learn/preprocessing/time_features', {
  parts: ([x]) => ({
    transform: datePartsEncoder({ parts: EVERY })
      .fit({ x: x as Tensor })
      .transform(x as Tensor),
  }),
  cyclical_parts: ([x]) => ({
    transform: datePartsEncoder({ parts: EVERY, cyclical: true })
      .fit({ x: x as Tensor })
      .transform(x as Tensor),
  }),
  iso: (_inputs, p) => ({ days: toFlat(epochDays(str(p, 'texts').split(';'))) }),
  cyclical: ([x], p) => ({
    transform: cyclicalEncoder({ periods: p['periods'] as (number | null)[] })
      .fit({ x: x as Tensor })
      .transform(x as Tensor),
  }),
})
