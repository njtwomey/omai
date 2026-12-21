import { expect } from 'vitest'
import { learnGolden, num, str } from '../../testing/learn.ts'
import { toFlat } from '../tensor/index.ts'
import { bocpdDetector, changepointData } from './bocpd-detector.ts'

// Adams and MacKay's recursion, written out in numpy with scipy's predictive densities (no installed library runs it).
// The detector is run with each segment model of the reference: the same per-step log predictive, predictive mean and
// spread, change probability, most probable run length and total evidence.
const KNOBS = [
  'sigma',
  'priorMean',
  'priorStd',
  'mean',
  'alpha',
  'beta',
  'mu0',
  'kappa0',
  'alpha0',
  'beta0',
  'shape',
  'rate',
] as const

learnGolden(
  'the BOCPD detector against Adams and MacKay in numpy and scipy',
  'timeseries/bocpd_detector',
  {
    bocpd: ([y], p, c) => {
      // The knobs of the segment model are the case's parameters of the same names; the hazard's rate is `hazardRate`.
      const knobs = Object.fromEntries(KNOBS.filter((k) => p[k] !== undefined).map((k) => [k, num(p, k)]))
      const fitted = bocpdDetector({
        model: { kind: str(p, 'model'), ...knobs },
        hazard: { kind: 'constant', rate: num(p, 'hazardRate') },
      }).fit(changepointData(Array.from(toFlat(y as never))))
      expect(fitted.params.steps, c.name).toBe(toFlat(y as never).length)
      const f = fitted.params
      return {
        logPredictive: [...f.logPredictive],
        predictiveMean: [...f.predictiveMean],
        predictiveStd: [...f.predictiveStd],
        changeProbability: [...f.changeProbability],
        mapRunLength: [...f.mapRunLength],
        mapProbability: [...f.mapProbability],
        logEvidence: f.logEvidence,
      }
    },
  },
  ['bocpd'],
)
