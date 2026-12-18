import { expectMatches } from '../../testing/golden.ts'
import { goldenSuite } from '../../testing/suite.ts'
import { tensor } from '../tensor/index.ts'
import {
  type ShrinkageTarget,
  shrinkageTargetMatrix,
  targetShrinkage,
  targetShrinkageEstimator,
} from './shrinkage-targets.ts'

const rule = (o: Readonly<Record<string, unknown>>): 'analytic' | 'oas' | 'rblw' =>
  (o['rule'] as 'analytic' | 'oas' | 'rblw' | undefined) ?? 'analytic'

const estimate = (x: Parameters<typeof targetShrinkage>[0], o: Readonly<Record<string, unknown>>) =>
  targetShrinkageEstimator({ target: o['target'] as ShrinkageTarget, rule: rule(o) }).fit({ x })

// The function and the estimator on the iterative base are both held to the reference intensity and covariance.
goldenSuite('shrinkage targets against the references', 'covariance/shrinkage_targets', {
  target: ([x], o) => tensor(shrinkageTargetMatrix(x, o['target'] as ShrinkageTarget)),
  intensity: ([x], o, c) => {
    expectMatches(estimate(x, o).params.shrinkage, c.output, c.rtol, c.atol, `${c.name} (estimator)`)
    return targetShrinkage(x, { target: o['target'] as ShrinkageTarget, intensity: rule(o) }).shrinkage
  },
  covariance: ([x], o, c) => {
    expectMatches(tensor(estimate(x, o).params.covariance), c.output, c.rtol, c.atol, `${c.name} (estimator)`)
    return tensor(targetShrinkage(x, { target: o['target'] as ShrinkageTarget, intensity: rule(o) }).covariance)
  },
})
