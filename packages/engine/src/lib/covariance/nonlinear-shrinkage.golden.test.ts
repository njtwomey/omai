import { expectMatches } from '../../testing/golden.ts'
import { goldenSuite } from '../../testing/suite.ts'
import { tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import {
  nonlinearShrinkageAlgorithm,
  nonlinearShrinkageEstimator,
  quadraticInverseShrinkage,
} from './nonlinear-shrinkage.ts'

type Rows = Parameters<typeof quadraticInverseShrinkage>[0]

const options = (o: Readonly<Record<string, unknown>>) => ({ assumeCentered: o['assumeCentered'] === true })
const fit = (x: Rows, o: Readonly<Record<string, unknown>>) => quadraticInverseShrinkage(x, options(o))
const stepped = (x: Rows, o: Readonly<Record<string, unknown>>) =>
  runAlgorithm(nonlinearShrinkageAlgorithm(x, options(o)), { maxSteps: 2 }).state
const estimate = (x: Rows, o: Readonly<Record<string, unknown>>) => nonlinearShrinkageEstimator(options(o)).fit({ x })

// The function, the stepped algorithm and the estimator are all held to the same reference values.
goldenSuite('quadratic-inverse shrinkage against a transcription of QIS.m', 'covariance/nonlinear_shrinkage', {
  covariance: ([x], o, c) => {
    expectMatches(tensor(stepped(x, o).covariance), c.output, c.rtol, c.atol, `${c.name} (algorithm)`)
    expectMatches(tensor(estimate(x, o).params.covariance), c.output, c.rtol, c.atol, `${c.name} (estimator)`)
    return tensor(fit(x, o).covariance)
  },
  sampleEigenvalues: ([x], o, c) => {
    expectMatches(tensor(stepped(x, o).sampleEigenvalues), c.output, c.rtol, c.atol, `${c.name} (algorithm)`)
    return tensor(fit(x, o).sampleEigenvalues)
  },
  shrunkEigenvalues: ([x], o, c) => {
    expectMatches(tensor(stepped(x, o).shrunkEigenvalues), c.output, c.rtol, c.atol, `${c.name} (algorithm)`)
    return tensor(fit(x, o).shrunkEigenvalues)
  },
  estimatorLocation: ([x], o) => tensor(estimate(x, o).params.location),
  estimatorPrecision: ([x], o) => tensor(estimate(x, o).params.precision),
  estimatorMahalanobis: ([x], o) => estimate(x, o).mahalanobis(x),
})
