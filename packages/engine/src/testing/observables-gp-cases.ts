/**
 * The table of the observability test of gp: one row per indexed algorithm and estimator, and one more where a knob takes
 * another path through the fit (expectation propagation, held hyperparameters, another likelihood). The data are twelve
 * rows of one feature; the failures are targets so large that their squares overflow. Not part of the public API:
 * `lib/gp/observables.test.ts` reads it, with the exemptions beside it.
 */

import * as G from '../lib/gp/index.ts'
import { rbfKernel } from '../lib/kernels/index.ts'
import { key } from '../lib/random/index.ts'
import { defaults } from '../lib/space/index.ts'
import { arange, greater, mul, sin, stack, where } from '../lib/tensor/index.ts'
import {
  type Algorithm,
  bayesianCase,
  estimatorCase,
  failureFixture,
  type ObservableCase,
  pathCase,
} from '../lib/trace/index.ts'

const i = arange(12)
const x = stack([mul(i, 0.4)], 1)
const y = sin(mul(i, 0.4))
const labels = where(greater(y, 0), 1, 0)
const regression = { x, y }
const binary = { x, y: labels }
// Targets so large that their squares overflow.
const hugeRegression = { x, y: mul(y, 1e200) }

const gram = () => rbfKernel().k(x)

// The cheap fidelity is half the expensive one.
const fidelities = { low: { x, y: mul(y, 0.5) }, high: regression }

/** The algorithm of an estimator's method on a dataset, at the method's own defaults: what a failure fixture runs. */
const algorithmOf = <Data, St, C extends Record<string, unknown>, P extends string>(
  estimator: {
    method(data: Data): {
      readonly config: Parameters<typeof defaults>[0]
      make(config: C, k: ReturnType<typeof key>): Algorithm<St, P>
    }
  },
  data: Data,
): Algorithm<St, P> => {
  const method = estimator.method(data)
  return method.make(defaults(method.config) as C, key(0))
}

/** The cases of gp. */
export const cases: readonly ObservableCase[] = [
  pathCase('laplaceMarginal', (tracer, policy) => G.laplaceMarginal(rbfKernel(), x, labels, { tracer, policy })),
  pathCase('epMarginal', (tracer, policy) => G.epMarginal(rbfKernel(), x, labels, { tracer, policy })),
  bayesianCase('laplaceAlgorithm', () => G.laplaceAlgorithm(gram(), labels)),
  bayesianCase('epAlgorithm', () => G.epAlgorithm(gram(), labels), { steps: 36 }),
  bayesianCase('svgpAlgorithm', () => G.svgpAlgorithm(regression, { inducing: 4, batch: 6, learningRate: 0.05 }), {
    randomSteps: true,
    failure: failureFixture(() => G.svgpAlgorithm(hugeRegression, { inducing: 4, batch: 6 })),
  }),
  bayesianCase(
    'svgpAlgorithm:natural',
    () =>
      G.svgpAlgorithm(binary, {
        inducing: 4,
        batch: 0,
        natural: true,
        likelihood: G.svgpLikelihoodConfig({ kind: 'bernoulli' }),
      }),
    { startOnly: true },
  ),
  bayesianCase('heteroscedasticGpAlgorithm', () => G.heteroscedasticGpAlgorithm(regression, { optimise: false }), {
    failure: failureFixture(() => G.heteroscedasticGpAlgorithm(hugeRegression, { optimise: false })),
  }),
  estimatorCase('heteroscedasticGp', () => G.heteroscedasticGp.with({ optimise: false }), regression, {
    kind: 'bayesian',
    failure: failureFixture(() => algorithmOf(G.heteroscedasticGp.with({ optimise: false }), hugeRegression)),
  }),
  bayesianCase('multiFidelityGpAlgorithm', () => G.multiFidelityGpAlgorithm(fidelities, { restarts: 1 }), {
    startOnly: true,
    steps: 60,
    skip: {
      'R7.failure': 'the values are divided by their own scale before the fit, so large ones cannot overflow it',
    },
  }),
  estimatorCase('multiFidelityGp', () => G.multiFidelityGp.with({ low: fidelities.low, restarts: 1 }), regression, {
    startOnly: true,
    kind: 'bayesian',
    steps: 60,
    skip: {
      'R7.failure': 'the values are divided by their own scale before the fit, so large ones cannot overflow it',
    },
  }),
  estimatorCase('gpRegression', () => G.gpRegression, regression, {
    kind: 'bayesian',
    failure: failureFixture(() => algorithmOf(G.gpRegression, hugeRegression)),
  }),
  estimatorCase('gpRegression:held', () => G.gpRegression.with({ optimise: false }), regression, {
    kind: 'bayesian',
    skip: { R3: 'the hyperparameters are held: nothing is optimised and nothing is recorded but the end' },
  }),
  estimatorCase('gpClassifier', () => G.gpClassifier, binary, { kind: 'bayesian', steps: 200 }),
  estimatorCase('gpClassifier:ep', () => G.gpClassifier.with({ method: 'ep', likelihood: 'probit' }), binary, {
    kind: 'bayesian',
    steps: 400,
  }),
  estimatorCase('sparseGp', () => G.sparseGp.with({ inducing: 4 }), regression, {
    startOnly: true,
    kind: 'bayesian',
    failure: failureFixture(() => algorithmOf(G.sparseGp.with({ inducing: 4 }), hugeRegression)),
  }),
  estimatorCase('svgp', () => G.svgp.with({ inducing: 4, batch: 6, learningRate: 0.05, maxIter: 60 }), regression, {
    randomSteps: true,
    kind: 'bayesian',
  }),
  estimatorCase('relevanceVectorMachine', () => G.relevanceVectorMachine, regression, {
    kind: 'bayesian',
    failure: failureFixture(() => algorithmOf(G.relevanceVectorMachine, hugeRegression)),
  }),
]

/** Indexed methods of gp with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
