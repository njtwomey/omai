/**
 * The table of the observability test of kernel-methods: one row per indexed algorithm and estimator, one for each exported
 * algorithm without a tag, and one for each function that runs one of them in a single call. The data are twelve rows of two
 * features; the failures are step sizes and features so large that the expansion leaves the finite numbers. Not part of the
 * public API: `lib/kernel-methods/observables.test.ts` reads it, with the exemptions beside it.
 */

import * as K from '../lib/kernel-methods/index.ts'
import { linearKernel, rbfKernel } from '../lib/kernels/index.ts'
import { smoothSolverConfig } from '../lib/optim/index.ts'
import { key } from '../lib/random/index.ts'
import { defaults } from '../lib/space/index.ts'
import { add, arange, cos, greater, mul, neg, sin, stack, where } from '../lib/tensor/index.ts'
import {
  type Algorithm,
  estimatorCase,
  failureFixture,
  type ObservableCase,
  onlineCase,
  pathCase,
  solverCase,
} from '../lib/trace/index.ts'

const i = arange(12)
const x = stack([sin(mul(i, 1.3)), cos(mul(i, 0.7))], 1)
const y = add(sin(mul(i, 1.3)), mul(cos(mul(i, 0.7)), 0.5))
const labels = where(greater(y, 0), 1, 0)
const signs = where(greater(y, 0), 1, -1)
const regression = { x, y }
const binary = { x, y: labels }
// Features so large that a linear kernel between two rows overflows.
const hugeX = mul(x, 1e200)
const hugeRegression = { x: hugeX, y }
const hugeBinary = { x: hugeX, y: labels }

const linear = { kernel: 'linear', gamma: 1 } as const
const grams = () => [linearKernel().k(x), rbfKernel().k(x)]

/** The algorithm of an estimator's method on a dataset, at the method's own defaults: what a failure fixture runs. */
const algorithmOf = <S, C extends Record<string, unknown>, P extends string>(estimator: {
  method(data: typeof regression): {
    readonly config: Parameters<typeof defaults>[0]
    make(config: C, k: ReturnType<typeof key>): Algorithm<S, P>
  }
}) => {
  return (data: typeof regression) => {
    const method = estimator.method(data)
    return method.make(defaults(method.config) as C, key(0))
  }
}

const greedy =
  'one latent component per step: it has no objective of its own and no stop test, it ends at the last component'
const directSolve = 'a direct solve in one step: there is no stop test'
const greedyImports =
  'a greedy search for the import vectors: its stop test is the relative gain of the next one, not a first-order measure'

/** The cases of kernel-methods. */
export const cases: readonly ObservableCase[] = [
  // the online learners
  onlineCase('klmsAlgorithm', () => K.klmsAlgorithm(regression, K.klmsDefaults), {
    failure: failureFixture(() => K.klmsAlgorithm(regression, { ...K.klmsDefaults, eta: 1e300 })),
  }),
  onlineCase('klmsAlgorithm:quantised', () =>
    K.klmsAlgorithm(regression, { ...K.klmsDefaults, quantisation: 0.5, budget: 4, epochs: 2 }),
  ),
  onlineCase('kernelPerceptronAlgorithm', () => K.kernelPerceptronAlgorithm(binary, K.kernelPerceptronDefaults), {
    failure: failureFixture(() =>
      K.kernelPerceptronAlgorithm(hugeBinary, { ...K.kernelPerceptronDefaults, ...linear }),
    ),
  }),
  onlineCase('kernelPerceptronAlgorithm:projectron', () =>
    K.kernelPerceptronAlgorithm(binary, { ...K.kernelPerceptronDefaults, budget: 'projectron', eta: 0.1 }),
  ),
  onlineCase(
    'kernelPassiveAggressiveAlgorithm',
    () => K.kernelPassiveAggressiveAlgorithm(binary, K.kernelPassiveAggressiveDefaults),
    {
      failure: failureFixture(() =>
        K.kernelPassiveAggressiveAlgorithm(hugeBinary, { ...K.kernelPassiveAggressiveDefaults, ...linear }),
      ),
    },
  ),
  onlineCase('krlsAlgorithm', () => K.krlsAlgorithm(regression, K.krlsDefaults), {
    failure: failureFixture(() => K.krlsAlgorithm(hugeRegression, { ...K.krlsDefaults, ...linear })),
  }),
  onlineCase('krlsAlgorithm:sliding-window', () =>
    K.krlsAlgorithm(regression, { ...K.krlsDefaults, criterion: 'sliding-window', budget: 4 }),
  ),
  onlineCase('normaAlgorithm', () => K.normaAlgorithm(regression, K.normaDefaults), {
    failure: failureFixture(() => K.normaAlgorithm(regression, { ...K.normaDefaults, eta: 1e300 })),
  }),
  // the other algorithms
  solverCase('kernelPlsAlgorithm', () => K.kernelPlsAlgorithm(regression, K.kernelPlsDefaults), {
    steps: 5,
    skip: { R3: greedy },
    failure: failureFixture(() => K.kernelPlsAlgorithm(hugeRegression, { ...K.kernelPlsDefaults, ...linear })),
  }),
  solverCase('mklAlgorithm', () => K.mklAlgorithm(grams(), y), {
    failure: failureFixture(() => K.mklAlgorithm(grams(), mul(y, 1e200))),
  }),

  // the estimators solved through the solver slot
  estimatorCase('approximateKernelRidge', () => K.approximateKernelRidge({ nComponents: 6 }), regression, {
    randomSteps: true,
    skip: { 'R3.stop': directSolve },
  }),
  estimatorCase(
    'approximateKernelRidge:lbfgs',
    () => K.approximateKernelRidge({ nComponents: 6, solver: smoothSolverConfig({ kind: 'lbfgs' }) }),
    regression,
    { startOnly: true },
  ),
  estimatorCase('kernelLogisticRegression', () => K.kernelLogisticRegression(), binary, {
    failure: failureFixture(() => algorithmOf(K.kernelLogisticRegression({ ...linear }))(hugeBinary)),
  }),
  estimatorCase(
    'kernelLogisticRegression:lbfgs',
    () => K.kernelLogisticRegression({ solver: smoothSolverConfig({ kind: 'lbfgs' }) }),
    binary,
  ),
  estimatorCase('lssvm', () => K.lssvm(), binary, { skip: { 'R3.stop': directSolve } }),
  estimatorCase('lssvm:lbfgs', () => K.lssvm({ solver: smoothSolverConfig({ kind: 'lbfgs' }) }), binary),
  estimatorCase('kernelRidgeClassifier', () => K.kernelRidgeClassifier(), binary, {
    skip: { 'R3.stop': directSolve },
  }),
  estimatorCase('kernelExpectileRegression', () => K.kernelExpectileRegression({ tau: 0.3 }), regression, {
    failure: failureFixture(() => algorithmOf(K.kernelExpectileRegression({ ...linear }))(hugeRegression)),
  }),
  estimatorCase(
    'kernelExpectileRegression:lbfgs',
    () => K.kernelExpectileRegression({ tau: 0.3, solver: smoothSolverConfig({ kind: 'lbfgs' }) }),
    regression,
  ),
  estimatorCase('importVectorMachine', () => K.importVectorMachine({ nImport: 4 }), binary, {
    skip: { 'R3.stop': greedyImports },
    failure: failureFixture(() => algorithmOf(K.importVectorMachine({ nImport: 4, ...linear }))(hugeBinary)),
  }),
  // the others
  estimatorCase('kernelRidge', () => K.kernelRidge(), regression, {
    skip: { 'R3.stop': directSolve },
    failure: failureFixture(() => algorithmOf(K.kernelRidge(linear))(hugeRegression)),
  }),
  estimatorCase('kernelPlsRegression', () => K.kernelPlsRegression(), regression, { steps: 5, skip: { R3: greedy } }),
  estimatorCase('krls', () => K.krls(), regression, { kind: 'online' }),
  estimatorCase('norma', () => K.norma(), regression, { kind: 'online' }),
  estimatorCase('klms', () => K.klms(), regression, { kind: 'online' }),
  estimatorCase('qklms', () => K.qklms({ quantisation: 0.5 }), regression, { kind: 'online' }),
  estimatorCase('kernelPerceptron', () => K.kernelPerceptron(), binary, { kind: 'online' }),
  estimatorCase('kernelPassiveAggressive', () => K.kernelPassiveAggressive(), binary, { kind: 'online' }),

  // functions that run one of them in a single call
  pathCase('kernelQuantileRegression', (tracer, policy) => K.kernelQuantileRegression(x, y, { tracer, policy })),
  pathCase('tuneKernelRidge', (tracer, policy) => K.tuneKernelRidge(rbfKernel(), x, y, { tracer, policy })),
  pathCase('fitMultipleKernel', (tracer, policy) =>
    K.fitMultipleKernel([linearKernel(), rbfKernel()], x, signs, { method: 'simple', tracer, policy }),
  ),
  pathCase('steinGoodnessOfFit', (tracer, policy) =>
    K.steinGoodnessOfFit(rbfKernel(), (p) => neg(p), x, { nBootstrap: 120, key: key(0), tracer, policy }),
  ),
]

/** Indexed methods of kernel-methods with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
