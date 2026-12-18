/**
 * The table of the observability test of svm: one row per indexed estimator, one more for each family of solver it takes
 * through its `solver` slot. The data are twelve rows of two features; the failures are features so large that the kernel,
 * or a squared norm of a row, leaves the finite numbers. Not part of the public API: `lib/svm/observables.test.ts` reads it,
 * with the exemptions beside it.
 */

import { bagData } from '../lib/learn/index.ts'
import { smoothSolverConfig } from '../lib/optim/index.ts'
import { key } from '../lib/random/index.ts'
import { defaults } from '../lib/space/index.ts'
import * as S from '../lib/svm/index.ts'
import { add, arange, cos, greater, mul, sin, stack, where } from '../lib/tensor/index.ts'
import { type Algorithm, estimatorCase, failureFixture, type ObservableCase } from '../lib/trace/index.ts'

const i = arange(12)
const x = stack([sin(mul(i, 1.3)), cos(mul(i, 0.7))], 1)
const y = add(sin(mul(i, 1.3)), mul(cos(mul(i, 0.7)), 0.5))
const labels = where(greater(y, 0), 1, 0)
const regression = { x, y }
const binary = { x, y: labels }
const unlabelled = { x }
// Features so large that a linear kernel between two rows overflows.
const hugeX = mul(x, 1e200)
const hugeRegression = { x: hugeX, y }
const hugeBinary = { x: hugeX, y: labels }
const hugeUnlabelled = { x: hugeX }

const linear = { kernel: 'linear', gamma: 1 } as const
const lbfgs = () => smoothSolverConfig({ kind: 'lbfgs' })

/**
 * The algorithm of an estimator's method on a dataset, what a failure fixture runs: at the method's own defaults, with
 * `over` for the knobs a variant sets (a method's defaults do not take the solver from the estimator).
 */
const algorithmOf = <Data, St, C extends Record<string, unknown>, P extends string>(
  estimator: {
    method(data: Data): {
      readonly config: Parameters<typeof defaults>[0]
      make(config: C, k: ReturnType<typeof key>): Algorithm<St, P>
    }
  },
  data: Data,
  over: Record<string, unknown> = {},
): Algorithm<St, P> => {
  const method = estimator.method(data)
  return method.make({ ...(defaults(method.config) as C), ...over }, key(0))
}

// Three bags of four rows, with the share of class 1 in each.
const bagsOf = (data: { readonly x: typeof x }) =>
  bagData(data.x, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], {
    proportions: [
      [0.75, 0.25],
      [0.5, 0.5],
      [0.25, 0.75],
    ],
  })

/** The cases of svm. */
export const cases: readonly ObservableCase[] = [
  estimatorCase('svc', () => S.svc, binary, {
    failure: failureFixture(() => algorithmOf(S.svc.with(linear), hugeBinary)),
  }),
  estimatorCase('svc:probability', () => S.svc.with({ probability: true }), binary),
  estimatorCase('svc:lbfgs', () => S.svc.with({ loss: 'squaredHinge', solver: lbfgs() }), binary, {
    failure: failureFixture(() =>
      algorithmOf(S.svc.with({ ...linear, loss: 'squaredHinge' }), hugeBinary, { solver: lbfgs() }),
    ),
  }),
  estimatorCase('nuSvc', () => S.nuSvc, binary),
  estimatorCase('invCal', () => S.invCal, bagsOf({ x }), {
    failure: failureFixture(() => algorithmOf(S.invCal.with(linear), bagsOf({ x: hugeX }))),
  }),
  estimatorCase('svr', () => S.svr, regression, {
    failure: failureFixture(() => algorithmOf(S.svr.with(linear), hugeRegression)),
  }),
  estimatorCase('svr:lbfgs', () => S.svr.with({ loss: 'squaredEpsilonInsensitive', solver: lbfgs() }), regression),
  estimatorCase('nuSvr', () => S.nuSvr, regression),
  estimatorCase('oneClassSvm', () => S.oneClassSvm, unlabelled, {
    failure: failureFixture(() => algorithmOf(S.oneClassSvm.with(linear), hugeUnlabelled)),
  }),
  estimatorCase('svdd', () => S.svdd, unlabelled),
  estimatorCase('svdd:lbfgs', () => S.svdd.with({ loss: 'squaredSlack', solver: lbfgs() }), unlabelled),
  estimatorCase('linearSvc', () => S.linearSvc, binary, {
    randomSteps: true,
    failure: failureFixture(() => algorithmOf(S.linearSvc, hugeBinary)),
  }),
  estimatorCase('linearSvc:owlqn', () => S.linearSvc.with({ penalty: 'l1' }), binary),
  estimatorCase('linearSvc:lbfgs', () => S.linearSvc.with({ solver: lbfgs() }), binary, {
    failure: failureFixture(() => algorithmOf(S.linearSvc, hugeBinary, { solver: lbfgs() })),
  }),
  estimatorCase('linearSvr', () => S.linearSvr, regression, {
    randomSteps: true,
    failure: failureFixture(() => algorithmOf(S.linearSvr, hugeRegression)),
  }),
  estimatorCase(
    'linearSvr:lbfgs',
    () => S.linearSvr.with({ loss: 'squaredEpsilonInsensitive', solver: lbfgs() }),
    regression,
  ),
]

/** Indexed methods of svm with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
