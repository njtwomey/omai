/**
 * The table of the observability test of linear: one row per algorithm and per estimator, each a small problem that runs in
 * a few milliseconds. The data are built with the tensor library: forty rows of four smooth columns and a target for each kind
 * of model (a regression, two classes, three classes, counts, two responses, outliers, a censored target, a grouped one). Not
 * part of the public API: `lib/linear/observables.test.ts` reads it, with the exemptions beside it.
 */

import { matrixView, targetVector } from '../lib/estimator/validation.ts'
import * as Lin from '../lib/linear/index.ts'
import { key } from '../lib/random/index.ts'
import {
  add,
  arange,
  cos,
  equal,
  greater,
  logicalOr,
  maximum,
  mod,
  mul,
  ones,
  round,
  sin,
  sliceAxis,
  stack,
  sub,
  type TensorLike,
  toFlat,
  type Value,
  where,
} from '../lib/tensor/index.ts'
import {
  bayesianCase,
  contractCase,
  estimatorCase,
  failureFixture,
  type ObservableCase,
  onlineCase,
  pathCase,
  solverCase,
} from '../lib/trace/index.ts'

// The data. Row i of the design has the columns sin(i), cos(2i), sin(5i + 1) and (i mod 7) - 3.
const i = arange(40)
const c0 = sin(i)
const c1 = cos(mul(i, 2))
const c2 = sin(add(mul(i, 5), 1))
const c3 = sub(mod(i, 7), 3)
const wobble = sin(mul(i, 13))
const xs = stack([c0, c1, c2, c3], 1)
const x1 = stack([c0], 1)
const x2 = stack([c0, c3], 1)
const x01 = stack([c0, c1], 1)
const xGroup = stack([add(mod(i, 5), 1), c0, c3], 1)
const yReg = add(add(sub(mul(c0, 3), mul(c3, 2)), 1), mul(sin(mul(i, 11)), 0.1))
const yBin = where01(greater(add(add(c0, mul(c3, 0.5)), mul(wobble, 0.3)), 0))
const latent = add(c0, mul(wobble, 0.3))
const yCls3 = add(where01(greater(latent, 0.4)), where01(greater(latent, -0.4)))
const yCount = add(maximum(round(add(add(1.5, c0), mul(sin(mul(i, 3)), 1.2))), 0), sub(1, where01(equal(mod(i, 3), 0))))
const yMulti = stack([add(c0, mul(sin(i), 0.1)), add(mul(c0, 2), mul(cos(i), 0.1))], 1)
// Two outliers, at rows 7 and 8.
const yOut = add(yReg, mul(where01(logicalOr(equal(i, 7), equal(i, 8))), 40))
const yCensored = maximum(yReg, 0)
const ones40 = toFlat(ones([40]))

function where01(condition: TensorLike): Value {
  return where(condition, 1, 0)
}

const regression = { x: xs, y: yReg }
const binary = { x: xs, y: yBin }
const binaryOne = { x: x1, y: yBin }
const threeClasses = { x: x1, y: yCls3 }
const counts = { x: x1, y: yCount }
const twoResponses = { x: x01, y: yMulti }
const outliers = { x: x1, y: yOut }
const censored = { x: x2, y: yCensored }
const grouped = { x: xGroup, y: yReg }
const regressionOne = { x: x1, y: yReg }
const smallOutliers = { x: sliceAxis(x1, 0, 0, 12), y: sliceAxis(yOut, 0, 0, 12) }
const tasks = Lin.taskData(sliceAxis(x1, 0, 0, 20), sliceAxis(yReg, 0, 0, 20), mod(arange(20), 2))

// Why a method has no stop-test or objective metric: the judgement of the audit, by group of methods.
const resampling = 'a search over random subsets: it ends on its budget of starts, with no first-order stop test'
const greedy = 'a greedy path or subset search: it ends when the path is complete, with no stop test of a fit'
const sequential =
  'a sequential posterior: each observation is one conjugate update, with no objective and no convergence'
const medianSlope = 'the median of the slopes between pairs of points: no objective is minimised and nothing converges'
const plainFit = 'the fit is one call that has no session: the tape is what the tracer it is given receives'
const noStop = (why: string): Record<string, string> => ({ 'R3.stop': why })

/** The cases of linear. */
export const cases: readonly ObservableCase[] = [
  // algorithms: Bayesian linear models
  bayesianCase('ardAlgorithm', () => Lin.ardAlgorithm(Lin.designOf(regression, 'ardAlgorithm')), { steps: 100 }),
  contractCase(
    'bayesian',
    'bayesianOnlineAlgorithm',
    () => Lin.bayesianOnlineAlgorithm(regressionOne, { alpha: 1, beta: 100, intercept: true }),
    Lin.bayesianOnlineContract,
    { steps: 40, skip: { R3: sequential } },
  ),
  bayesianCase(
    'bayesianLinearAlgorithm',
    () =>
      Lin.bayesianLinearAlgorithm(Lin.designOf(regressionOne, 'bayesianLinearAlgorithm'), { alpha: 1, beta: 1 }, [
        ...toFlat(i),
      ]),
    { steps: 50, skip: { 'R3.stop': sequential } },
  ),
  contractCase(
    'bayesian',
    'maximiseEvidenceAlgorithm',
    () =>
      Lin.maximiseEvidenceAlgorithm(Lin.designOf(regressionOne, 'maximiseEvidenceAlgorithm'), { alpha: 1, beta: 1 }),
    Lin.evidenceContract,
    { steps: 100 },
  ),
  // algorithms: penalised, quantile-like and structured regressions
  solverCase(
    'expectileAlgorithm',
    () => Lin.expectileAlgorithm(Lin.expectileProblemOf(regressionOne, { tau: 0.9 }, 'expectileAlgorithm')),
    { steps: 50 },
  ),
  solverCase('glsarAlgorithm', () => Lin.glsarAlgorithm(regressionOne), { steps: 6 }),
  solverCase(
    'groupLassoAlgorithm',
    () =>
      Lin.groupLassoAlgorithm(Lin.designOf(regression, 'groupLassoAlgorithm'), { groups: [0, 0, 1, 1], alpha: 0.05 }),
    { steps: 50 },
  ),
  solverCase(
    'multiTaskLassoAlgorithm',
    () =>
      Lin.multiTaskLassoAlgorithm(Lin.multiTaskDesign({ x: xs, y: yMulti }, 'multiTaskLassoAlgorithm'), {
        alpha: 0.05,
      }),
    { steps: 50 },
  ),
  solverCase('larsAlgorithm', () => Lin.larsAlgorithm(Lin.designOf(regression, 'larsAlgorithm'), { method: 'lasso' }), {
    steps: 20,
    skip: { R3: greedy },
  }),
  solverCase(
    'forwardStagewiseAlgorithm',
    () => Lin.forwardStagewiseAlgorithm(Lin.designOf(regression, 'forwardStagewiseAlgorithm'), { epsilon: 0.1 }),
    { steps: 200 },
  ),
  solverCase(
    'mixedAlgorithm',
    () =>
      Lin.mixedAlgorithm(
        Lin.mixedProblemOf(
          grouped,
          { groupColumn: 0, fitIntercept: true, randomIntercept: true, randomSlopes: [] },
          'mixedAlgorithm',
        ),
      ),
    { steps: 50 },
  ),
  solverCase(
    'multinomialAlgorithm',
    () =>
      Lin.multinomialAlgorithm({
        x: matrixView(x1, 'multinomialAlgorithm'),
        codes: toFlat(yCls3),
        w: ones40,
        nClasses: 3,
      }),
    { steps: 50 },
  ),
  solverCase(
    'ordinalAlgorithm',
    () =>
      Lin.ordinalAlgorithm({
        x: matrixView(x1, 'ordinalAlgorithm'),
        codes: toFlat(yCls3),
        w: ones40,
        nClasses: 3,
      }),
    { steps: 50 },
  ),
  solverCase(
    'sgdAlgorithm',
    () =>
      Lin.sgdAlgorithm(matrixView(x1, 'sgdAlgorithm'), targetVector(yReg, 'sgdAlgorithm', 40), {
        penalty: 'none',
        eta0: 0.05,
        tol: 0,
      }),
    {
      randomSteps: true,
      steps: 100,
      failure: failureFixture(() =>
        Lin.sgdAlgorithm(matrixView(x1, 'sgdAlgorithm'), targetVector(yReg, 'sgdAlgorithm', 40), {
          penalty: 'none',
          eta0: 1e9,
          tol: 0,
        }),
      ),
    },
  ),
  solverCase(
    'irlsAlgorithm',
    () => {
      const { family, link } = Lin.familyOf({ family: 'binomial', power: 1.5, nbAlpha: 1 })
      return Lin.irlsAlgorithm({
        design: Lin.designOf(binary, 'irlsAlgorithm'),
        family,
        link,
        alpha: 0.01,
        l1Ratio: 0,
        fitIntercept: true,
      })
    },
    { steps: 30 },
  ),
  solverCase('subsetAlgorithm', () => Lin.subsetAlgorithm(regression, { method: 'forward', criterion: 'bic' }), {
    steps: 10,
    skip: { R3: greedy },
  }),
  solverCase('surAlgorithm', () => Lin.surAlgorithm({ x: x01, y: yMulti }, { equations: [[0], [1]] }), { steps: 4 }),
  solverCase('tobitAlgorithm', () => Lin.tobitAlgorithm(Lin.tobitProblemOf(censored, { lower: 0 }, 'tobitAlgorithm')), {
    steps: 100,
  }),
  solverCase(
    'countModelAlgorithm',
    () => Lin.countModelAlgorithm(Lin.countProblemOf(counts, 'constant', 'countModelAlgorithm')),
    { steps: 100 },
  ),
  // algorithms: robust regressions
  solverCase('lmsAlgorithm', () => Lin.lmsAlgorithm(Lin.designOf(outliers, 'lmsAlgorithm'), { starts: 40 }, key(0)), {
    steps: 10,
    skip: { R3: resampling },
  }),
  solverCase('ltsAlgorithm', () => Lin.ltsAlgorithm(Lin.designOf(outliers, 'ltsAlgorithm'), { starts: 20 }, key(0)), {
    steps: 30,
    skip: noStop(resampling),
  }),
  solverCase('sAlgorithm', () => Lin.sAlgorithm(Lin.designOf(outliers, 'sAlgorithm'), { starts: 30 }, key(0)), {
    steps: 80,
    skip: noStop(resampling),
  }),
  solverCase('mmAlgorithm', () => Lin.mmAlgorithm(Lin.designOf(outliers, 'mmAlgorithm'), { starts: 30 }, key(0)), {
    steps: 200,
  }),
  solverCase(
    'robustLinearAlgorithm',
    () => Lin.robustLinearAlgorithm(Lin.designOf(outliers, 'robustLinearAlgorithm'), { norm: 'tukey' }),
    { steps: 100 },
  ),
  solverCase(
    'theilSenAlgorithm',
    () => Lin.theilSenAlgorithm(Lin.designOf(smallOutliers, 'theilSenAlgorithm'), {}, key(0)),
    { steps: 300, skip: { R3: medianSlope } },
  ),
  solverCase('huberAlgorithm', () => Lin.huberAlgorithm(Lin.designOf(outliers, 'huberAlgorithm'), { alpha: 0 }), {
    steps: 500,
  }),
  // algorithms: online learners
  onlineCase(
    'perceptronAlgorithm',
    () =>
      Lin.perceptronAlgorithm(
        binaryOne,
        { variant: 'plain', maxEpochs: 10, shuffle: false, fitIntercept: true },
        key(0),
      ),
    { steps: 400 },
  ),
  onlineCase(
    'kernelPerceptronAlgorithm',
    () =>
      Lin.kernelPerceptronAlgorithm(
        { x: x2, y: yBin },
        { kernel: 'rbf', kernelOptions: { gamma: 2 }, maxEpochs: 10, shuffle: false },
        key(0),
      ),
    { steps: 400 },
  ),
  onlineCase(
    'passiveAggressiveAlgorithm',
    () =>
      Lin.passiveAggressiveAlgorithm(
        binaryOne,
        { variant: 'pa1', c: 1, epsilon: 0.1, maxEpochs: 5, shuffle: false, fitIntercept: true },
        key(0),
      ),
    { steps: 200 },
  ),
  // estimators on the iterative base: a session of the fit
  estimatorCase('ardRegression', () => Lin.ardRegression(), regression, { kind: 'bayesian', steps: 200 }),
  estimatorCase('expectileRegressor', () => Lin.expectileRegressor({ tau: 0.9 }), regressionOne, { steps: 100 }),
  estimatorCase('glsar', () => Lin.glsar({ order: 1, maxIter: 6 }), regressionOne, { steps: 100 }),
  estimatorCase('heteroscedasticRegressor', () => Lin.heteroscedasticRegressor({ method: 'fgls' }), regressionOne, {
    steps: 100,
  }),
  estimatorCase('groupLasso', () => Lin.groupLasso({ groups: [0, 0, 1, 1], alpha: 0.05 }), regression, { steps: 100 }),
  estimatorCase('multiTaskLasso', () => Lin.multiTaskLasso({ alpha: 0.05 }), { x: xs, y: yMulti }, { steps: 100 }),
  estimatorCase('lars', () => Lin.lars({ method: 'lasso' }), regression, { steps: 100, skip: { R3: greedy } }),
  estimatorCase('forwardStagewise', () => Lin.forwardStagewise({ epsilon: 0.1 }), regression, { steps: 200 }),
  estimatorCase('lassoLarsIC', () => Lin.lassoLarsIC({ criterion: 'bic' }), regression, {
    steps: 100,
    skip: { R3: greedy },
  }),
  estimatorCase('leastMedianOfSquares', () => Lin.leastMedianOfSquares({ starts: 40 }), outliers, {
    randomSteps: true,
    steps: 100,
    skip: { R3: resampling },
  }),
  estimatorCase('leastTrimmedSquares', () => Lin.leastTrimmedSquares({ starts: 20 }), outliers, {
    startOnly: true,
    steps: 100,
    skip: noStop(resampling),
  }),
  estimatorCase('mixedModel', () => Lin.mixedModel(), grouped, { steps: 100 }),
  estimatorCase('mmEstimator', () => Lin.mmEstimator({ starts: 30 }), outliers, { startOnly: true, steps: 300 }),
  estimatorCase('sEstimator', () => Lin.sEstimator({ starts: 30 }), outliers, {
    startOnly: true,
    steps: 100,
    skip: noStop(resampling),
  }),
  estimatorCase('multiTaskRidge', () => Lin.multiTaskRidge({ lambdaTask: 1e-3, lambdaShared: 1e-3 }), tasks, {
    steps: 100,
  }),
  estimatorCase('multinomial', () => Lin.multinomial(), threeClasses, { steps: 100 }),
  estimatorCase(
    'kernelPerceptron',
    () => Lin.kernelPerceptron({ kernelOptions: { gamma: 2 }, maxEpochs: 5 }),
    {
      x: x2,
      y: yBin,
    },
    { kind: 'online', steps: 400 },
  ),
  estimatorCase('passiveAggressive', () => Lin.passiveAggressive({ variant: 'pa2', c: 0.5 }), binaryOne, {
    kind: 'online',
    steps: 400,
  }),
  estimatorCase(
    'passiveAggressiveRegressor',
    () => Lin.passiveAggressiveRegressor({ epsilon: 0.01, maxEpochs: 5 }),
    regressionOne,
    { kind: 'online', steps: 400 },
  ),
  estimatorCase('perceptron', () => Lin.perceptron({ variant: 'averaged' }), binaryOne, { kind: 'online', steps: 400 }),
  estimatorCase('ordinal', () => Lin.ordinal(), threeClasses, { steps: 100 }),
  estimatorCase('ransacRegressor', () => Lin.ransacRegressor({ residualThreshold: 0.5 }), outliers, {
    randomSteps: true,
    steps: 100,
    skip: noStop(resampling),
  }),
  estimatorCase('robustLinearModel', () => Lin.robustLinearModel({ norm: 'tukey' }), outliers, { steps: 100 }),
  estimatorCase('huber', () => Lin.huber({ alpha: 0 }), outliers, { steps: 500 }),
  estimatorCase('theilSen', () => Lin.theilSen(), smallOutliers, { steps: 300, skip: { R3: medianSlope } }),
  estimatorCase(
    'sgdRegressor',
    () => Lin.sgdRegressor({ penalty: 'none', eta0: 0.05, tol: 0, epochs: 50 }),
    regressionOne,
    { randomSteps: true, steps: 100 },
  ),
  estimatorCase('subsetRegression', () => Lin.subsetRegression({ method: 'forward', criterion: 'bic' }), regression, {
    steps: 100,
    skip: { R3: greedy },
  }),
  estimatorCase('sur', () => Lin.sur({ equations: [[0], [1]] }), twoResponses, { steps: 100 }),
  estimatorCase('tobit', () => Lin.tobit({ lower: 0 }), censored, { steps: 100 }),
  estimatorCase('hurdle', () => Lin.hurdle(), counts, { steps: 100 }),
  estimatorCase('zeroInflated', () => Lin.zeroInflated(), counts, { steps: 100 }),
  estimatorCase('bayesianOnlineLinear', () => Lin.bayesianOnlineLinear, regressionOne, {
    kind: 'bayesian',
    steps: 100,
    skip: { R3: sequential },
  }),
  // estimators with only a fit: the tape of the fit under the tracer it is given
  estimatorCase('adaptiveLasso', () => Lin.adaptiveLasso({ alpha: 0.05 }), regression, { plain: plainFit }),
  estimatorCase('relaxedLasso', () => Lin.relaxedLasso({ alpha: 0.05, phi: 0 }), regression, { plain: plainFit }),
  estimatorCase('bayesianLogistic', () => Lin.bayesianLogistic({ priorVariance: 4 }), binaryOne, {
    kind: 'bayesian',
    plain: plainFit,
  }),
  estimatorCase('deming', () => Lin.deming({ delta: 1 }), regressionOne, { plain: plainFit }),
  estimatorCase('totalLeastSquares', () => Lin.totalLeastSquares(), regressionOne, { plain: plainFit }),
  estimatorCase('gls', () => Lin.gls({ sigma: Lin.ar1Covariance(40, 0.5) }), regressionOne, { plain: plainFit }),
  estimatorCase('negativeBinomialRegression', () => Lin.negativeBinomialRegression(), counts, { plain: plainFit }),
  estimatorCase('quantileRegressor', () => Lin.quantileRegressor({ quantile: 0.5 }), outliers, { plain: plainFit }),
  // linearModel: one row for each of the solvers and families a hyperparameter can choose
  estimatorCase('linearModel:ols', () => Lin.linearModel({ family: 'gaussian' }), regression, { plain: plainFit }),
  estimatorCase(
    'linearModel:ridge',
    () => Lin.linearModel({ family: 'gaussian', alpha: 0.1, l1Ratio: 0 }),
    regression,
    {
      plain: plainFit,
    },
  ),
  estimatorCase(
    'linearModel:lasso',
    () => Lin.linearModel({ family: 'gaussian', alpha: 0.05, l1Ratio: 1 }),
    regression,
    {
      plain: plainFit,
    },
  ),
  estimatorCase(
    'linearModel:elasticNet',
    () => Lin.linearModel({ family: 'gaussian', alpha: 0.05, l1Ratio: 0.5 }),
    regression,
    { plain: plainFit },
  ),
  estimatorCase('linearModel:logistic', () => Lin.linearModel({ family: 'binomial', alpha: 0.01 }), binary, {
    plain: plainFit,
  }),
  estimatorCase(
    'linearModel:logistic-lbfgs',
    () => Lin.linearModel({ family: 'binomial', alpha: 0.01, solver: { kind: 'lbfgs' } }),
    binary,
    { plain: plainFit },
  ),
  estimatorCase(
    'linearModel:logistic-newton',
    () => Lin.linearModel({ family: 'binomial', alpha: 0.01, solver: { kind: 'newton' } }),
    binary,
    { plain: plainFit },
  ),
  estimatorCase(
    'linearModel:logistic-gradient',
    () => Lin.linearModel({ family: 'binomial', alpha: 0.01, solver: { kind: 'gradient' }, maxIter: 50 }),
    binary,
    { plain: plainFit },
  ),
  estimatorCase('linearModel:poisson', () => Lin.linearModel({ family: 'poisson', alpha: 0.01 }), counts, {
    plain: plainFit,
  }),
  // paths: functions that return a grid of fits
  pathCase('glmPath', (tracer, policy) => Lin.glmPath(regression, { family: 'gaussian', nAlphas: 8, tracer, policy })),
  pathCase('cvGlmPath', (tracer, policy) =>
    Lin.cvGlmPath(regression, { family: 'gaussian', nAlphas: 8, folds: 3, tracer, policy }),
  ),
  pathCase('larsPath', (tracer, policy) => Lin.larsPath(regression, { method: 'lasso', tracer, policy })),
]

/** The indexed algorithms and estimators with no case, each with why. */
export const notCovered: Readonly<Record<string, string>> = {}
