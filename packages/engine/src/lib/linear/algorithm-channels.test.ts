import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { matrixView, targetVector } from '../learn/validation.ts'
import { key } from '../random/index.ts'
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
} from '../tensor/index.ts'
import { ardChannels } from './ard.ts'
import { bayesianLinearChannels, maximiseEvidenceChannels } from './bayesian.ts'
import { BAYESIAN_ONLINE_FIT } from './channels.ts'
import { expectileChannels } from './expectile.ts'
import { glsarChannels } from './gls.ts'
import { groupLassoChannels, multiTaskLassoChannels } from './group-lasso.ts'
import * as Lin from './index.ts'
import { larsChannels } from './lars.ts'
import { lmsChannels } from './lms.ts'
import { ltsChannels } from './lts.ts'
import { mixedChannels } from './mixed.ts'
import { mmChannels, sChannels } from './mm.ts'
import { multinomialChannels } from './multinomial.ts'
import { kernelPerceptronChannels, passiveAggressiveChannels, perceptronChannels } from './online.ts'
import { ordinalChannels } from './ordinal.ts'
import { huberChannels, theilSenChannels } from './robust.ts'
import { robustLinearChannels } from './robust-m.ts'
import { sgdChannels } from './sgd.ts'
import { irlsChannels } from './solvers.ts'
import { forwardStagewiseChannels } from './stagewise.ts'
import { subsetChannels } from './subset.ts'
import { surChannels } from './sur.ts'
import { tobitChannels } from './tobit.ts'
import { countModelChannels } from './zero-inflated.ts'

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
const yOut = add(yReg, mul(where01(logicalOr(equal(i, 7), equal(i, 8))), 40))
const yCensored = maximum(yReg, 0)
const ones40 = toFlat(ones([40]))
function where01(condition: TensorLike): Value {
  return where(condition, 1, 0)
}
const regression = { x: xs, y: yReg }
const binary = { x: xs, y: yBin }
const binaryOne = { x: x1, y: yBin }
const counts = { x: x1, y: yCount }
const outliers = { x: x1, y: yOut }
const censored = { x: x2, y: yCensored }
const grouped = { x: xGroup, y: yReg }
const regressionOne = { x: x1, y: yReg }
const smallOutliers = { x: sliceAxis(x1, 0, 0, 12), y: sliceAxis(yOut, 0, 0, 12) }

describeAlgorithmChannels([
  algorithmRow(() => Lin.ardAlgorithm(Lin.designOf(regression, 'ardAlgorithm')), ardChannels, 60),
  algorithmRow(
    () => Lin.bayesianOnlineAlgorithm(regressionOne, { alpha: 1, beta: 100, intercept: true }),
    BAYESIAN_ONLINE_FIT,
    40,
  ),
  algorithmRow(
    () =>
      Lin.bayesianLinearAlgorithm(Lin.designOf(regressionOne, 'bayesianLinearAlgorithm'), { alpha: 1, beta: 1 }, [
        ...toFlat(i),
      ]),
    bayesianLinearChannels,
    50,
  ),
  algorithmRow(
    () =>
      Lin.maximiseEvidenceAlgorithm(Lin.designOf(regressionOne, 'maximiseEvidenceAlgorithm'), { alpha: 1, beta: 1 }),
    maximiseEvidenceChannels,
    60,
  ),
  algorithmRow(
    () => Lin.expectileAlgorithm(Lin.expectileProblemOf(regressionOne, { tau: 0.9 }, 'expectileAlgorithm')),
    expectileChannels,
    50,
  ),
  algorithmRow(() => Lin.glsarAlgorithm(regressionOne), glsarChannels, 6),
  algorithmRow(
    () =>
      Lin.groupLassoAlgorithm(Lin.designOf(regression, 'groupLassoAlgorithm'), { groups: [0, 0, 1, 1], alpha: 0.05 }),
    groupLassoChannels,
    50,
  ),
  algorithmRow(
    () =>
      Lin.multiTaskLassoAlgorithm(Lin.multiTaskDesign({ x: xs, y: yMulti }, 'multiTaskLassoAlgorithm'), {
        alpha: 0.05,
      }),
    multiTaskLassoChannels,
    50,
  ),
  algorithmRow(
    () => Lin.larsAlgorithm(Lin.designOf(regression, 'larsAlgorithm'), { method: 'lasso' }),
    larsChannels,
    20,
  ),
  algorithmRow(
    () => Lin.forwardStagewiseAlgorithm(Lin.designOf(regression, 'forwardStagewiseAlgorithm'), { epsilon: 0.1 }),
    forwardStagewiseChannels,
    20,
  ),
  algorithmRow(() => Lin.lmsAlgorithm(Lin.designOf(outliers, 'lmsAlgorithm'), { starts: 40 }, key(0)), lmsChannels, 10),
  algorithmRow(() => Lin.ltsAlgorithm(Lin.designOf(outliers, 'ltsAlgorithm'), { starts: 20 }, key(0)), ltsChannels, 30),
  algorithmRow(
    () =>
      Lin.mixedAlgorithm(
        Lin.mixedProblemOf(
          grouped,
          { groupColumn: 0, fitIntercept: true, randomIntercept: true, randomSlopes: [] },
          'mixedAlgorithm',
        ),
      ),
    mixedChannels,
    50,
  ),
  algorithmRow(() => Lin.sAlgorithm(Lin.designOf(outliers, 'sAlgorithm'), { starts: 30 }, key(0)), sChannels, 60),
  algorithmRow(() => Lin.mmAlgorithm(Lin.designOf(outliers, 'mmAlgorithm'), { starts: 30 }, key(0)), mmChannels, 60),
  algorithmRow(
    () =>
      Lin.multinomialAlgorithm({
        x: matrixView(x1, 'multinomialAlgorithm'),
        codes: toFlat(yCls3),
        w: ones40,
        nClasses: 3,
      }),
    multinomialChannels,
    50,
  ),
  algorithmRow(
    () =>
      Lin.perceptronAlgorithm(
        binaryOne,
        { variant: 'plain', maxEpochs: 10, shuffle: false, fitIntercept: true },
        key(0),
      ),
    perceptronChannels,
    60,
  ),
  algorithmRow(
    () =>
      Lin.kernelPerceptronAlgorithm(
        { x: x2, y: yBin },
        { kernel: 'rbf', kernelOptions: { gamma: 2 }, maxEpochs: 10, shuffle: false },
        key(0),
      ),
    kernelPerceptronChannels,
    60,
  ),
  algorithmRow(
    () =>
      Lin.passiveAggressiveAlgorithm(
        binaryOne,
        { variant: 'pa1', c: 1, epsilon: 0.1, maxEpochs: 5, shuffle: false, fitIntercept: true },
        key(0),
      ),
    passiveAggressiveChannels,
    60,
  ),
  algorithmRow(
    () =>
      Lin.ordinalAlgorithm({
        x: matrixView(x1, 'ordinalAlgorithm'),
        codes: toFlat(yCls3),
        w: ones40,
        nClasses: 3,
      }),
    ordinalChannels,
    50,
  ),
  algorithmRow(
    () => Lin.robustLinearAlgorithm(Lin.designOf(outliers, 'robustLinearAlgorithm'), { norm: 'tukey' }),
    robustLinearChannels,
    60,
  ),
  algorithmRow(
    () => Lin.theilSenAlgorithm(Lin.designOf(smallOutliers, 'theilSenAlgorithm'), {}, key(0)),
    theilSenChannels,
    60,
  ),
  algorithmRow(() => Lin.huberAlgorithm(Lin.designOf(outliers, 'huberAlgorithm'), { alpha: 0 }), huberChannels, 60),
  algorithmRow(
    () =>
      Lin.sgdAlgorithm(matrixView(x1, 'sgdAlgorithm'), targetVector(yReg, 'sgdAlgorithm', 40), {
        penalty: 'none',
        eta0: 0.05,
        tol: 0,
      }),
    sgdChannels,
    60,
  ),
  algorithmRow(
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
    irlsChannels,
    30,
  ),
  algorithmRow(() => Lin.subsetAlgorithm(regression, { method: 'forward', criterion: 'bic' }), subsetChannels, 10),
  algorithmRow(() => Lin.surAlgorithm({ x: x01, y: yMulti }, { equations: [[0], [1]] }), surChannels, 4),
  algorithmRow(
    () => Lin.tobitAlgorithm(Lin.tobitProblemOf(censored, { lower: 0 }, 'tobitAlgorithm')),
    tobitChannels,
    60,
  ),
  algorithmRow(
    () => Lin.countModelAlgorithm(Lin.countProblemOf(counts, 'constant', 'countModelAlgorithm')),
    countModelChannels,
    60,
  ),
])
