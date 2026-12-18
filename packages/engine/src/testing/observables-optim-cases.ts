/**
 * The table of the observability test of optim: one row per method, each a small problem that runs in a few
 * milliseconds, built with the tensor library. The rows are ordered as the folder is (smooth and quasi-Newton, derivative-free,
 * constrained, least squares, first-order and stochastic, sparse, programs, assignment and transport, online, scalar and line search,
 * the logged solvers). Not part of the public API: `lib/optim/observables.test.ts` reads it, with the exemptions beside it.
 */

import * as O from '../lib/optim/index.ts'
import { dict } from '../lib/space/index.ts'
import { abs, add, mul, outer, square, stack, sub, sum, tensor, toFlat, type Value } from '../lib/tensor/index.ts'
import {
  contractCase,
  defineMethod,
  failureFixture,
  methodCase,
  type ObservableCase,
  onlineCase,
  solverCase,
} from '../lib/trace/index.ts'

// Problems. A bowl with its minimum at (2/3, 2/3), the same seen from afar (the absolute value, which has no gradient to
// speak of at the minimum), a residual with its root at 3 and two residuals, and a start that is far from all of them.
const bowl = (x: Value): Value => add(sum(square(sub(x, 1))), mul(sum(square(x)), 0.5))
const bowlOne = (x: Value): Value => sum(square(sub(x, 1)))
const kinked = (x: Value): Value => sum(abs(sub(x, 1)))
const toward3 = (p: Value): Value => sub(p, 3)
const twoResiduals = (p: Value): Value => stack([sub(p, 1), mul(p, 0.5)]) as Value
const x0 = tensor([3, -3])
const box = [
  [-5, 5],
  [-5, 5],
] as const
// An objective that is NaN everywhere: a method that meets it must say so (the failure fixtures).
const notANumber = (x: Value): Value => mul(sum(x), Number.NaN)

// Problems of the programming solvers.
const lp = O.standardForm({
  c: [-1, -2],
  aUb: [
    [1, 1],
    [1, 3],
  ],
  bUb: [4, 6],
})
// x1 + x2 >= 1: the slack basis is infeasible, so the simplex method runs its first phase.
const twoPhaseLp = O.standardForm({
  c: [-1, -2],
  aUb: [
    [-1, -1],
    [1, 3],
  ],
  bUb: [-1, 6],
})
const infeasibleLp = O.standardForm({
  c: [1, 1],
  aUb: [
    [1, 1],
    [-1, -1],
  ],
  bUb: [1, -3],
})
const qp = O.qpArrays({
  P: [
    [2, 0],
    [0, 2],
  ],
  q: [-2, -5],
  G: [
    [1, 2],
    [-1, 2],
    [-1, -2],
  ],
  h: [6, 2, 2],
  lb: [0, 0],
})
const qp1 = O.qpArrays({ P: [[2]], q: [-4], ub: [1] })
// Four points, two classes, and the Gram matrix of a kernel that mixes them a little (for the SMO solvers).
const labels = tensor([1, 1, -1, -1])
const gram = tensor([
  [1, 0.5, 0.1, 0],
  [0.5, 1, 0, 0.1],
  [0.1, 0, 1, 0.5],
  [0, 0.1, 0.5, 1],
])
const signedGram = mul(gram, outer(labels, labels))
const identity2 = tensor([
  [1, 0],
  [0, 1],
])
const distances = tensor([
  [0, 1],
  [1, 0],
])
const half = tensor([0.5, 0.5])
const finiteSum = {
  n: 2,
  term: (x: unknown, i: number): Value => square(sub(x as Value, i)),
}

// Why a method has no stop-test or objective metric: the judgement of the audit, by group of methods.
const noGradient =
  'derivative-free: it has no gradient; its stop test is the size or spread of its search, not a first-order measure'
const searchOnly = 'a stochastic global search: it ends on a budget or a stall, with no first-order stop test'
const exhaustive = 'combinatorial: there is no iterate to be stationary at; it ends when the search is exhausted'
const interval = 'a one-dimensional bracket: it stops on the width of the interval, not on a gradient'
const pursuit =
  'a greedy pursuit: it adds one atom at a time until a budget or a residual; it has no objective and no gradient'
const lineSearch =
  'a line search stops on the Armijo or Wolfe conditions at its trial step, not on a stationarity measure'
const transport =
  'a transport plan or barycentre: its figure of merit is a marginal error, not an objective at an iterate'
const noObjective = (why: string): Record<string, string> => ({ 'R3.objective': why })
const noStop = (why: string): Record<string, string> => ({ 'R3.stop': why })
const neither = (why: string): Record<string, string> => ({ R3: why })

/** The cases of optim. */
export const cases: readonly ObservableCase[] = [
  // smooth and quasi-Newton
  solverCase('gradientDescentAlgorithm', () => O.gradientDescentAlgorithm(bowl, x0), {
    steps: 60,
    failure: failureFixture(() => O.gradientDescentAlgorithm(notANumber, x0)),
  }),
  solverCase('conjugateGradientAlgorithm', () => O.conjugateGradientAlgorithm(bowl, x0), {
    steps: 60,
    failure: failureFixture(() => O.conjugateGradientAlgorithm(notANumber, x0)),
  }),
  solverCase('coordinateDescentAlgorithm', () => O.coordinateDescentAlgorithm(bowl, x0), {
    steps: 60,
    failure: failureFixture(() => O.coordinateDescentAlgorithm(notANumber, x0)),
  }),
  solverCase('newtonAlgorithm', () => O.newtonAlgorithm(bowl, x0), {
    steps: 60,
    failure: failureFixture(() => O.newtonAlgorithm(notANumber, x0)),
  }),
  solverCase('newtonCgAlgorithm', () => O.newtonCgAlgorithm(bowl, x0), {
    steps: 60,
    failure: failureFixture(() => O.newtonCgAlgorithm(notANumber, x0)),
  }),
  solverCase('bfgsAlgorithm', () => O.bfgsAlgorithm(bowl, x0), {
    steps: 60,
    failure: failureFixture(() => O.bfgsAlgorithm(notANumber, x0)),
  }),
  solverCase('lbfgsAlgorithm', () => O.lbfgsAlgorithm(bowl, x0), {
    steps: 60,
    failure: failureFixture(() => O.lbfgsAlgorithm(notANumber, x0)),
  }),
  solverCase('lbfgsFlatAlgorithm', () => O.lbfgsFlatAlgorithm(O.flatObjective(bowl, x0)), { steps: 60 }),
  solverCase('lbfgsbAlgorithm', () => O.lbfgsbAlgorithm(bowl, x0, { bounds: { lower: 0.5 } }), {
    steps: 60,
    failure: failureFixture(() => O.lbfgsbAlgorithm(notANumber, x0, { bounds: { lower: 0.5 } })),
  }),
  solverCase('owlqnAlgorithm', () => O.owlqnAlgorithm(bowl, x0, { l1: 0.1 }), {
    steps: 60,
    failure: failureFixture(() => O.owlqnAlgorithm(notANumber, x0, { l1: 0.1 })),
  }),
  solverCase('trustRegionAlgorithm', () => O.trustRegionAlgorithm(bowl, x0, O.exactHessian()), {
    steps: 60,
    failure: failureFixture(() => O.trustRegionAlgorithm(notANumber, x0, O.exactHessian())),
  }),
  solverCase('trustRegionOn', () => O.trustRegionOn(O.flatObjective(bowl, x0), O.exactHessian()), { steps: 60 }),
  solverCase('projectedGradientAlgorithm', () => O.projectedGradientAlgorithm(bowl, x0, { bounds: { lower: 0.5 } }), {
    steps: 60,
    failure: failureFixture(() => O.projectedGradientAlgorithm(notANumber, x0, { bounds: { lower: 0.5 } })),
  }),
  solverCase('subgradientAlgorithm', () => O.subgradientAlgorithm(kinked, x0), { steps: 60 }),
  solverCase(
    'mirrorDescentAlgorithm',
    () => O.mirrorDescentAlgorithm((x: Value) => sum(square(x)), tensor([0.5, 0.5])),
    {
      steps: 60,
    },
  ),
  solverCase('dualAscentAlgorithm', () => O.dualAscentAlgorithm((x: Value) => sum(square(x)), [[1, 1]], [1], [0, 0]), {
    steps: 60,
  }),
  solverCase(
    'frankWolfeAlgorithm',
    () => O.frankWolfeAlgorithm((x: Value) => sum(square(x)), tensor([1, 0]), O.simplexLmo()),
    {
      steps: 60,
    },
  ),
  // derivative-free and global
  solverCase('nelderMeadAlgorithm', () => O.nelderMeadAlgorithm(bowlOne, x0), {
    steps: 80,
    skip: noStop(noGradient),
    failure: failureFixture(() => O.nelderMeadAlgorithm(notANumber, x0)),
  }),
  solverCase('powellAlgorithm', () => O.powellAlgorithm(bowlOne, x0), {
    steps: 40,
    skip: noStop(noGradient),
    failure: failureFixture(() => O.powellAlgorithm(notANumber, x0)),
  }),
  solverCase('cobylaAlgorithm', () => O.cobylaAlgorithm(bowlOne, x0), { steps: 80, skip: noStop(noGradient) }),
  solverCase('slsqpAlgorithm', () => O.slsqpAlgorithm(bowlOne, x0), { steps: 40 }),
  solverCase('hookeJeevesAlgorithm', () => O.hookeJeevesAlgorithm(bowlOne, x0), {
    steps: 80,
    skip: noStop(noGradient),
  }),
  solverCase('compassSearchAlgorithm', () => O.compassSearchAlgorithm(bowlOne, x0), {
    steps: 80,
    skip: noStop(noGradient),
  }),
  solverCase('cmaesAlgorithm', () => O.cmaesAlgorithm(bowlOne, x0), {
    randomSteps: true,
    steps: 40,
    skip: noStop(searchOnly),
  }),
  solverCase(
    'differentialEvolutionAlgorithm',
    () => O.differentialEvolutionAlgorithm(bowlOne, tensor([0, 0]), { bounds: box }),
    { randomSteps: true, steps: 30, skip: noStop(searchOnly) },
  ),
  solverCase('dualAnnealingAlgorithm', () => O.dualAnnealingAlgorithm(bowlOne, tensor([1, 2]), { bounds: box }), {
    randomSteps: true,
    steps: 30,
    skip: noStop(searchOnly),
  }),
  solverCase('particleSwarmAlgorithm', () => O.particleSwarmAlgorithm(bowlOne, tensor([0, 0]), { bounds: box }), {
    randomSteps: true,
    steps: 30,
    skip: noStop(searchOnly),
  }),
  solverCase('simulatedAnnealingAlgorithm', () => O.simulatedAnnealingAlgorithm(bowlOne, x0), {
    randomSteps: true,
    steps: 60,
    skip: noStop(searchOnly),
  }),
  solverCase('basinHoppingAlgorithm', () => O.basinHoppingAlgorithm(bowlOne, x0), {
    steps: 10,
    skip: noStop(searchOnly),
  }),
  // constrained: the penalty, the barrier and the augmented Lagrangian
  solverCase(
    'penaltyMethodAlgorithm',
    () =>
      O.penaltyMethodAlgorithm((x: Value) => sum(square(x)), tensor([1, 1]), {
        constraints: [{ type: 'eq', fun: (x: Value) => sub(sum(x), 1) }],
      }),
    { steps: 30 },
  ),
  solverCase(
    'barrierMethodAlgorithm',
    () =>
      O.barrierMethodAlgorithm((x: Value) => sum(square(x)), tensor([2]), {
        constraints: [{ type: 'ineq', fun: (x: Value) => sub(x, 1) }],
      }),
    { steps: 30 },
  ),
  solverCase(
    'augmentedLagrangianAlgorithm',
    () =>
      O.augmentedLagrangianAlgorithm((x: Value) => sum(square(x)), tensor([1, 1]), {
        constraints: [{ type: 'eq', fun: (x: Value) => sub(sum(x), 1) }],
      }),
    { steps: 30 },
  ),
  // least squares
  solverCase('gaussNewtonAlgorithm', () => O.gaussNewtonAlgorithm(twoResiduals, tensor([0])), { steps: 40 }),
  solverCase('levenbergMarquardtAlgorithm', () => O.levenbergMarquardtAlgorithm(twoResiduals, tensor([0])), {
    steps: 40,
  }),
  solverCase('trfAlgorithm', () => O.trfAlgorithm(toward3, tensor([0]), { bounds: [[null, 1]] }), { steps: 40 }),
  solverCase('dogboxAlgorithm', () => O.dogboxAlgorithm(toward3, tensor([0]), { bounds: [[null, 1]] }), { steps: 40 }),
  solverCase('nnlsAlgorithm', () => O.nnlsAlgorithm(identity2, tensor([1, -1])), { steps: 40 }),
  solverCase('bvlsAlgorithm', () => O.bvlsAlgorithm(identity2, tensor([3, -3]), { lower: -1, upper: 1 }), {
    steps: 40,
  }),
  solverCase(
    'minimizer:sgd',
    () => O.minimizer((x: unknown) => sum(square(x as Value)), tensor([3]), O.sgd({ learningRate: 0.25 })),
    {
      steps: 40,
    },
  ),
  // first-order, stochastic, variance reduced and splitting
  solverCase(
    'gradientAlgorithm',
    () => O.gradientAlgorithm((x: Value) => sum(square(sub(x, 2))), tensor([0, 0]), { learningRate: 0.25 }),
    {
      steps: 60,
    },
  ),
  solverCase('sagAlgorithm', () => O.sagAlgorithm(finiteSum, tensor([0]), { lipschitz: 2 }), {
    randomSteps: true,
    steps: 40,
  }),
  solverCase('sagaAlgorithm', () => O.sagaAlgorithm(finiteSum, tensor([0]), { lipschitz: 2 }), {
    randomSteps: true,
    steps: 40,
  }),
  solverCase('svrgAlgorithm', () => O.svrgAlgorithm(finiteSum, tensor([0]), { lipschitz: 2 }), { steps: 40 }),
  solverCase(
    'proximalGradientAlgorithm',
    () => O.proximalGradientAlgorithm((x: Value) => sum(square(sub(x, 2))), O.proxL1, tensor([0])),
    {
      steps: 40,
    },
  ),
  solverCase(
    'chambollePockAlgorithm',
    () => O.chambollePockAlgorithm({ K: identity2, proxG: O.proxSquaredL2, proxF: O.proxL1 }, tensor([1, 1])),
    { steps: 40 },
  ),
  solverCase(
    'admmAlgorithm',
    () =>
      O.admmAlgorithm(
        { xUpdate: (z, u) => toFlat(sub(z, u)), zUpdate: (ax, u) => toFlat(add(ax, u)) },
        { x0: tensor([1]) },
      ),
    { steps: 40 },
  ),
  solverCase('consensusAdmmAlgorithm', () => O.consensusAdmmAlgorithm([O.proxSquaredL2], tensor([1])), { steps: 40 }),
  solverCase('tv2dAlgorithm', () => O.tv2dAlgorithm(distances, 0.1), { steps: 40 }),
  // sparse coding and dictionaries
  solverCase('matchingPursuitAlgorithm', () => O.matchingPursuitAlgorithm(identity2, tensor([1, 2])), {
    steps: 20,
    skip: neither(pursuit),
  }),
  solverCase(
    'orthogonalMatchingPursuitAlgorithm',
    () => O.orthogonalMatchingPursuitAlgorithm(identity2, tensor([1, 2])),
    {
      steps: 20,
      skip: neither(pursuit),
    },
  ),
  solverCase('cosampAlgorithm', () => O.cosampAlgorithm(identity2, tensor([1, 0]), 1), {
    steps: 20,
    skip: neither(pursuit),
  }),
  solverCase(
    'iterativeHardThresholdingAlgorithm',
    () => O.iterativeHardThresholdingAlgorithm(identity2, tensor([1, 0]), 1),
    {
      steps: 20,
      skip: neither(pursuit),
    },
  ),
  solverCase(
    'lassoCoordinateDescentAlgorithm',
    () => O.lassoCoordinateDescentAlgorithm(identity2, tensor([1, 0]), 0.1),
    {
      steps: 20,
    },
  ),
  solverCase(
    'lassoCoordinateDescentGramAlgorithm',
    () => O.lassoCoordinateDescentGramAlgorithm(identity2, tensor([3, 0.5]), 9.25, 1),
    {
      steps: 20,
    },
  ),
  solverCase(
    'ksvdAlgorithm',
    () =>
      O.ksvdAlgorithm(
        tensor([
          [1, 0],
          [0, 1],
          [1, 1],
          [2, 1],
        ]),
        2,
        1,
      ),
    { startOnly: true, steps: 10 },
  ),
  solverCase(
    'modAlgorithm',
    () =>
      O.modAlgorithm(
        tensor([
          [1, 0],
          [0, 1],
          [1, 1],
          [2, 1],
        ]),
        2,
        1,
      ),
    { startOnly: true, steps: 10 },
  ),
  solverCase(
    'onlineDictionaryLearningAlgorithm',
    () =>
      O.onlineDictionaryLearningAlgorithm(
        tensor([
          [1, 0],
          [0, 1],
          [1, 1],
          [2, 1],
        ]),
        2,
      ),
    { randomSteps: true, steps: 10 },
  ),
  solverCase(
    'convolutionalSparseCodeAlgorithm',
    () =>
      O.convolutionalSparseCodeAlgorithm(tensor([[1, 2, 1]]), tensor([0, 0, 1, 2, 1, 0, 0, 0, -1, -2, -1, 0]), {
        lambda: 0.1,
      }),
    { steps: 30 },
  ),
  solverCase(
    'convolutionalDictionaryLearningAlgorithm',
    () =>
      O.convolutionalDictionaryLearningAlgorithm(tensor([0, 0, 1, 3, 1, 0, 0, 0, 0, 0, 1, 3, 1, 0, 0, 0, 0, 0, 0, 0]), {
        filters: 1,
        length: 4,
        lambda: 0.1,
      }),
    { startOnly: true, steps: 8 },
  ),
  // linear, quadratic, conic and integer programs; the duals of the support vector machines
  solverCase('simplexAlgorithm', () => O.simplexAlgorithm(twoPhaseLp), {
    steps: 50,
    failure: failureFixture(() => O.simplexAlgorithm(infeasibleLp), ['failed']),
  }),
  solverCase('lpInteriorPointAlgorithm', () => O.lpInteriorPointAlgorithm(lp), {
    steps: 50,
    failure: failureFixture(() => O.lpInteriorPointAlgorithm(infeasibleLp), ['failed', 'diverged']),
  }),
  solverCase('qpActiveSetAlgorithm', () => O.qpActiveSetAlgorithm(qp, { x0: tensor([2, 0]) }), { steps: 50 }),
  solverCase('qpInteriorPointAlgorithm', () => O.qpInteriorPointAlgorithm(qp1), { steps: 50 }),
  solverCase('boxQpAlgorithm', () => O.boxQpAlgorithm(identity2, tensor([-4, 2]), tensor([0, 0]), tensor([1, 1])), {
    steps: 50,
  }),
  solverCase(
    'conicBarrierAlgorithm',
    () => O.conicBarrierAlgorithm({ c: [1, 1], soc: [{ A: identity2, b: [0, 0], c: [0, 0], d: 1 }] }),
    { steps: 100 },
  ),
  solverCase('milpAlgorithm', () => O.milpAlgorithm({ c: [-1, -1], aUb: [[2, 2]], bUb: [3] }), {
    steps: 100,
    skip: noObjective(
      'a branch and bound over integer programs: the incumbent and the bound are its figures, and an LP is solved at every node',
    ),
  }),
  solverCase('knapsackAlgorithm', () => O.knapsackAlgorithm([60, 100, 120], [10, 20, 30], 50), {
    steps: 100,
    skip: neither(exhaustive),
  }),
  solverCase('smoAlgorithm', () => O.smoAlgorithm({ Q: identity2, p: [-1, -1], y: [1, -1], C: 10 }), { steps: 20 }),
  solverCase(
    'nuSmoAlgorithm',
    () => O.nuSmoAlgorithm({ Q: signedGram, p: [0, 0, 0, 0], y: labels, C: 1, alpha0: O.nuSvcStart(labels, 0.5) }),
    { steps: 100 },
  ),
  solverCase(
    'linearSvmDualCdAlgorithm',
    () =>
      O.linearSvmDualCdAlgorithm(tensor([[2], [3], [-2], [-3]]), tensor([1, 1, -1, -1]), 1, { fitIntercept: false }),
    { randomSteps: true, steps: 50 },
  ),
  solverCase(
    'linearSvrDualCdAlgorithm',
    () =>
      O.linearSvrDualCdAlgorithm(tensor([[1], [2], [3], [4]]), tensor([1, 2, 3, 4]), 100, {
        fitIntercept: false,
        tol: 1e-9,
      }),
    { startOnly: true, steps: 100 },
  ),
  // assignment, transport, Gromov-Wasserstein and barycentres
  solverCase(
    'hungarianAlgorithm',
    () =>
      O.hungarianAlgorithm(
        tensor([
          [4, 1],
          [2, 3],
        ]),
      ),
    {
      steps: 20,
      skip: neither(exhaustive),
    },
  ),
  solverCase(
    'auctionAlgorithm',
    () =>
      O.auctionAlgorithm(
        tensor([
          [4, 1],
          [2, 3],
        ]),
      ),
    { steps: 200, skip: noStop(exhaustive) },
  ),
  solverCase(
    'galeShapleyAlgorithm',
    () =>
      O.galeShapleyAlgorithm(
        [
          [0, 1],
          [0, 1],
        ],
        [
          [1, 0],
          [0, 1],
        ],
      ),
    {
      steps: 20,
      skip: neither(exhaustive),
    },
  ),
  solverCase('emdAlgorithm', () => O.emdAlgorithm(half, half, distances), { steps: 20, skip: noObjective(transport) }),
  solverCase('sinkhornAlgorithm', () => O.sinkhornAlgorithm(half, half, distances, 0.1), {
    steps: 50,
    skip: noObjective(transport),
  }),
  solverCase(
    'sinkhornUnbalancedAlgorithm',
    () => O.sinkhornUnbalancedAlgorithm(tensor([1, 1]), half, distances, 0.1, 1),
    {
      steps: 50,
      skip: noObjective(transport),
    },
  ),
  solverCase('gromovWassersteinAlgorithm', () => O.gromovWassersteinAlgorithm(distances, distances, half, half), {
    steps: 20,
  }),
  solverCase(
    'entropicGromovWassersteinAlgorithm',
    () => O.entropicGromovWassersteinAlgorithm(distances, distances, half, half, 0.1),
    { steps: 20 },
  ),
  solverCase(
    'sinkhornBarycenterAlgorithm',
    () =>
      O.sinkhornBarycenterAlgorithm(
        tensor([
          [0.5, 0.1],
          [0.5, 0.9],
        ]),
        distances,
        0.1,
      ),
    { steps: 50, skip: neither(transport) },
  ),
  solverCase(
    'freeSupportBarycenterAlgorithm',
    () => O.freeSupportBarycenterAlgorithm([[[0]], [[2]]], [[1], [1]], [[5]]),
    {
      steps: 20,
      skip: neither(transport),
    },
  ),
  // multi-objective
  solverCase(
    'nsga2Algorithm',
    () =>
      O.nsga2Algorithm((x: unknown) => stack([sum(square(x as Value)), sum(square(sub(x as Value, 2)))]), tensor([0]), {
        bounds: [[-5, 5]],
        popSize: 8,
        reference: [30, 30],
      }),
    { randomSteps: true, steps: 5, skip: neither(exhaustive) },
  ),
  // online learning
  onlineCase(
    'banditGradientDescent',
    () =>
      O.banditGradientDescent([(x) => sum(square(x))], {
        dim: 2,
        delta: 0.2,
        learningRate: 0.05,
        radius: 1,
        comparator: tensor([0, 0]),
      }),
    { randomSteps: true, steps: 20 },
  ),
  onlineCase(
    'expertsAlgorithm:hedge',
    () =>
      O.expertsAlgorithm(O.hedgeRule(1), {
        losses: [
          [0, 1],
          [0, 1],
          [0, 1],
        ],
      }),
    { steps: 5 },
  ),
  onlineCase(
    'exp4Algorithm',
    () =>
      O.exp4Algorithm(
        [
          [1, 0],
          [0, 1],
        ],
        [
          [0, 1],
          [0, 1],
        ],
      ),
    { startOnly: true, steps: 5 },
  ),
  onlineCase(
    'onlineAlgorithm:hedge',
    () =>
      O.onlineAlgorithm(
        O.hedge(),
        O.linearLosses([
          [1, 0],
          [0, 1],
          [1, 0],
        ]),
        { dim: 2, experts: true },
      ),
    {
      steps: 5,
    },
  ),
  onlineCase(
    'coinBetting',
    () =>
      O.onlineAlgorithm(
        O.coinBetting(),
        O.linearLosses([
          [1, 0],
          [0, 1],
          [1, 0],
        ]),
        { dim: 2, comparator: tensor([0, 0]) },
      ),
    {
      steps: 5,
    },
  ),
  // scalar minimisation and line searches
  contractCase('solver', 'bracketAlgorithm', () => O.bracketAlgorithm((x) => (x - 3) ** 2), O.bracketContract, {
    steps: 50,
    skip: neither(interval),
  }),
  solverCase('brentAlgorithm', () => O.brentAlgorithm((x) => (x - 1) ** 2), { steps: 60, skip: noStop(interval) }),
  solverCase('goldenAlgorithm', () => O.goldenAlgorithm((x) => (x - 1) ** 2), { steps: 80, skip: noStop(interval) }),
  solverCase('fminboundAlgorithm', () => O.fminboundAlgorithm((x) => (x - 1) ** 2, { bounds: [-3, 3] }), {
    steps: 60,
    skip: noStop(interval),
  }),
  contractCase(
    'solver',
    'backtrackingAlgorithm',
    () =>
      O.backtrackingAlgorithm(
        { at: (a) => ({ value: (a - 0.3) ** 2, slope: 2 * (a - 0.3) }) },
        { value: 0.09, slope: -0.6 },
        { interpolation: 'halving' },
      ),
    O.lineSearchContract,
    { steps: 60, skip: noStop(lineSearch) },
  ),
  contractCase(
    'solver',
    'hagerZhangAlgorithm',
    () =>
      O.hagerZhangAlgorithm(
        { at: (a) => ({ value: (a - 0.25) ** 2, slope: 2 * (a - 0.25) }) },
        { value: 0.0625, slope: -0.5 },
      ),
    O.lineSearchContract,
    { steps: 60, skip: noStop(lineSearch) },
  ),
  // the logged solvers: one export, one row for each mode of the table
  ...O.smoothSolvers.names.map((name) =>
    methodCase(
      'solver',
      `loggedSolver:${name}`,
      () =>
        defineMethod({
          name: `loggedSolver:${name}`,
          config: dict({}),
          make: (_config, k) => O.loggedSolver({ objective: bowl, x0 }, O.smoothSolverConfig({ kind: name }), k),
          // only the stochastic mode logs a learning rate, so only its contract declares one
          contract: name === 'gradient' ? { ...O.solverContract, ...O.gradientContract } : O.solverContract,
          defaults: O.solverDefaults,
        }),
      { steps: 60 },
    ),
  ),
]

// What the results-only wrappers say: they run an algorithm of their own and return its result, with no tracer to give.
const resultsOnly = (algorithms: string): string =>
  `a results-only wrapper with no tracer option: it runs ${algorithms} and returns its result, which are cases of their own`

/** The indexed algorithms and estimators with no case, each with why. */
export const notCovered: Readonly<Record<string, string>> = {
  hutchinsonDiagonal:
    'a function of a gradient and the parameters that returns a Hessian diagonal: it has no run and no tape',
  linprog: resultsOnly('simplexAlgorithm and lpInteriorPointAlgorithm'),
  linprogSimplex: resultsOnly('simplexAlgorithm'),
  linprogInteriorPoint: resultsOnly('lpInteriorPointAlgorithm'),
  quadprog: resultsOnly('qpActiveSetAlgorithm and qpInteriorPointAlgorithm'),
  conicProgram: resultsOnly('conicBarrierAlgorithm'),
  milp: resultsOnly('milpAlgorithm'),
  curveFit: resultsOnly('levenbergMarquardtAlgorithm, trfAlgorithm and dogboxAlgorithm'),
  minimize: resultsOnly('the algorithm of the method it is asked for'),
}
