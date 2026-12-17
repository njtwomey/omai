import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { key } from '../random/index.ts'
import { abs, add, mul, outer, square, stack, sub, sum, tensor, toFlat, type Value } from '../tensor/index.ts'
import { admmChannels, consensusAdmmChannels } from './admm.ts'
import { auctionChannels, galeShapleyChannels, hungarianChannels } from './assignment.ts'
import { conicBarrierChannels } from './conic.ts'
import { convolutionalDictionaryLearningChannels, convolutionalSparseCodeChannels } from './convolutional-sparse.ts'
import { dictionaryChannels } from './dictionary.ts'
import { linearSvmDualCdChannels } from './dual-cd.ts'
import { linearSvrDualCdChannels } from './dual-cd-svr.ts'
import { entropicGromovWassersteinChannels, gromovWassersteinChannels } from './gromov.ts'
import * as O from './index.ts'
import { knapsackChannels, milpChannels } from './integer.ts'
import { lineSearchChannels } from './line-search-algorithms.ts'
import { lpInteriorPointChannels } from './lp-interior-point.ts'
import { simplexChannels } from './lp-simplex.ts'
import { cmaesChannels } from './minimize/cmaes.ts'
import { cobylaChannels } from './minimize/cobyla.ts'
import { projectedGradientChannels } from './minimize/constrained.ts'
import { dualAscentChannels, subgradientChannels } from './minimize/convex.ts'
import { nelderMeadChannels } from './minimize/derivative-free.ts'
import { differentialEvolutionChannels } from './minimize/differential-evolution.ts'
import { dualAnnealingChannels } from './minimize/dual-annealing.ts'
import { frankWolfeChannels } from './minimize/frank-wolfe.ts'
import { basinHoppingChannels, simulatedAnnealingChannels } from './minimize/global.ts'
import { conjugateGradientChannels, coordinateDescentChannels, gradientDescentChannels } from './minimize/gradient.ts'
import { lbfgsbChannels } from './minimize/lbfgsb.ts'
import { gaussNewtonChannels } from './minimize/least-squares.ts'
import { dogboxChannels } from './minimize/least-squares-bounded.ts'
import { activeSetChannels } from './minimize/least-squares-linear.ts'
import { trfChannels } from './minimize/least-squares-trf.ts'
import { levenbergMarquardtChannels } from './minimize/levenberg-marquardt.ts'
import { minimizerChannels } from './minimize/minimizer.ts'
import { newtonCgChannels, newtonChannels } from './minimize/newton.ts'
import { owlqnChannels } from './minimize/owlqn.ts'
import { particleSwarmChannels } from './minimize/particle-swarm.ts'
import { compassSearchChannels, hookeJeevesChannels } from './minimize/pattern-search.ts'
import { outerChannels } from './minimize/penalty.ts'
import { powellChannels } from './minimize/powell.ts'
import { bfgsChannels, lbfgsChannels } from './minimize/quasi-newton.ts'
import { slsqpChannels } from './minimize/slsqp.ts'
import { trustRegionChannels } from './minimize/trust-region.ts'
import { nsga2Channels } from './nsga2.ts'
import { onlineChannels } from './online.ts'
import { banditGradientDescentChannels } from './online-bandit.ts'
import { exp4Channels, expertsChannels } from './online-experts.ts'
import { qpActiveSetChannels } from './qp-active-set.ts'
import { qpInteriorPointChannels } from './qp-interior-point.ts'
import { boxQpChannels } from './quadratic.ts'
import { bracketChannels, scalarChannels } from './scalar.ts'
import { smoChannels } from './smo.ts'
import { nuSmoChannels } from './smo-nu.ts'
import { solverChannels } from './solvers.ts'
import { lassoCoordinateDescentChannels, pursuitChannels } from './sparse.ts'
import { chambollePockChannels, proximalGradientChannels } from './splitting.ts'
import { gradientChannels } from './stochastic.ts'
import { tv2dChannels } from './total-variation.ts'
import { emdChannels, sinkhornChannels, sinkhornUnbalancedChannels } from './transport.ts'
import { varianceReducedChannels } from './variance-reduced.ts'
import { freeSupportBarycenterChannels, sinkhornBarycenterChannels } from './wasserstein.ts'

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
const lp = O.standardForm({
  c: [-1, -2],
  aUb: [
    [1, 1],
    [1, 3],
  ],
  bUb: [4, 6],
})
const twoPhaseLp = O.standardForm({
  c: [-1, -2],
  aUb: [
    [-1, -1],
    [1, 3],
  ],
  bUb: [-1, 6],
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

describeAlgorithmChannels([
  algorithmRow(
    () =>
      O.admmAlgorithm(
        { xUpdate: (z, u) => toFlat(sub(z, u)), zUpdate: (ax, u) => toFlat(add(ax, u)) },
        { x0: tensor([1]) },
      ),
    admmChannels,
    40,
  ),
  algorithmRow(() => O.consensusAdmmAlgorithm([O.proxSquaredL2], tensor([1])), consensusAdmmChannels, 40),
  algorithmRow(
    () =>
      O.hungarianAlgorithm(
        tensor([
          [4, 1],
          [2, 3],
        ]),
      ),
    hungarianChannels,
    20,
  ),
  algorithmRow(
    () =>
      O.auctionAlgorithm(
        tensor([
          [4, 1],
          [2, 3],
        ]),
      ),
    auctionChannels,
    60,
  ),
  algorithmRow(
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
    galeShapleyChannels,
    20,
  ),
  algorithmRow(
    () => O.conicBarrierAlgorithm({ c: [1, 1], soc: [{ A: identity2, b: [0, 0], c: [0, 0], d: 1 }] }),
    conicBarrierChannels,
    60,
  ),
  algorithmRow(
    () =>
      O.convolutionalSparseCodeAlgorithm(tensor([[1, 2, 1]]), tensor([0, 0, 1, 2, 1, 0, 0, 0, -1, -2, -1, 0]), {
        lambda: 0.1,
      }),
    convolutionalSparseCodeChannels,
    30,
  ),
  algorithmRow(
    () =>
      O.convolutionalDictionaryLearningAlgorithm(tensor([0, 0, 1, 3, 1, 0, 0, 0, 0, 0, 1, 3, 1, 0, 0, 0, 0, 0, 0, 0]), {
        filters: 1,
        length: 4,
        lambda: 0.1,
      }),
    convolutionalDictionaryLearningChannels,
    8,
  ),
  algorithmRow(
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
    dictionaryChannels,
    10,
  ),
  algorithmRow(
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
    dictionaryChannels,
    10,
  ),
  algorithmRow(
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
    dictionaryChannels,
    10,
  ),
  algorithmRow(
    () =>
      O.linearSvrDualCdAlgorithm(tensor([[1], [2], [3], [4]]), tensor([1, 2, 3, 4]), 100, {
        fitIntercept: false,
        tol: 1e-9,
      }),
    linearSvrDualCdChannels,
    60,
  ),
  algorithmRow(
    () =>
      O.linearSvmDualCdAlgorithm(tensor([[2], [3], [-2], [-3]]), tensor([1, 1, -1, -1]), 1, { fitIntercept: false }),
    linearSvmDualCdChannels,
    50,
  ),
  algorithmRow(() => O.gromovWassersteinAlgorithm(distances, distances, half, half), gromovWassersteinChannels, 20),
  algorithmRow(
    () => O.entropicGromovWassersteinAlgorithm(distances, distances, half, half, 0.1),
    entropicGromovWassersteinChannels,
    20,
  ),
  algorithmRow(() => O.milpAlgorithm({ c: [-1, -1], aUb: [[2, 2]], bUb: [3] }), milpChannels, 60),
  algorithmRow(() => O.knapsackAlgorithm([60, 100, 120], [10, 20, 30], 50), knapsackChannels, 60),
  algorithmRow(
    () =>
      O.backtrackingAlgorithm(
        { at: (a) => ({ value: (a - 0.3) ** 2, slope: 2 * (a - 0.3) }) },
        { value: 0.09, slope: -0.6 },
        { interpolation: 'halving' },
      ),
    lineSearchChannels,
    60,
  ),
  algorithmRow(
    () =>
      O.hagerZhangAlgorithm(
        { at: (a) => ({ value: (a - 0.25) ** 2, slope: 2 * (a - 0.25) }) },
        { value: 0.0625, slope: -0.5 },
      ),
    lineSearchChannels,
    60,
  ),
  algorithmRow(() => O.lpInteriorPointAlgorithm(lp), lpInteriorPointChannels, 50),
  algorithmRow(() => O.simplexAlgorithm(twoPhaseLp), simplexChannels, 50),
  algorithmRow(
    () =>
      O.nsga2Algorithm((x: unknown) => stack([sum(square(x as Value)), sum(square(sub(x as Value, 2)))]), tensor([0]), {
        bounds: [[-5, 5]],
        popSize: 8,
        reference: [30, 30],
      }),
    nsga2Channels,
    5,
  ),
  algorithmRow(
    () =>
      O.banditGradientDescent([(x) => sum(square(x))], {
        dim: 2,
        delta: 0.2,
        learningRate: 0.05,
        radius: 1,
        comparator: tensor([0, 0]),
      }),
    banditGradientDescentChannels,
    20,
  ),
  algorithmRow(
    () =>
      O.expertsAlgorithm(O.hedgeRule(1), {
        losses: [
          [0, 1],
          [0, 1],
          [0, 1],
        ],
      }),
    expertsChannels,
    5,
  ),
  algorithmRow(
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
    exp4Channels,
    5,
  ),
  algorithmRow(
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
    onlineChannels,
    5,
  ),
  algorithmRow(() => O.qpActiveSetAlgorithm(qp, { x0: tensor([2, 0]) }), qpActiveSetChannels, 50),
  algorithmRow(() => O.qpInteriorPointAlgorithm(qp1), qpInteriorPointChannels, 50),
  algorithmRow(() => O.boxQpAlgorithm(identity2, tensor([-4, 2]), tensor([0, 0]), tensor([1, 1])), boxQpChannels, 50),
  algorithmRow(() => O.bracketAlgorithm((x) => (x - 3) ** 2), bracketChannels, 50),
  algorithmRow(() => O.brentAlgorithm((x) => (x - 1) ** 2), scalarChannels, 60),
  algorithmRow(() => O.goldenAlgorithm((x) => (x - 1) ** 2), scalarChannels, 60),
  algorithmRow(() => O.fminboundAlgorithm((x) => (x - 1) ** 2, { bounds: [-3, 3] }), scalarChannels, 60),
  algorithmRow(
    () => O.nuSmoAlgorithm({ Q: signedGram, p: [0, 0, 0, 0], y: labels, C: 1, alpha0: O.nuSvcStart(labels, 0.5) }),
    nuSmoChannels,
    60,
  ),
  algorithmRow(() => O.smoAlgorithm({ Q: identity2, p: [-1, -1], y: [1, -1], C: 10 }), smoChannels, 20),
  algorithmRow(() => O.matchingPursuitAlgorithm(identity2, tensor([1, 2])), pursuitChannels, 20),
  algorithmRow(() => O.orthogonalMatchingPursuitAlgorithm(identity2, tensor([1, 2])), pursuitChannels, 20),
  algorithmRow(() => O.cosampAlgorithm(identity2, tensor([1, 0]), 1), pursuitChannels, 20),
  algorithmRow(() => O.iterativeHardThresholdingAlgorithm(identity2, tensor([1, 0]), 1), pursuitChannels, 20),
  algorithmRow(
    () => O.lassoCoordinateDescentAlgorithm(identity2, tensor([1, 0]), 0.1),
    lassoCoordinateDescentChannels,
    20,
  ),
  algorithmRow(
    () => O.lassoCoordinateDescentGramAlgorithm(identity2, tensor([3, 0.5]), 9.25, 1),
    lassoCoordinateDescentChannels,
    20,
  ),
  algorithmRow(
    () => O.proximalGradientAlgorithm((x: Value) => sum(square(sub(x, 2))), O.proxL1, tensor([0])),
    proximalGradientChannels,
    40,
  ),
  algorithmRow(
    () => O.chambollePockAlgorithm({ K: identity2, proxG: O.proxSquaredL2, proxF: O.proxL1 }, tensor([1, 1])),
    chambollePockChannels,
    40,
  ),
  algorithmRow(
    () => O.gradientAlgorithm((x: Value) => sum(square(sub(x, 2))), tensor([0, 0]), { learningRate: 0.25 }),
    gradientChannels,
    60,
  ),
  algorithmRow(() => O.tv2dAlgorithm(distances, 0.1), tv2dChannels, 40),
  algorithmRow(() => O.emdAlgorithm(half, half, distances), emdChannels, 20),
  algorithmRow(() => O.sinkhornAlgorithm(half, half, distances, 0.1), sinkhornChannels, 50),
  algorithmRow(
    () => O.sinkhornUnbalancedAlgorithm(tensor([1, 1]), half, distances, 0.1, 1),
    sinkhornUnbalancedChannels,
    50,
  ),
  algorithmRow(() => O.sagAlgorithm(finiteSum, tensor([0]), { lipschitz: 2 }), varianceReducedChannels, 40),
  algorithmRow(() => O.sagaAlgorithm(finiteSum, tensor([0]), { lipschitz: 2 }), varianceReducedChannels, 40),
  algorithmRow(() => O.svrgAlgorithm(finiteSum, tensor([0]), { lipschitz: 2 }), varianceReducedChannels, 40),
  algorithmRow(
    () =>
      O.sinkhornBarycenterAlgorithm(
        tensor([
          [0.5, 0.1],
          [0.5, 0.9],
        ]),
        distances,
        0.1,
      ),
    sinkhornBarycenterChannels,
    50,
  ),
  algorithmRow(
    () => O.freeSupportBarycenterAlgorithm([[[0]], [[2]]], [[1], [1]], [[5]]),
    freeSupportBarycenterChannels,
    20,
  ),
  algorithmRow(() => O.cmaesAlgorithm(bowlOne, x0), cmaesChannels, 40),
  algorithmRow(() => O.cobylaAlgorithm(bowlOne, x0), cobylaChannels, 60),
  algorithmRow(() => O.projectedGradientAlgorithm(bowl, x0, { bounds: { lower: 0.5 } }), projectedGradientChannels, 60),
  algorithmRow(() => O.subgradientAlgorithm(kinked, x0), subgradientChannels, 60),
  algorithmRow(
    () => O.mirrorDescentAlgorithm((x: Value) => sum(square(x)), tensor([0.5, 0.5])),
    subgradientChannels,
    60,
  ),
  algorithmRow(
    () => O.dualAscentAlgorithm((x: Value) => sum(square(x)), [[1, 1]], [1], [0, 0]),
    dualAscentChannels,
    60,
  ),
  algorithmRow(() => O.nelderMeadAlgorithm(bowlOne, x0), nelderMeadChannels, 60),
  algorithmRow(
    () => O.differentialEvolutionAlgorithm(bowlOne, tensor([0, 0]), { bounds: box }),
    differentialEvolutionChannels,
    30,
  ),
  algorithmRow(() => O.dualAnnealingAlgorithm(bowlOne, tensor([1, 2]), { bounds: box }), dualAnnealingChannels, 30),
  algorithmRow(
    () => O.frankWolfeAlgorithm((x: Value) => sum(square(x)), tensor([1, 0]), O.simplexLmo()),
    frankWolfeChannels,
    60,
  ),
  algorithmRow(() => O.simulatedAnnealingAlgorithm(bowlOne, x0), simulatedAnnealingChannels, 60),
  algorithmRow(() => O.basinHoppingAlgorithm(bowlOne, x0), basinHoppingChannels, 10),
  algorithmRow(() => O.gradientDescentAlgorithm(bowl, x0), gradientDescentChannels, 60),
  algorithmRow(() => O.conjugateGradientAlgorithm(bowl, x0), conjugateGradientChannels, 60),
  algorithmRow(() => O.coordinateDescentAlgorithm(bowl, x0), coordinateDescentChannels, 60),
  algorithmRow(() => O.lbfgsbAlgorithm(bowl, x0, { bounds: { lower: 0.5 } }), lbfgsbChannels, 60),
  algorithmRow(() => O.dogboxAlgorithm(toward3, tensor([0]), { bounds: [[null, 1]] }), dogboxChannels, 40),
  algorithmRow(() => O.nnlsAlgorithm(identity2, tensor([1, -1])), activeSetChannels, 40),
  algorithmRow(() => O.bvlsAlgorithm(identity2, tensor([3, -3]), { lower: -1, upper: 1 }), activeSetChannels, 40),
  algorithmRow(() => O.trfAlgorithm(toward3, tensor([0]), { bounds: [[null, 1]] }), trfChannels, 40),
  algorithmRow(() => O.gaussNewtonAlgorithm(twoResiduals, tensor([0])), gaussNewtonChannels, 40),
  algorithmRow(() => O.levenbergMarquardtAlgorithm(twoResiduals, tensor([0])), levenbergMarquardtChannels, 40),
  algorithmRow(() => O.newtonAlgorithm(bowl, x0), newtonChannels, 60),
  algorithmRow(() => O.newtonCgAlgorithm(bowl, x0), newtonCgChannels, 60),
  algorithmRow(() => O.owlqnAlgorithm(bowl, x0, { l1: 0.1 }), owlqnChannels, 60),
  algorithmRow(() => O.particleSwarmAlgorithm(bowlOne, tensor([0, 0]), { bounds: box }), particleSwarmChannels, 30),
  algorithmRow(() => O.hookeJeevesAlgorithm(bowlOne, x0), hookeJeevesChannels, 60),
  algorithmRow(() => O.compassSearchAlgorithm(bowlOne, x0), compassSearchChannels, 60),
  algorithmRow(
    () =>
      O.penaltyMethodAlgorithm((x: Value) => sum(square(x)), tensor([1, 1]), {
        constraints: [{ type: 'eq', fun: (x: Value) => sub(sum(x), 1) }],
      }),
    outerChannels,
    30,
  ),
  algorithmRow(
    () =>
      O.barrierMethodAlgorithm((x: Value) => sum(square(x)), tensor([2]), {
        constraints: [{ type: 'ineq', fun: (x: Value) => sub(x, 1) }],
      }),
    outerChannels,
    30,
  ),
  algorithmRow(
    () =>
      O.augmentedLagrangianAlgorithm((x: Value) => sum(square(x)), tensor([1, 1]), {
        constraints: [{ type: 'eq', fun: (x: Value) => sub(sum(x), 1) }],
      }),
    outerChannels,
    30,
  ),
  algorithmRow(() => O.powellAlgorithm(bowlOne, x0), powellChannels, 40),
  algorithmRow(() => O.bfgsAlgorithm(bowl, x0), bfgsChannels, 60),
  algorithmRow(() => O.lbfgsAlgorithm(bowl, x0), lbfgsChannels, 60),
  algorithmRow(() => O.lbfgsFlatAlgorithm(O.flatObjective(bowl, x0)), lbfgsChannels, 60),
  algorithmRow(() => O.slsqpAlgorithm(bowlOne, x0), slsqpChannels, 40),
  algorithmRow(() => O.trustRegionAlgorithm(bowl, x0, O.exactHessian()), trustRegionChannels, 60),
  algorithmRow(() => O.trustRegionOn(O.flatObjective(bowl, x0), O.exactHessian()), trustRegionChannels, 60),
  algorithmRow(() => O.minimizer((x) => bowl(x as Value), x0, O.sgd({ learningRate: 0.25 })), minimizerChannels, 10),
  algorithmRow(
    () => O.declaredSolver({ objective: bowl, x0: [3, -3] }, { kind: 'lbfgs' }, key(0)),
    solverChannels,
    20,
    [() => O.declaredSolver({ objective: bowl, x0: [3, -3] }, { kind: 'gradient' }, key(0))],
  ),
])
