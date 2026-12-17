import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { key } from '../random/index.ts'
import { arange, cos, div, exp, ones, sin, square, sub, tensor, type Value } from '../tensor/index.ts'
import { remezChannels } from './approximation/best.ts'
import { chebfunChannels } from './approximation/chebyshev.ts'
import { chebfunAlgorithm, remezAlgorithm } from './approximation/index.ts'
import { univariateSplineAlgorithm } from './interpolate/index.ts'
import { univariateSplineChannels } from './interpolate/smoothing.ts'
import { cglsAlgorithm, landweberAlgorithm, lsqrAlgorithm } from './inverse/index.ts'
import { regularisingChannels } from './inverse/iterative.ts'
import { factorChannels, softImputeChannels } from './linalg/completion.ts'
import { inverseIterationChannels, powerIterationChannels } from './linalg/eig.ts'
import { eigenIterationChannels } from './linalg/eig-options.ts'
import { solveDareChannels } from './linalg/equations.ts'
import {
  alsCompletionAlgorithm,
  eigenIteration,
  implicitAlsAlgorithm,
  inverseIterationAlgorithm,
  jacobiSvdAlgorithm,
  powerIterationAlgorithm,
  rayleighQuotientIterationAlgorithm,
  sgdCompletionAlgorithm,
  softImputeAlgorithm,
  solveDareAlgorithm,
  subspaceIterationAlgorithm,
} from './linalg/index.ts'
import { subspaceIterationChannels } from './linalg/subspace.ts'
import { jacobiSvdChannels } from './linalg/svd-steps.ts'
import {
  bisectAlgorithm,
  brentqAlgorithm,
  broydenAlgorithm,
  fixedPointAlgorithm,
  fsolveAlgorithm,
  halleyAlgorithm,
  newtonAlgorithm,
  ridderAlgorithm,
  rootAlgorithm,
  secantAlgorithm,
  toms748Algorithm,
} from './roots/index.ts'
import { newtonChannels, rootChannels } from './roots/scalar-algorithms.ts'
import { rootRunChannels } from './roots/scalar-options.ts'
import { fixedPointChannels, systemChannels } from './roots/systems.ts'
import { batchedCgChannels } from './sparse/batched-cg.ts'
import { arnoldiChannels, eigshChannels } from './sparse/eigen.ts'
import {
  arnoldiAlgorithm,
  batchedCgAlgorithm,
  bicgstabAlgorithm,
  cgAlgorithm,
  diagCsr,
  eigshAlgorithm,
  gmresAlgorithm,
  lanczosAlgorithm,
  minresAlgorithm,
  multigridAlgorithm,
  poisson1d,
  stationaryAlgorithm,
  svdsAlgorithm,
} from './sparse/index.ts'
import { krylovChannels } from './sparse/iterative.ts'
import { lanczosChannels } from './sparse/lanczos-steps.ts'
import { multigridChannels } from './sparse/multigrid.ts'
import { stationaryChannels } from './sparse/stationary.ts'
import { hnswChannels, nnDescentChannels } from './spatial/graphs.ts'
import { hnswAlgorithm, nnDescentAlgorithm } from './spatial/index.ts'
import { residualQuantiserAlgorithm, residualQuantiserChannels } from './spatial/quantisation.ts'

const spd = [
  [4, 1, 0],
  [1, 3, 1],
  [0, 1, 2],
]
const rhs = [1, 2, 3]
const general = [
  [1, 2, 0],
  [0, 3, 1],
  [1, 0, 2],
]
const points = [
  [0, 0],
  [1, 0],
  [0, 1],
  [1, 1],
  [5, 5],
  [6, 5],
  [5, 6],
  [3, 2],
]
const observed = {
  shape: [3, 3] as const,
  rows: [0, 0, 1, 1, 2, 2],
  cols: [0, 1, 1, 2, 0, 2],
  values: [5, 3, 4, 1, 1, 5],
}
const x2 = (x: number): number => x * x - 2
const x2d = (x: number): number => 2 * x
const x2dd = (): number => 2
const system = (v: Value): Value => sub(square(v), tensor([4, 9]))
const contraction = (v: Value): Value => cos(v)
const xs = arange(0, 20)

describeAlgorithmChannels([
  algorithmRow(() => remezAlgorithm(Math.exp, 2), remezChannels, 20),
  algorithmRow(() => chebfunAlgorithm((x) => exp(x)), chebfunChannels, 20),
  algorithmRow(() => univariateSplineAlgorithm(div(xs, 4), sin(div(xs, 4)), { s: 1e-3 }), univariateSplineChannels, 40),
  algorithmRow(() => landweberAlgorithm(spd, rhs), regularisingChannels, 10),
  algorithmRow(() => cglsAlgorithm(general, rhs), regularisingChannels, 10),
  algorithmRow(() => lsqrAlgorithm(general, rhs), regularisingChannels, 10),
  algorithmRow(() => residualQuantiserAlgorithm(spd, { levels: 2, codewords: 2 }), residualQuantiserChannels, 5),
  algorithmRow(() => alsCompletionAlgorithm(observed, { rank: 1 }), factorChannels, 5),
  algorithmRow(() => sgdCompletionAlgorithm(observed, { rank: 1, learningRate: 0.05 }), factorChannels, 5),
  algorithmRow(() => implicitAlsAlgorithm(observed, { rank: 1 }), factorChannels, 5),
  algorithmRow(() => softImputeAlgorithm(observed, { lambda: 0.1 }), softImputeChannels, 10),
  algorithmRow(() => eigenIteration({ kind: 'power' }, { a: spd, x0: [1, 1, 1] }), eigenIterationChannels, 50),
  algorithmRow(() => powerIterationAlgorithm(spd, { x0: [1, 1, 1] }), powerIterationChannels, 50),
  algorithmRow(() => inverseIterationAlgorithm(spd, 1.2, { x0: [1, 1, 1] }), inverseIterationChannels, 50),
  algorithmRow(() => rayleighQuotientIterationAlgorithm(spd, { x0: [1, 1, 1] }), inverseIterationChannels, 50),
  algorithmRow(() => solveDareAlgorithm([[1]], [[1]], [[1]], [[1]]), solveDareChannels, 50),
  algorithmRow(() => subspaceIterationAlgorithm(spd, 2), subspaceIterationChannels, 50),
  algorithmRow(() => jacobiSvdAlgorithm(general), jacobiSvdChannels, 50),
  algorithmRow(() => bisectAlgorithm(x2, 0, 2), rootChannels, 50),
  algorithmRow(() => brentqAlgorithm(x2, 0, 2), rootChannels, 50),
  algorithmRow(() => ridderAlgorithm(x2, 0, 2), rootChannels, 50),
  algorithmRow(() => toms748Algorithm(x2, 0, 2), rootChannels, 50),
  algorithmRow(() => newtonAlgorithm(x2, 1, { fprime: x2d }), newtonChannels, 50),
  algorithmRow(() => secantAlgorithm(x2, 1, 2), newtonChannels, 50),
  algorithmRow(() => halleyAlgorithm(x2, 1, x2d, x2dd), newtonChannels, 50),
  algorithmRow(() => rootAlgorithm({ kind: 'bisect' }, { f: x2, bracket: [0, 2] }), rootRunChannels, 50),
  algorithmRow(() => fsolveAlgorithm(system, [1, 1]), systemChannels, 50),
  algorithmRow(() => broydenAlgorithm(system, [1.5, 2.5]), systemChannels, 50),
  algorithmRow(() => fixedPointAlgorithm(contraction, [1]), fixedPointChannels, 60),
  algorithmRow(() => batchedCgAlgorithm(spd, [[1], [2], [3]]), batchedCgChannels, 10),
  algorithmRow(() => arnoldiAlgorithm(general, 3, { v0: [1, 0, 0] }), arnoldiChannels, 4),
  algorithmRow(() => eigshAlgorithm(diagCsr([1, 5, 3, 9, 2]), 2), eigshChannels, 20),
  algorithmRow(() => svdsAlgorithm(general, 1), eigshChannels, 20),
  algorithmRow(() => cgAlgorithm(spd, rhs), krylovChannels, 10),
  algorithmRow(() => bicgstabAlgorithm(general, rhs), krylovChannels, 10),
  algorithmRow(() => gmresAlgorithm(general, rhs), krylovChannels, 10),
  algorithmRow(() => minresAlgorithm(spd, rhs), krylovChannels, 10),
  algorithmRow(() => lanczosAlgorithm(spd, { v0: [1, 0, 0] }), lanczosChannels, 3),
  algorithmRow(() => multigridAlgorithm(poisson1d(7), ones([7]), { shape: [7], levels: 3 }), multigridChannels, 10),
  algorithmRow(() => stationaryAlgorithm(spd, rhs, { method: 'jacobi' }), stationaryChannels, 40),
  algorithmRow(() => hnswAlgorithm(points, { m: 2, key: key(0) }), hnswChannels, 10),
  algorithmRow(() => nnDescentAlgorithm(points, 2, { key: key(0) }), nnDescentChannels, 10),
])
