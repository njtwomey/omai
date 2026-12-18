// The observability cases of `numerics`: one run of each iterative method, and of each one-call form, on a small
// problem, with a failure fixture (a matrix, a right-hand side or a function that is not a number) where one reaches it.

import { chebfun, chebfunAlgorithm, remez, remezAlgorithm } from '../lib/numerics/approximation/index.ts'
import { derivative } from '../lib/numerics/differentiate/index.ts'
import { univariateSpline, univariateSplineAlgorithm } from '../lib/numerics/interpolate/index.ts'
import { cglsAlgorithm, landweberAlgorithm, lsqrAlgorithm, regularise } from '../lib/numerics/inverse/index.ts'
import {
  alsCompletionAlgorithm,
  eigenIteration,
  implicitAlsAlgorithm,
  inverseIteration,
  inverseIterationAlgorithm,
  jacobiSvd,
  jacobiSvdAlgorithm,
  powerIteration,
  powerIterationAlgorithm,
  rayleighQuotientIteration,
  rayleighQuotientIterationAlgorithm,
  sgdCompletionAlgorithm,
  softImpute,
  softImputeAlgorithm,
  solveDare,
  solveDareAlgorithm,
  sqrtm,
  subspaceIteration,
  subspaceIterationAlgorithm,
  svdppAlgorithm,
} from '../lib/numerics/linalg/index.ts'
import { adaptiveSimpson, quad, quadAlgorithm, romberg, tanhSinh } from '../lib/numerics/quadrature/index.ts'
import {
  arcLengthContinuation,
  bisect,
  bisectAlgorithm,
  brentq,
  brentqAlgorithm,
  broyden,
  broydenAlgorithm,
  fixedPoint,
  fixedPointAlgorithm,
  fsolve,
  fsolveAlgorithm,
  halley,
  halleyAlgorithm,
  homotopy,
  newton,
  newtonAlgorithm,
  ridder,
  ridderAlgorithm,
  rootAlgorithm,
  secant,
  secantAlgorithm,
  toms748,
  toms748Algorithm,
} from '../lib/numerics/roots/index.ts'
import {
  arnoldi,
  arnoldiAlgorithm,
  batchedCg,
  batchedCgAlgorithm,
  bicgstab,
  bicgstabAlgorithm,
  cg,
  cgAlgorithm,
  diagCsr,
  eigsh,
  eigshAlgorithm,
  gmres,
  gmresAlgorithm,
  type LinearOperator,
  lanczosAlgorithm,
  lanczosSteps,
  minres,
  minresAlgorithm,
  multigridAlgorithm,
  multigridSolve,
  poisson1d,
  stationaryAlgorithm,
  stationarySolve,
  svds,
  svdsAlgorithm,
} from '../lib/numerics/sparse/index.ts'
import {
  hnswAlgorithm,
  hnswIndex,
  kmeansCodebook,
  nnDescent,
  nnDescentAlgorithm,
  productQuantiser,
  residualQuantiserAlgorithm,
} from '../lib/numerics/spatial/index.ts'
import { key } from '../lib/random/index.ts'
import { arange, cos, div, exp, mul, ones, sin, sqrt, square, sub, tensor, type Value } from '../lib/tensor/index.ts'
import { failureFixture, type ObservableCase, pathCase, simulationCase, solverCase } from '../lib/trace/index.ts'

const nan = Number.NaN
const spd = [
  [4, 1, 0],
  [1, 3, 1],
  [0, 1, 2],
]
const spdNan = [
  [4, 1, 0],
  [1, nan, 1],
  [0, 1, 2],
]
const rhs = [1, 2, 3]
const rhsNan = [1, nan, 3]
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
const pointsNan = [...points.slice(0, 4), [nan, 5], ...points.slice(5)]
const observed = {
  shape: [3, 3] as const,
  rows: [0, 0, 1, 1, 2, 2],
  cols: [0, 1, 1, 2, 0, 2],
  values: [5, 3, 4, 1, 1, 5],
}
const observedNan = { ...observed, values: [5, 3, nan, 1, 1, 5] }

const x2 = (x: number): number => x * x - 2
const x2d = (x: number): number => 2 * x
const x2dd = (): number => 2
const bad = (): number => nan
const system = (v: Value): Value => sub(square(v), tensor([4, 9]))
const badSystem = (v: Value): Value => mul(v, nan)
const contraction = (v: Value): Value => cos(v)
const xs = arange(0, 20)

const notMinimised = (what: string): { readonly 'R3.objective': string } => ({ 'R3.objective': what })

const skip = {
  equation: notMinimised('it solves an equation and minimises nothing'),
  matrixEquation: notMinimised('it iterates a matrix equation to its fixed point and minimises nothing'),
  eigenpair: notMinimised('it finds eigenpairs and reports no value that it minimises'),
  linear: notMinimised('it solves a linear system; the norm of the error it may minimise is not computed'),
  graph: notMinimised('it improves a neighbour graph and reports no value that it minimises'),
  decomposition: notMinimised('it orthogonalises the columns and reports no value that it minimises'),
  earlyStop: { 'R3.stop': 'stopping early is the regularisation, so the run takes the steps asked' },
  sweeps: { 'R3.stop': 'it has no stopping test and takes the sweeps asked' },
  exchange: {
    'R3.stop': 'it stops when the levelled error and the grid maximum agree, and no metric is their difference',
  },
  knots: { 'R3.stop': 'it stops when the residual sum of squares, its objective, reaches the level asked' },
  sampling: {
    ...notMinimised('it samples a function until its coefficients decay and minimises nothing'),
    'R3.stop': 'it stops on the size of the last coefficients, a truncation error, which is no quantity',
  },
  quadrature: {
    ...notMinimised('it integrates and minimises nothing'),
    'R3.stop': 'it stops on an estimate of the error, a bound, which is no quantity',
  },
  krylovSpace: {
    ...notMinimised('it builds a Krylov basis and minimises nothing'),
    'R3.stop': 'it takes the vectors asked, or stops when the space is invariant: there is no stop measure',
  },
}

const nanOperator: LinearOperator = {
  shape: [3, 3],
  matvec: (x) => mul(x, nan),
  rmatvec: (x) => mul(x, nan),
}

export const cases: readonly ObservableCase[] = [
  solverCase('landweberAlgorithm', () => landweberAlgorithm(spd, rhs), {
    steps: 10,
    skip: skip.earlyStop,
    failure: failureFixture(() => landweberAlgorithm(spd, rhsNan)),
  }),
  solverCase('cglsAlgorithm', () => cglsAlgorithm(general, rhs), {
    steps: 10,
    skip: skip.earlyStop,
    failure: failureFixture(() => cglsAlgorithm(general, rhsNan)),
  }),
  solverCase('lsqrAlgorithm', () => lsqrAlgorithm(general, rhs), {
    steps: 10,
    skip: skip.earlyStop,
    failure: failureFixture(() => lsqrAlgorithm(general, rhsNan)),
  }),
  solverCase('bisectAlgorithm', () => bisectAlgorithm(x2, 0, 2), {
    steps: 50,
    skip: skip.equation,
    failure: failureFixture(() => bisectAlgorithm(bad, 0, 2)),
  }),
  solverCase('brentqAlgorithm', () => brentqAlgorithm(x2, 0, 2), {
    steps: 50,
    skip: skip.equation,
    failure: failureFixture(() => brentqAlgorithm(bad, 0, 2)),
  }),
  solverCase('ridderAlgorithm', () => ridderAlgorithm(x2, 0, 2), {
    steps: 50,
    skip: skip.equation,
    failure: failureFixture(() => ridderAlgorithm(bad, 0, 2)),
  }),
  solverCase('toms748Algorithm', () => toms748Algorithm(x2, 0, 2), {
    steps: 50,
    skip: skip.equation,
    failure: failureFixture(() => toms748Algorithm(bad, 0, 2)),
  }),
  solverCase('newtonAlgorithm', () => newtonAlgorithm(x2, 1, { fprime: x2d }), {
    steps: 50,
    skip: skip.equation,
    failure: failureFixture(() => newtonAlgorithm(bad, 1, { fprime: x2d })),
  }),
  solverCase('secantAlgorithm', () => secantAlgorithm(x2, 1, 2), {
    steps: 50,
    skip: skip.equation,
    failure: failureFixture(() => secantAlgorithm(bad, 1, 2)),
  }),
  solverCase('halleyAlgorithm', () => halleyAlgorithm(x2, 1, x2d, x2dd), {
    steps: 50,
    skip: skip.equation,
    failure: failureFixture(() => halleyAlgorithm(bad, 1, x2d, x2dd)),
  }),
  solverCase('rootAlgorithm', () => rootAlgorithm({ kind: 'bisect' }, { f: x2, bracket: [0, 2] }), {
    steps: 50,
    skip: skip.equation,
  }),
  solverCase('fsolveAlgorithm', () => fsolveAlgorithm(system, [1, 1]), {
    steps: 50,
    skip: skip.equation,
    failure: failureFixture(() => fsolveAlgorithm(badSystem, [1, 1])),
  }),
  solverCase('broydenAlgorithm', () => broydenAlgorithm(system, [1.5, 2.5]), {
    steps: 50,
    skip: skip.equation,
    failure: failureFixture(() => broydenAlgorithm(badSystem, [1, 1])),
  }),
  solverCase('fixedPointAlgorithm', () => fixedPointAlgorithm(contraction, [1]), {
    steps: 100,
    skip: skip.equation,
    failure: failureFixture(() => fixedPointAlgorithm(badSystem, [1])),
  }),
  solverCase('solveDareAlgorithm', () => solveDareAlgorithm([[1]], [[1]], [[1]], [[1]]), {
    steps: 50,
    skip: skip.matrixEquation,
    failure: failureFixture(() => solveDareAlgorithm([[nan]], [[1]], [[1]], [[1]])),
  }),
  solverCase('powerIterationAlgorithm', () => powerIterationAlgorithm(spd, { x0: [1, 1, 1] }), {
    steps: 50,
    skip: skip.eigenpair,
    failure: failureFixture(() => powerIterationAlgorithm(spdNan, { x0: [1, 1, 1] })),
  }),
  solverCase('inverseIterationAlgorithm', () => inverseIterationAlgorithm(spd, 1.2, { x0: [1, 1, 1] }), {
    steps: 50,
    skip: skip.eigenpair,
    failure: failureFixture(() => inverseIterationAlgorithm(spdNan, 1.2, { x0: [1, 1, 1] })),
  }),
  solverCase('rayleighQuotientIterationAlgorithm', () => rayleighQuotientIterationAlgorithm(spd, { x0: [1, 1, 1] }), {
    steps: 50,
    skip: skip.eigenpair,
    failure: failureFixture(() => rayleighQuotientIterationAlgorithm(spdNan, { x0: [1, 1, 1] })),
  }),
  solverCase('eigenIteration', () => eigenIteration({ kind: 'power' }, { a: spd, x0: [1, 1, 1] }), {
    steps: 50,
    skip: skip.eigenpair,
  }),
  solverCase('subspaceIterationAlgorithm', () => subspaceIterationAlgorithm(spd, 2), {
    startOnly: true,
    steps: 50,
    skip: skip.eigenpair,
    failure: failureFixture(() => subspaceIterationAlgorithm(spdNan, 2)),
  }),
  solverCase('jacobiSvdAlgorithm', () => jacobiSvdAlgorithm(general), {
    steps: 50,
    skip: skip.decomposition,
    failure: failureFixture(() => jacobiSvdAlgorithm(spdNan)),
  }),
  solverCase('alsCompletionAlgorithm', () => alsCompletionAlgorithm(observed, { rank: 1 }), {
    startOnly: true,
    steps: 5,
    skip: skip.sweeps,
    failure: failureFixture(() => alsCompletionAlgorithm(observedNan, { rank: 1 })),
  }),
  solverCase('sgdCompletionAlgorithm', () => sgdCompletionAlgorithm(observed, { rank: 1, learningRate: 0.05 }), {
    randomSteps: true,
    steps: 5,
    skip: skip.sweeps,
    failure: failureFixture(() => sgdCompletionAlgorithm(observedNan, { rank: 1, learningRate: 0.05 })),
  }),
  solverCase('implicitAlsAlgorithm', () => implicitAlsAlgorithm(observed, { rank: 1 }), {
    startOnly: true,
    steps: 5,
    skip: skip.sweeps,
    failure: failureFixture(() => implicitAlsAlgorithm(observed, { rank: 1, alpha: 1e308 })),
  }),
  solverCase('svdppAlgorithm', () => svdppAlgorithm(observed, { rank: 1, learningRate: 0.05 }), {
    randomSteps: true,
    steps: 5,
    skip: skip.sweeps,
    failure: failureFixture(() => svdppAlgorithm(observedNan, { rank: 1, learningRate: 0.05 })),
  }),
  solverCase('softImputeAlgorithm', () => softImputeAlgorithm(observed, { lambda: 0.1 }), {
    steps: 10,
    failure: failureFixture(() => softImputeAlgorithm(observedNan, { lambda: 0.1 })),
  }),
  solverCase('remezAlgorithm', () => remezAlgorithm(Math.exp, 2), {
    steps: 20,
    skip: skip.exchange,
    failure: failureFixture(() => remezAlgorithm(bad, 2)),
  }),
  solverCase('chebfunAlgorithm', () => chebfunAlgorithm((x) => exp(x)), {
    steps: 20,
    skip: skip.sampling,
    failure: failureFixture(() => chebfunAlgorithm((x) => mul(x, nan))),
  }),
  solverCase('quadAlgorithm', () => quadAlgorithm((x) => sqrt(x), 0, 1), {
    steps: 30,
    skip: skip.quadrature,
    failure: failureFixture(() => quadAlgorithm((x) => mul(x, nan), 0, 1, { limit: 10 })),
  }),
  solverCase('univariateSplineAlgorithm', () => univariateSplineAlgorithm(div(xs, 4), sin(div(xs, 4)), { s: 1e-3 }), {
    steps: 40,
    skip: skip.knots,
    failure: failureFixture(() => univariateSplineAlgorithm(div(xs, 4), mul(xs, nan), { s: 1e-3 })),
  }),
  solverCase('lanczosAlgorithm', () => lanczosAlgorithm(spd, { v0: [1, 0, 0] }), {
    steps: 3,
    skip: skip.krylovSpace,
    failure: failureFixture(() => lanczosAlgorithm(spdNan, { v0: [1, 0, 0] })),
  }),
  solverCase('cgAlgorithm', () => cgAlgorithm(spd, rhs), {
    steps: 10,
    skip: skip.linear,
    failure: failureFixture(() => cgAlgorithm(nanOperator, rhs)),
  }),
  solverCase('bicgstabAlgorithm', () => bicgstabAlgorithm(general, rhs), {
    steps: 10,
    skip: skip.linear,
    failure: failureFixture(() => bicgstabAlgorithm(nanOperator, rhs)),
  }),
  solverCase('gmresAlgorithm', () => gmresAlgorithm(general, rhs), {
    steps: 10,
    skip: skip.linear,
    failure: failureFixture(() => gmresAlgorithm(nanOperator, rhs)),
  }),
  solverCase('minresAlgorithm', () => minresAlgorithm(spd, rhs), {
    steps: 10,
    skip: skip.linear,
    failure: failureFixture(() => minresAlgorithm(nanOperator, rhs)),
  }),
  solverCase('arnoldiAlgorithm', () => arnoldiAlgorithm(general, 3, { v0: [1, 0, 0] }), {
    steps: 4,
    skip: skip.krylovSpace,
    failure: failureFixture(() => arnoldiAlgorithm(nanOperator, 3, { v0: [1, 0, 0] })),
  }),
  solverCase('eigshAlgorithm', () => eigshAlgorithm(diagCsr([1, 5, 3, 9, 2]), 2), {
    steps: 20,
    skip: skip.eigenpair,
    failure: failureFixture(() => eigshAlgorithm(nanOperator, 1)),
  }),
  solverCase('svdsAlgorithm', () => svdsAlgorithm(general, 1), {
    steps: 20,
    skip: skip.eigenpair,
    failure: failureFixture(() => svdsAlgorithm(nanOperator, 1)),
  }),
  solverCase('batchedCgAlgorithm', () => batchedCgAlgorithm(spd, [[1], [2], [3]]), {
    steps: 10,
    skip: skip.linear,
    failure: failureFixture(() => batchedCgAlgorithm(spd, [[1], [nan], [3]])),
  }),
  solverCase('multigridAlgorithm', () => multigridAlgorithm(poisson1d(7), ones([7]), { shape: [7], levels: 3 }), {
    steps: 10,
    skip: skip.linear,
    failure: failureFixture(() => multigridAlgorithm(poisson1d(7), mul(ones([7]), nan), { shape: [7], levels: 3 })),
  }),
  solverCase('stationaryAlgorithm', () => stationaryAlgorithm(spd, rhs, { method: 'jacobi' }), {
    steps: 40,
    skip: skip.linear,
    failure: failureFixture(() => stationaryAlgorithm(spd, rhsNan, { method: 'jacobi' })),
  }),
  solverCase('residualQuantiserAlgorithm', () => residualQuantiserAlgorithm(points, { levels: 3, codewords: 2 }), {
    randomSteps: true,
    steps: 5,
    failure: failureFixture(() => residualQuantiserAlgorithm(pointsNan, { levels: 3, codewords: 2 })),
  }),
  simulationCase('hnswAlgorithm', () => hnswAlgorithm(points, { m: 2, key: key(0) }), {
    steps: 10,
    failure: failureFixture(() => hnswAlgorithm(pointsNan, { m: 2, key: key(0) })),
  }),
  solverCase('nnDescentAlgorithm', () => nnDescentAlgorithm(points, 2, { key: key(0) }), {
    steps: 10,
    skip: skip.graph,
    failure: failureFixture(() => nnDescentAlgorithm(pointsNan, 2, { key: key(0) })),
  }),
  // The one-call forms: each records the run it makes.
  pathCase('regularise', (tracer, policy) => {
    const o = { tracer, policy }
    return regularise(cglsAlgorithm(general, rhs), 5, o)
  }),
  pathCase('bisect', (tracer, policy) => {
    const o = { tracer, policy }
    return bisect(x2, 0, 2, o)
  }),
  pathCase('brentq', (tracer, policy) => {
    const o = { tracer, policy }
    return brentq(x2, 0, 2, o)
  }),
  pathCase('ridder', (tracer, policy) => {
    const o = { tracer, policy }
    return ridder(x2, 0, 2, o)
  }),
  pathCase('toms748', (tracer, policy) => {
    const o = { tracer, policy }
    return toms748(x2, 0, 2, o)
  }),
  pathCase('newton', (tracer, policy) => {
    const o = { tracer, policy }
    return newton(x2, 1, { ...o, fprime: x2d })
  }),
  pathCase('secant', (tracer, policy) => {
    const o = { tracer, policy }
    return secant(x2, 1, 2, o)
  }),
  pathCase('halley', (tracer, policy) => {
    const o = { tracer, policy }
    return halley(x2, 1, x2d, x2dd, o)
  }),
  pathCase('fsolve', (tracer, policy) => {
    const o = { tracer, policy }
    return fsolve(system, [1, 1], o)
  }),
  pathCase('broyden', (tracer, policy) => {
    const o = { tracer, policy }
    return broyden(system, [1.5, 2.5], o)
  }),
  pathCase('fixedPoint', (tracer, policy) => {
    const o = { tracer, policy }
    return fixedPoint(contraction, [1], o)
  }),
  pathCase('remez', (tracer, policy) => {
    const o = { tracer, policy }
    return remez(Math.exp, 2, o)
  }),
  pathCase('chebfun', (tracer, policy) => {
    const o = { tracer, policy }
    return chebfun((x) => exp(x), [-1, 1], o)
  }),
  pathCase('quad', (tracer, policy) => {
    const o = { tracer, policy }
    return quad((x) => sqrt(x), 0, 1, o)
  }),
  pathCase('univariateSpline', (tracer, policy) => {
    const o = { tracer, policy }
    return univariateSpline(div(xs, 4), sin(div(xs, 4)), { ...o, s: 1e-3 })
  }),
  pathCase('powerIteration', (tracer, policy) => {
    const o = { tracer, policy }
    return powerIteration(spd, { ...o, x0: [1, 1, 1] })
  }),
  pathCase('inverseIteration', (tracer, policy) => {
    const o = { tracer, policy }
    return inverseIteration(spd, 1.2, { ...o, x0: [1, 1, 1] })
  }),
  pathCase('rayleighQuotientIteration', (tracer, policy) => {
    const o = { tracer, policy }
    return rayleighQuotientIteration(spd, { ...o, x0: [1, 1, 1] })
  }),
  pathCase('solveDare', (tracer, policy) => {
    const o = { tracer, policy }
    return solveDare([[1]], [[1]], [[1]], [[1]], o)
  }),
  pathCase('subspaceIteration', (tracer, policy) => {
    const o = { tracer, policy }
    return subspaceIteration(spd, 2, o)
  }),
  pathCase('jacobiSvd', (tracer, policy) => {
    const o = { tracer, policy }
    return jacobiSvd(general, o)
  }),
  pathCase('softImpute', (tracer, policy) => {
    const o = { tracer, policy }
    return softImpute(observed, { ...o, lambda: 0.1, maxIterations: 10 })
  }),
  pathCase('cg', (tracer, policy) => {
    const o = { tracer, policy }
    return cg(spd, rhs, o)
  }),
  pathCase('bicgstab', (tracer, policy) => {
    const o = { tracer, policy }
    return bicgstab(general, rhs, o)
  }),
  pathCase('gmres', (tracer, policy) => {
    const o = { tracer, policy }
    return gmres(general, rhs, o)
  }),
  pathCase('minres', (tracer, policy) => {
    const o = { tracer, policy }
    return minres(spd, rhs, o)
  }),
  pathCase('multigridSolve', (tracer, policy) => {
    const o = { tracer, policy }
    return multigridSolve(poisson1d(7), ones([7]), { ...o, shape: [7], levels: 3 })
  }),
  pathCase('stationarySolve', (tracer, policy) => {
    const o = { tracer, policy }
    return stationarySolve(spd, rhs, { ...o, method: 'jacobi' })
  }),
  pathCase('lanczosSteps', (tracer, policy) => {
    const o = { tracer, policy }
    return lanczosSteps(spd, 3, { ...o, v0: [1, 0, 0] })
  }),
  pathCase('arnoldi', (tracer, policy) => {
    const o = { tracer, policy }
    return arnoldi(general, 3, { ...o, v0: [1, 0, 0] })
  }),
  pathCase('eigsh', (tracer, policy) => {
    const o = { tracer, policy }
    return eigsh(diagCsr([1, 5, 3, 9, 2]), 2, o)
  }),
  pathCase('svds', (tracer, policy) => {
    const o = { tracer, policy }
    return svds(general, 1, o)
  }),
  pathCase('batchedCg', (tracer, policy) => {
    const o = { tracer, policy }
    return batchedCg(spd, [[1], [2], [3]], o)
  }),
  pathCase('hnswIndex', (tracer, policy) => {
    const o = { tracer, policy }
    return hnswIndex(points, { ...o, m: 2, key: key(0) }).size
  }),
  pathCase('nnDescent', (tracer, policy) => {
    const o = { tracer, policy }
    return nnDescent(points, 2, { ...o, key: key(0) })
  }),
  pathCase('romberg', (tracer, policy) => romberg((x) => exp(x), 0, 1, { tracer, policy })),
  pathCase('adaptiveSimpson', (tracer, policy) => adaptiveSimpson((x) => sin(x), 0, 3, { tracer, policy })),
  pathCase('tanhSinh', (tracer, policy) => tanhSinh((x) => sqrt(x), 0, 1, { tracer, policy })),
  pathCase('derivative', (tracer, policy) => derivative(Math.exp, 1, { tracer, policy })),
  pathCase('sqrtm', (tracer, policy) => sqrtm(spd, { tracer, policy })),
  pathCase('kmeansCodebook', (tracer, policy) => kmeansCodebook(points, 2, { key: key(0), tracer, policy })),
  pathCase('productQuantiser', (tracer, policy) =>
    productQuantiser(points, { m: 2, k: 2, key: key(0), tracer, policy }),
  ),
  pathCase('homotopy', (tracer, policy) =>
    homotopy((x) => sub(mul(x, mul(x, x)), tensor([8])), [10], { tracer, policy }),
  ),
  pathCase('arcLengthContinuation', (tracer, policy) =>
    arcLengthContinuation((x, l) => sub(square(x), mul(l, -1)), [-1], -1, { ds: 0.1, steps: 30, tracer, policy }),
  ),
]

export const notCovered: Readonly<Record<string, string>> = {}
