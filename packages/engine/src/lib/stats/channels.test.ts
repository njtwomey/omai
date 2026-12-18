import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { add, arange, div, mul, neg, sin, square, stack, sub, sum, toFlat, type Value } from '../tensor/index.ts'
import { minimizationChannels } from './design.ts'
import { newtonMleChannels } from './fit.ts'
import * as S from './index.ts'
import { bootstrapChannels, permutationTestChannels } from './resampling.ts'
import { ransacChannels } from './robust.ts'
import * as M from './smoothing/index.ts'
import * as T from './tests/index.ts'
import { permutationNullChannels } from './tests/kernel.ts'
import { sprtChannels } from './tests/sequential.ts'

const i = arange(40)
const a = toFlat(sin(i))
const b = toFlat(add(sin(mul(i, 1.7)), 0.5))
const gap = (...s: Float64Array[]): number => S.mean(s[0] as Float64Array) - S.mean(s[1] as Float64Array)
const bowl = (eta: Value): Value => neg(sum(square(sub(eta, 3))))
const covariates = stack([toFlat(div(arange(20), 20)), toFlat(sin(arange(20)))], 1)
const rows = [1, 2, 3, 4, 5, 6, 7, 8]
const centre = {
  fit: (sample: readonly number[]) => ({ at: ((sample[0] ?? 0) + (sample[1] ?? 0)) / 2 }),
  residual: (m: { at: number }, row: number) => row - m.at,
}

describeAlgorithmChannels([
  algorithmRow(() => S.minimizationAlgorithm(covariates), minimizationChannels, 20),
  algorithmRow(() => S.newtonMleAlgorithm(bowl, [0]), newtonMleChannels, 20),
  algorithmRow(() => S.kdeBandwidthAlgorithm([0, 0.3, 1, 1.1, 2, 2.6, 3], { tol: 1e-2 }), S.kdeBandwidthChannels, 60),
  algorithmRow(() => S.permutationTestAlgorithm([a, b], gap, { nResamples: 199 }), permutationTestChannels, 2),
  algorithmRow(() => S.bootstrapAlgorithm([a, b], gap, { nResamples: 199 }), bootstrapChannels, 2),
  algorithmRow(
    () => S.ransacAlgorithm(rows, centre, { minSamples: 2, residualThreshold: 2, maxTrials: 10 }),
    ransacChannels,
    30,
  ),
  algorithmRow(
    () => M.loessAlgorithm([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 30, 4, 5, 6, 7], { family: 'symmetric', degree: 1 }),
    M.loessChannels,
    10,
  ),
  algorithmRow(() => T.permutationNullAlgorithm('demo', 200, 10, (p) => p[0] ?? 0), permutationNullChannels, 2, [
    () => T.permutationNullAlgorithm('demo', 200, 10, (p) => p[0] ?? 0, { observed: 1 }),
  ]),
  algorithmRow(() => T.sprtAlgorithm(a, { logLikelihoodRatio: (x) => x }), sprtChannels, 40),
])
