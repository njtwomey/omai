import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { families } from '../dists/index.ts'
import { numericTarget } from '../sampling/index.ts'
import { add, arange, cos, mul, sin, stack } from '../tensor/index.ts'
import { backfittingChannels } from './backfitting.ts'
import { expectileGamChannels } from './expectile.ts'
import { extendedChannels } from './extended.ts'
import { gamlssChannels } from './gamlss.ts'
import * as G from './index.ts'
import { gamOuterChannels } from './outer.ts'
import { gamChannels } from './pirls.ts'
import { posteriorChannels } from './posterior.ts'

const i = arange(30)
const t = mul(i, 1 / 29)
const x = stack([t], 1)
const y = add(sin(mul(t, 6)), mul(cos(mul(i, 7.3)), 0.1))
const unit = add(mul(y, 0.3), 0.5)
const hyper: G.GamHyper = { ...G.GAM_DEFAULTS, terms: [G.s(0, { k: 6 })] }
const outerHyper: G.GamHyper = { ...hyper, iteration: 'outer' }
const problem = () => G.gamProblem(x, y, hyper)
const beta = () => G.extendedModel(x, unit, families.betaRegression(), [[G.s(0, { k: 6 })]])
const normal = () => numericTarget((v) => -0.5 * (v[0] ?? 0) ** 2, 1, { grad: (v) => [-(v[0] ?? 0)] })
const location = () =>
  G.extendedModel(x, y, families.gamlssExtended('normal'), [[G.s(0, { k: 6 })], [G.s(0, { k: 4 })]])

describeAlgorithmChannels([
  algorithmRow(() => G.backfittingAlgorithm(problem(), hyper), backfittingChannels, 60),
  algorithmRow(
    () => G.expectileGamAlgorithm({ x, y }, { terms: [G.s(0, { k: 6 })], tau: 0.8 }),
    expectileGamChannels,
    50,
  ),
  algorithmRow(() => G.extendedAlgorithm(beta()), extendedChannels, 50),
  algorithmRow(() => G.gamlssAlgorithm(location(), { ...G.GAMLSS_DEFAULTS, mode: 'rs' }), gamlssChannels, 60),
  algorithmRow(() => G.gamOuterAlgorithm(problem(), outerHyper), gamOuterChannels, 50),
  algorithmRow(() => G.gamAlgorithm(problem(), hyper), gamChannels, 50),
  algorithmRow(
    () => G.posteriorSampler(normal(), [1], { covariance: [1], method: 'metropolis' }),
    posteriorChannels,
    20,
    [() => G.posteriorSampler(normal(), [1], { covariance: [1] })],
  ),
])
