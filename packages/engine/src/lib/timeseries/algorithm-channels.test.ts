import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { key, normal } from '../random/index.ts'
import { add, arange, mul, sin, stack, toArray, toFlat } from '../tensor/index.ts'
import { innovationsChannels } from './arma.ts'
import { arOrderChannels } from './arma-fit.ts'
import { cointegrationRankChannels } from './cointegration.ts'
import * as ts from './index.ts'
import { learnedShapeletsChannels } from './learned-shapelets.ts'
import { diagonalChannels } from './matrix-profile.ts'
import { mstumpChannels } from './multidimensional-profile.ts'
import { cusumChannels, pageHinkleyChannels } from './online-detection.ts'
import { stimpChannels } from './pan-profile.ts'
import { scrumpChannels } from './scrimp.ts'
import { flossChannels } from './segmentation.ts'
import { etsChannels } from './smoothing.ts'
import { stumpiChannels } from './stumpi.ts'
import { vecmChannels } from './vecm.ts'
import { garchFilterChannels } from './volatility.ts'

const n = 60
const time = arange(n)
const wave = add(add(5, mul(0.02, time)), add(sin(mul(time, Math.PI / 6)), mul(0.3, normal(key(1), [n]))))
const partner = add(mul(0.8, wave), mul(0.2, normal(key(2), [n])))
const series = Array.from(toFlat(wave))
const pairs = toArray(stack([wave, partner], 1)) as number[][]
const channels = stack([wave, partner], 0)
const stream = series.slice(40)
const history = series.slice(0, 40)
const bumps = [
  [0, 0, 1, 2, 1, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 1, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
]
const classes = [1, 0, 1, 0]
const shapelets = { series: bumps, labels: classes, nClasses: 2 }
const holtWinters = { error: 'add', trend: 'add', seasonal: 'add', period: 12 } as const
const smoothing = {
  alpha: 0.3,
  beta: 0.1,
  gamma: 0.1,
  level0: 5,
  trend0: 0,
  seasonal0: Array.from(toFlat(mul(0, arange(12)))),
}
const garch = { mu: 5, omega: 0.1, alpha: [0.1], gamma: [], beta: [0.8] }

describeAlgorithmChannels([
  algorithmRow(() => ts.backtestAlgorithm({ naive: ts.seasonalNaive() }, series), ts.backtestChannels, 30),
  algorithmRow(() => ts.arOrderAlgorithm(series, 4), arOrderChannels, 30),
  algorithmRow(() => ts.autoArimaAlgorithm(series, { maxP: 1, maxQ: 1 }), ts.MODEL_SEARCH_CHANNELS, 30),
  algorithmRow(() => ts.autoEtsAlgorithm(series), ts.MODEL_SEARCH_CHANNELS, 30),
  algorithmRow(() => ts.intermittentAlgorithm([0, 2, 0, 0, 3, 1, 0, 4]), ts.INTERMITTENT_CHANNELS, 30, [
    () => ts.intermittentAlgorithm([0, 2, 0, 0, 3, 1, 0, 4], { method: 'tsb' }),
  ]),
  algorithmRow(() => ts.markovSwitchingAlgorithm(series, { order: 1 }), ts.MARKOV_SWITCHING_STEPS, 30, [
    () => ts.markovSwitchingAlgorithm(series, { order: 1, solver: { kind: 'gradient' } }),
  ]),
  algorithmRow(() => ts.decomposableAlgorithm(series, { changepoints: 4 }), ts.DECOMPOSABLE_STEPS, 30, [
    () => ts.decomposableAlgorithm(series, { seasonalities: [{ period: 12, order: 2 }], holidays: { fair: [3, 30] } }),
    () => ts.decomposableAlgorithm(series, { changepoints: 3, solver: { kind: 'gradient' } }),
  ]),
  algorithmRow(() => ts.dtwBarycentreAlgorithm(bumps), ts.DTW_BARYCENTRE_CHANNELS, 30),
  algorithmRow(() => ts.softDtwBarycentreAlgorithm(bumps), ts.SOFT_DTW_BARYCENTRE_CHANNELS, 30, [
    () => ts.softDtwBarycentreAlgorithm(bumps, { solver: { kind: 'gradient' } }),
  ]),
  algorithmRow(() => ts.dtwKMeansAlgorithm(bumps, { nClusters: 2 }), ts.DTW_KMEANS_CHANNELS, 30),
  algorithmRow(() => ts.innovationsAlgorithm([1, 0.5, 0.25, 0.1]), innovationsChannels, 30),
  algorithmRow(() => ts.cointegrationRankAlgorithm(pairs), cointegrationRankChannels, 30),
  algorithmRow(
    () => ts.learnedShapeletsAlgorithm(shapelets, { nShapelets: 1, length: 3 }),
    learnedShapeletsChannels,
    30,
  ),
  algorithmRow(() => ts.stumpAlgorithm(series, 8, { batch: 10 }), diagonalChannels, 30),
  algorithmRow(() => ts.stompAlgorithm(series, 8, { batch: 10 }), diagonalChannels, 30),
  algorithmRow(() => ts.stampAlgorithm(series, 8, { batch: 10 }), diagonalChannels, 30),
  algorithmRow(() => ts.mstumpAlgorithm(channels, 8, { batch: 10 }), mstumpChannels, 30),
  algorithmRow(() => ts.cusumAlgorithm(series), cusumChannels, 30),
  algorithmRow(() => ts.pageHinkleyAlgorithm(series), pageHinkleyChannels, 30),
  algorithmRow(() => ts.stimpAlgorithm(series, { minM: 4, maxM: 8 }), stimpChannels, 30),
  algorithmRow(() => ts.scrumpAlgorithm(series, 8, { percentage: 0.5, batch: 5 }), scrumpChannels, 30),
  algorithmRow(() => ts.flossAlgorithm(ts.stump(history, 8), history, 8, stream), flossChannels, 30),
  algorithmRow(() => ts.etsAlgorithm(series, holtWinters, smoothing), etsChannels, 30),
  algorithmRow(() => ts.stumpiAlgorithm(history, 8, stream), stumpiChannels, 30),
  algorithmRow(() => ts.vecmAlgorithm(ts.vecmProblem(pairs)), vecmChannels, 30),
  algorithmRow(() => ts.garchFilterAlgorithm(series, { p: 1, q: 1 }, garch), garchFilterChannels, 30),
])
