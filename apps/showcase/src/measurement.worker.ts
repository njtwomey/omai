import { gamma, normal, studentT } from 'omai-engine/dists'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { serveStory } from './kit/protocol.ts'
import { epMarginals } from './kit/epMarginals.ts'

type Kind = 25 | 26 | 27 | 28
export interface MeasurementFrame {
  readonly seen: number
  readonly mean: number
  readonly sd: number
  readonly epMean: number | undefined
  readonly curve: readonly number[]
  readonly compareCurve?: readonly number[]
  readonly noiseMean?: number
  readonly epNoiseMean?: number
  readonly precision: number
}
export interface MeasurementResult {
  readonly kind: Kind
  readonly values: readonly number[]
  readonly exposures?: readonly number[]
  readonly sensorSd?: readonly number[]
  readonly grid: readonly number[]
  readonly frames: readonly MeasurementFrame[]
  readonly converged: boolean
  readonly maxDifference: number
}

const readings = [11.3, 10.7, 9.8, 10.9, 11.1]
const sensorValues = [10.2, 13.2, 9.7, 8.6, 10.1]
const sensorSd = [.3, 2.5, 1, 3, .5]
const counts = [3, 7, 1, 5]
const exposures = [1, 2, .5, 2]
const gridOf = (lo: number, hi: number) => Array.from({ length: 241 }, (_, i) => lo + i * (hi - lo) / 240)

const measurementModel = defineModel('measure an unknown quantity', m => {
  const x = m.latent('x', d.normal(10, 4))
  m.observe('reading', d.normal(x, 1.5), m.data('reading', { dims: ['i'], role: 'response' }))
})

const uncertainNoiseModel = defineModel('quantity and unknown noise', m => {
  const sigma2 = m.latent('sigma2', d.inverseGamma(2, 2))
  const x = m.latent('x', d.normal(10, ops.sqrt(ops.div(sigma2, .3))))
  m.observe('reading', d.normal(x, ops.sqrt(sigma2)), m.data('reading', { dims: ['i'], role: 'response' }))
})

function sensorModel(seen: number) {
  return defineModel(`unequal sensors ${seen}`, m => {
    const x = m.latent('x', d.normal(10, 4))
    for (let i = 0; i < seen; i++) m.observe(`sensor${i}`, d.normal(x, sensorSd[i]!), m.data(`sensor${i}`, { role: 'response' }))
  })
}

const rateModel = defineModel('event rate with exposure', m => {
  const rate = m.latent('rate', d.gamma(2, 1))
  const exposure = m.data('exposure', { dims: ['i'] })
  m.observe('count', d.poisson(ops.mul(rate, exposure)), m.data('count', { dims: ['i'], support: 'count', role: 'response' }))
})

function exact(kind: Kind, seen: number, grid: readonly number[], epMean: number | undefined, epNoiseMean?: number): MeasurementFrame {
  if (kind === 25 || kind === 27) {
    const ys = kind === 25 ? readings : sensorValues
    const sds = kind === 25 ? ys.map(() => 1.5) : sensorSd
    const priorPrecision = 1 / 16
    const precision = priorPrecision + ys.slice(0, seen).reduce((sum, _, i) => sum + 1 / sds[i]! ** 2, 0)
    const mean = (10 * priorPrecision + ys.slice(0, seen).reduce((sum, y, i) => sum + y / sds[i]! ** 2, 0)) / precision
    const sd = Math.sqrt(1 / precision)
    return { seen, mean, sd, epMean, curve: toFlat(normal(mean, sd).prob(grid)), precision }
  }
  if (kind === 28) {
    const shape = 2 + counts.slice(0, seen).reduce((a, b) => a + b, 0)
    const rate = 1 + exposures.slice(0, seen).reduce((a, b) => a + b, 0)
    return { seen, mean: shape / rate, sd: Math.sqrt(shape) / rate, epMean, curve: toFlat(gamma(shape, rate).prob(grid)), precision: rate }
  }
  const ys = readings.slice(0, seen)
  const n = ys.length
  const bar = n ? ys.reduce((a, b) => a + b, 0) / n : 10
  const kappa = .3 + n
  const m = (.3 * 10 + n * bar) / kappa
  const a = 2 + n / 2
  const b = 2 + ys.reduce((sum, y) => sum + (y - bar) ** 2, 0) / 2 + .3 * n * (bar - 10) ** 2 / (2 * kappa)
  const noiseMean = b / (a - 1)
  const centreScale = Math.sqrt(b / (a * kappa))
  const centreSd = Math.sqrt(b / ((a - 1) * kappa))
  return { seen, mean: m, sd: centreSd, epMean, noiseMean, ...(epNoiseMean === undefined ? {} : { epNoiseMean }), precision: kappa, curve: toFlat(studentT(2 * a, m, centreScale).prob(grid)) }
}

function compute(kind: Kind, say: (status: string) => void): MeasurementResult {
  const grid = kind === 28 ? gridOf(.025, 8) : kind === 26 ? gridOf(4, 18) : gridOf(6, 15)
  const values = kind === 27 ? sensorValues : kind === 28 ? counts : readings
  const checkpoints = kind === 28 ? [0, 1, 2, 3, 4] : [0, 1, 2, 3, 5]
  const frames: MeasurementFrame[] = [exact(kind, 0, grid, undefined)]
  let converged = true
  let maxDifference = 0
  for (const [index, seen] of checkpoints.slice(1).entries()) {
    say(`Run ${index + 1}/${checkpoints.length - 1} · incorporating ${seen} readings`)
    const fit = kind === 25 ? epMarginals(measurementModel.bind({ reading: readings.slice(0, seen) }))
      : kind === 26 ? epMarginals(uncertainNoiseModel.bind({ reading: readings.slice(0, seen) }))
      : kind === 27 ? epMarginals(sensorModel(seen).bind(Object.fromEntries(sensorValues.slice(0, seen).map((v, i) => [`sensor${i}`, v]))))
      : epMarginals(rateModel.bind({ count: counts.slice(0, seen), exposure: exposures.slice(0, seen) }))
    converged &&= fit.converged
    const belief = fit.posterior.marginal(kind === 28 ? 'rate' : 'x')
    const epMean = Number(toFlat(belief.mean())[0])
    const epSd = Math.sqrt(Number(toFlat(belief.variance())[0]))
    const epNoiseMean = kind === 26 ? Number(toFlat(fit.posterior.marginal('sigma2').mean())[0]) : undefined
    const reference = exact(kind, seen, grid, epMean, epNoiseMean)
    maxDifference = Math.max(maxDifference, Math.abs(epMean - reference.mean))
    if (reference.noiseMean !== undefined && epNoiseMean !== undefined) maxDifference = Math.max(maxDifference, Math.abs(reference.noiseMean - epNoiseMean))
    frames.push({ ...reference, mean: epMean, sd: epSd, curve: toFlat(belief.prob(grid)), ...(epNoiseMean === undefined ? {} : { noiseMean: epNoiseMean, epNoiseMean }), ...(kind === 26 ? { compareCurve: reference.curve } : {}) })
  }
  return { kind, values, ...(kind === 27 ? { sensorSd } : {}), ...(kind === 28 ? { exposures } : {}), grid, frames, converged, maxDifference }
}

serveStory(self, (seed, say) => compute(seed as Kind, say))
