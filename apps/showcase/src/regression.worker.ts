import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

type Kind = 31 | 32 | 33 | 34 | 35
export interface RegressionFrame {
  readonly seen: number
  readonly mean: readonly number[]
  readonly covariance: readonly (readonly number[])[]
  readonly correlation: number
  readonly converged: boolean
  readonly exactDifference: number
  readonly noiseMean?: number
  readonly epNoiseMean?: number
  readonly weightVarianceMean?: number
  readonly weightScaleMean?: number
  readonly noiseScaleMean?: number
  readonly intervalFactor?: number
  readonly outlierChance?: readonly number[]
  readonly ordinaryMean?: readonly number[]
  readonly corruptionMean?: number
  readonly corruptionSd?: number
}
export interface RegressionResult {
  readonly kind: Kind
  readonly design: readonly (readonly number[])[]
  readonly values: readonly number[]
  readonly frames: readonly RegressionFrame[]
  readonly noiseSd: number
  readonly sensorSd?: readonly number[]
  readonly unknownFrames?: readonly RegressionFrame[]
  readonly learnedCorruptionFrames?: readonly RegressionFrame[]
}

const noiseSd = .6
const x1 = [-2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, -1.7, -.8, .3, 1.2, 1.8, -.3, .8]
const noise = [.18, -.27, .12, .29, -.31, .06, -.19, .2, -.04, -.14, .25, -.18, .11, -.06, .08, -.13]
const x2 = [.8, -1.1, 1.3, -.7, 0, 1, -1.2, .5, -.9, -.2, 1.1, -.8, .6, -1.3, .3, .9]
const wiggle = [.06, -.05, .04, -.02, .03, -.06, .05, -.03, .04, -.04, .02, -.05, .03, -.03, .06, -.02]
const robustX = [...x1, -1.9, -1.3, -.7, -.1, .4, 1, 1.6, 2.1]
const robustNoise = [...noise, .11, -.17, .09, -.05, .21, -.1, .16, -.07]
const heteroSd = x1.map((_, i) => i % 2 === 0 ? .25 : 1.5)
const rowsOf = (kind: Kind) => (kind === 35 ? robustX : x1).map((x, i) => kind === 31 || kind === 34 || kind === 35 ? [1, x] : kind === 32 ? [1, x, x2[i]!] : [1, x, x + wiggle[i]!])
const valuesOf = (kind: Kind, rows: readonly (readonly number[])[]) => rows.map((row, i) => kind === 31 || kind === 34 || kind === 35 ? 1 + .8 * row[1]! + (kind === 35 ? robustNoise[i]! : noise[i]! * (kind === 34 ? heteroSd[i]! / .6 : 1)) + (kind === 35 ? i === 5 ? 5 : i === 12 ? -4.5 : i === 19 ? 4 : 0 : 0) : 1 + .8 * row[1]! - .5 * row[2]! + noise[i]!)

function modelOf() {
  return defineModel('Gaussian regression coefficients', m => {
    const row = m.range('row')
    const feature = m.range('feature')
    const design = m.data('design', { dims: [row, feature] })
    const y = m.data('y', { dims: [row] })
    const weights = m.latent('weights', d.normal(0, 3), { dims: [feature] })
    m.observe('y', d.normal(design.matmul(weights), noiseSd), y)
  })
}

function heteroscedasticModel() {
  return defineModel('regression with known unequal noise', m => {
    const row = m.range('row')
    const feature = m.range('feature')
    const design = m.data('design', { dims: [row, feature] })
    const y = m.data('y', { dims: [row] })
    const sd = m.data('sd', { dims: [row] })
    const weights = m.latent('weights', d.normal(0, 3), { dims: [feature] })
    m.observe('y', d.normal(design.matmul(weights), sd), y)
  })
}

function unknownNoiseModel() {
  return defineModel('line with learned coefficient and observation scales', m => {
    const row = m.range('row')
    const feature = m.range('feature')
    const design = m.data('design', { dims: [row, feature] })
    const y = m.data('y', { dims: [row] })
    const noiseScale = m.latent('noiseScale', d.gamma(2, 1))
    const noiseVariance = m.latent('noiseVariance', d.inverseGamma(3, noiseScale))
    const weightScale = m.latent('weightScale', d.gamma(2, 1.1))
    const weightVariance = m.latent('weightVariance', d.inverseGamma(3, weightScale))
    const weights = m.latent('weights', d.normal(0, ops.sqrt(weightVariance)), { dims: [feature] })
    m.observe('y', d.normal(design.matmul(weights), ops.sqrt(noiseVariance)), y)
  })
}

function robustModel() {
  return defineModel('regression with occasional outliers', m => {
    const row = m.range('row')
    const feature = m.range('feature')
    const design = m.data('design', { dims: [row, feature] })
    const y = m.data('y', { dims: [row] })
    const weights = m.latent('weights', d.normal(0, 3), { dims: [feature] })
    m.observe('y', d.normalOutliers(design.matmul(weights), .4, .15, 12), y)
  })
}

function learnedCorruptionModel() {
  return defineModel('regression with learned corruption probability', m => {
    const row = m.range('row')
    const feature = m.range('feature')
    const design = m.data('design', { dims: [row, feature] })
    const y = m.data('y', { dims: [row] })
    const weights = m.latent('weights', d.normal(0, 3), { dims: [feature] })
    const corruption = m.latent('corruption', d.beta(2, 12))
    m.observe('y', d.normalOutliers(design.matmul(weights), .4, corruption, 12), y)
  })
}

// Independent small-matrix Gaussian conditioning, used only to check the engine.
function inverse(matrix: readonly (readonly number[])[]): number[][] {
  const n = matrix.length
  const a = matrix.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => Number(i === j))])
  for (let i = 0; i < n; i++) {
    const pivot = a[i]?.[i] ?? 0
    if (Math.abs(pivot) < 1e-12) throw new Error('singular posterior precision')
    for (let j = 0; j < n * 2; j++) a[i]![j] = a[i]![j]! / pivot
    for (let k = 0; k < n; k++) if (k !== i) {
      const ratio = a[k]![i]!
      for (let j = 0; j < n * 2; j++) a[k]![j] = a[k]![j]! - ratio * a[i]![j]!
    }
  }
  return a.map(row => row.slice(n))
}

function exact(rows: readonly (readonly number[])[], values: readonly number[], size: number, sds: readonly number[]) {
  const precision = Array.from({ length: size }, (_, i) => Array.from({ length: size }, (_, j) => Number(i === j) / 9 + rows.reduce((sum, row, k) => sum + row[i]! * row[j]! / sds[k]! ** 2, 0)))
  const covariance = inverse(precision)
  const h = Array.from({ length: size }, (_, i) => rows.reduce((sum, row, j) => sum + row[i]! * values[j]! / sds[j]! ** 2, 0))
  const mean = covariance.map(row => row.reduce((sum, entry, j) => sum + entry * h[j]!, 0))
  return { mean, covariance }
}

function frame(kind: Kind, seen: number, rows: readonly (readonly number[])[], values: readonly number[], size: number): RegressionFrame {
  const sds = kind === 34 ? heteroSd.slice(0, seen) : Array(seen).fill(noiseSd)
  const prior = exact(rows.slice(0, seen), values.slice(0, seen), size, sds)
  if (seen === 0) return { seen, mean: prior.mean, covariance: prior.covariance, correlation: 0, converged: true, exactDifference: 0 }
  const route = epRoute(kind === 34 ? heteroscedasticModel().bind({ design: rows.slice(0, seen), y: values.slice(0, seen), sd: sds }) : modelOf().bind({ design: rows.slice(0, seen), y: values.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-8 } })
  const belief = route.method.posterior?.(run.state, run.config)?.marginal('weights') as { loc: unknown; covariance(): unknown } | undefined
  if (belief === undefined) throw new Error('EP returned no joint weight belief')
  const mean = toFlat(belief.loc as Parameters<typeof toFlat>[0])
  const covariance = toArray(belief.covariance() as Parameters<typeof toArray>[0]) as number[][]
  const first = size === 2 ? 0 : 1
  const second = size === 2 ? 1 : 2
  const correlation = covariance[first]![second]! / Math.sqrt(covariance[first]![first]! * covariance[second]![second]!)
  const exactDifference = Math.max(...mean.map((v, i) => Math.abs(v - prior.mean[i]!)), ...covariance.flatMap((row, i) => row.map((v, j) => Math.abs(v - prior.covariance[i]![j]!))))
  return { seen, mean, covariance, correlation, converged: run.status === 'converged', exactDifference }
}

function unknownFrame(seen: number, rows: readonly (readonly number[])[], values: readonly number[]): RegressionFrame {
  if (seen === 0) return { seen, mean: [0, 0], covariance: [[1 / 1.1, 0], [0, 1 / 1.1]], correlation: 0, converged: true, exactDifference: 0, noiseMean: 1, noiseScaleMean: 2, weightVarianceMean: 1 / 1.1, weightScaleMean: 2 / 1.1 }
  const route = epRoute(unknownNoiseModel().bind({ design: rows.slice(0, seen), y: values.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No EP route for unknown noise: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-8 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no unknown-noise posterior')
  const weightBelief = posterior.marginal('weights')
  const mean = toFlat(weightBelief.mean())
  const marginalVariances = toFlat(weightBelief.variance())
  const covariance = marginalVariances.map((v, i) => marginalVariances.map((_, j) => i === j ? v : 0))
  const noiseMean = Number(toFlat(posterior.marginal('noiseVariance').mean())[0])
  const noiseScaleMean = Number(toFlat(posterior.marginal('noiseScale').mean())[0])
  const weightVarianceMean = Number(toFlat(posterior.marginal('weightVariance').mean())[0])
  const weightScaleMean = Number(toFlat(posterior.marginal('weightScale').mean())[0])
  return { seen, mean, covariance, correlation: covariance[0]![1]! / Math.sqrt(covariance[0]![0]! * covariance[1]![1]!), converged: run.status === 'converged', exactDifference: 0, noiseMean, noiseScaleMean, weightVarianceMean, weightScaleMean }
}

const density = (y: number, mean: number, sd: number) => Math.exp(-.5 * ((y - mean) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI))
function robustReference(rows: readonly (readonly number[])[], values: readonly number[]) {
  const cells: { b0: number; b1: number; logp: number; outlier: number[] }[] = []
  for (let i = 0; i <= 160; i++) for (let j = 0; j <= 160; j++) {
    const b0 = -3 + i * .05
    const b1 = -2 + j * .0375
    const outlier: number[] = []
    let logp = -.5 * (b0 * b0 + b1 * b1) / 9
    for (let k = 0; k < rows.length; k++) {
      const prediction = b0 + b1 * rows[k]![1]!
      const narrow = .85 * density(values[k]!, prediction, .4)
      const wide = .15 * density(values[k]!, prediction, 4.8)
      logp += Math.log(narrow + wide)
      outlier.push(wide / (narrow + wide))
    }
    cells.push({ b0, b1, logp, outlier })
  }
  const top = Math.max(...cells.map(c => c.logp))
  const weights = cells.map(c => Math.exp(c.logp - top))
  const total = weights.reduce((a, b) => a + b, 0)
  const mean = [0, 1].map(axis => cells.reduce((sum, c, i) => sum + weights[i]! * (axis === 0 ? c.b0 : c.b1), 0) / total)
  const covariance = [0, 1].map(a => [0, 1].map(b => cells.reduce((sum, c, i) => sum + weights[i]! * ((a === 0 ? c.b0 : c.b1) - mean[a]!) * ((b === 0 ? c.b0 : c.b1) - mean[b]!), 0) / total))
  const outlierChance = rows.map((_, k) => cells.reduce((sum, c, i) => sum + weights[i]! * c.outlier[k]!, 0) / total)
  return { mean, covariance, outlierChance }
}

function robustFrame(seen: number, rows: readonly (readonly number[])[], values: readonly number[]): RegressionFrame {
  if (seen === 0) return { seen, mean: [0, 0], covariance: [[9, 0], [0, 9]], correlation: 0, converged: true, exactDifference: 0, outlierChance: [] }
  const bound = robustModel().bind({ design: rows.slice(0, seen), y: values.slice(0, seen) })
  const route = epRoute(bound)
  if (route.via !== 'ep') throw new Error(`No EP route for robust regression: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-7 } })
  const belief = route.method.posterior?.(run.state, run.config)?.marginal('weights') as { loc: unknown; covariance(): unknown } | undefined
  if (belief === undefined) throw new Error('EP returned no robust weight belief')
  const mean = toFlat(belief.loc as Parameters<typeof toFlat>[0])
  const covariance = toArray(belief.covariance() as Parameters<typeof toArray>[0]) as number[][]
  const reference = robustReference(rows.slice(0, seen), values.slice(0, seen))
  const ordinaryMean = exact(rows.slice(0, seen), values.slice(0, seen), 2, Array(seen).fill(.4)).mean
  const exactDifference = Math.max(...mean.map((v, i) => Math.abs(v - reference.mean[i]!)), ...covariance.flatMap((row, i) => row.map((v, j) => Math.abs(v - reference.covariance[i]![j]!))))
  return { seen, mean, covariance, correlation: covariance[0]![1]! / Math.sqrt(covariance[0]![0]! * covariance[1]![1]!), converged: run.status === 'converged', exactDifference, outlierChance: reference.outlierChance, ordinaryMean }
}

function learnedCorruptionFrame(seen: number, rows: readonly (readonly number[])[], values: readonly number[]): RegressionFrame {
  if (seen === 0) return { seen, mean: [0, 0], covariance: [[9, 0], [0, 9]], correlation: 0, converged: true, exactDifference: 0, corruptionMean: 2 / 14, corruptionSd: Math.sqrt(24 / (14 * 14 * 15)), outlierChance: [] }
  const route = epRoute(learnedCorruptionModel().bind({ design: rows.slice(0, seen), y: values.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No EP route for learned corruption: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-7 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no learned-corruption posterior')
  const weights = posterior.marginal('weights')
  const mean = toFlat(weights.mean())
  const variances = toFlat(weights.variance())
  const covariance = variances.map((v, i) => variances.map((_, j) => i === j ? v : 0))
  const corruption = posterior.marginal('corruption')
  const corruptionMean = Number(toFlat(corruption.mean())[0])
  const corruptionSd = Math.sqrt(Number(toFlat(corruption.variance())[0]))
  const outlierChance = rows.slice(0, seen).map((row, i) => {
    const prediction = row[0]! * mean[0]! + row[1]! * mean[1]!
    const narrow = (1 - corruptionMean) * density(values[i]!, prediction, .4)
    const wide = corruptionMean * density(values[i]!, prediction, 4.8)
    return wide / (narrow + wide)
  })
  return { seen, mean, covariance, correlation: 0, converged: run.status === 'converged', exactDifference: 0, corruptionMean, corruptionSd, outlierChance }
}

function compute(kind: Kind, say: (status: string) => void): RegressionResult {
  const design = rowsOf(kind)
  const values = valuesOf(kind, design)
  const checkpoints = kind === 31 ? [0, 1, 3, 6, 10] : kind === 32 ? [0, 3, 5, 8, 12] : kind === 33 ? [0, 4, 8, 12, 16] : kind === 34 ? [0, 2, 4, 8, 12] : [0, 5, 9, 16, 24]
  const size = kind === 31 || kind === 34 || kind === 35 ? 2 : 3
  const frames = checkpoints.map((seen, i) => { say(`Run ${i + 1}/${checkpoints.length} · fitting ${seen} observations`); return kind === 35 ? robustFrame(seen, design, values) : frame(kind, seen, design, values, size) })
  const unknownFrames = kind === 31 ? checkpoints.map((seen, i) => { say(`Run ${i + 1}/${checkpoints.length} · inferring noise after ${seen} observations`); return unknownFrame(seen, design, values) }) : undefined
  const learnedCorruptionFrames = kind === 35 ? checkpoints.map((seen, i) => { say(`Run ${i + 1}/${checkpoints.length} · learning corruption after ${seen} observations`); return learnedCorruptionFrame(seen, design, values) }) : undefined
  return { kind, design, values, frames, noiseSd, ...(kind === 34 ? { sensorSd: heteroSd } : {}), ...(unknownFrames === undefined ? {} : { unknownFrames }), ...(learnedCorruptionFrames === undefined ? {} : { learnedCorruptionFrames }) }
}

serveStory(self, (seed, say) => compute(seed as Kind, say))
