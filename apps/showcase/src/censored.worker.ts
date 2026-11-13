import type { MultivariateNormal } from 'omai-engine/dists'
import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface CensoredFrame {
  readonly seen: number
  readonly mean: readonly number[]
  readonly covariance: readonly (readonly number[])[]
  readonly dropMean: readonly number[]
  readonly dropCovariance: readonly (readonly number[])[]
  readonly converged: boolean
  readonly censored: number
}
export interface CensoredResult {
  readonly x: readonly number[]
  readonly reported: readonly (number | null)[]
  readonly limit: number
  readonly frames: readonly CensoredFrame[]
}

const x = [-2.2, -1.9, -1.7, -1.5, -1.2, -1, -.8, -.5, -.3, -.1, .1, .3, .5, .8, 1.1, 1.4, 1.8, 2.1]
const noise = [.12, -.18, .16, -.11, .1, -.2, .06, -.09, .17, -.05, .13, -.14, .1, -.12, .07, -.1, .11, -.04]
const limit = -.1
const reported = x.map((value, i) => { const measured = 1 + .8 * value + noise[i]!; return measured < limit ? null : measured })
const checkpoints = [0, 5, 8, 13, 18]

function censoredModel() {
  return defineModel('linear regression with detection limits', m => {
    const measuredRow = m.range('measuredRow')
    const censoredRow = m.range('censoredRow')
    const feature = m.range('feature')
    const measuredDesign = m.data('measuredDesign', { dims: [measuredRow, feature] })
    const measuredY = m.data('measuredY', { dims: [measuredRow], role: 'response' })
    const censoredDesign = m.data('censoredDesign', { dims: [censoredRow, feature] })
    const censoredFlag = m.data('censoredFlag', { dims: [censoredRow], support: 'binary', role: 'response' })
    const weights = m.latent('weights', d.normal(0, 3), { dims: [feature] })
    m.observe('measuredY', d.normal(measuredDesign.matmul(weights), .35), measuredY)
    const belowChance = ops.probit(ops.div(ops.sub(limit, censoredDesign.matmul(weights)), .35))
    m.observe('censoredFlag', d.bernoulli({ probs: belowChance }), censoredFlag)
  })
}

function observedOnlyModel() {
  return defineModel('linear regression after dropping limits', m => {
    const row = m.range('row')
    const feature = m.range('feature')
    const design = m.data('design', { dims: [row, feature] })
    const y = m.data('y', { dims: [row], role: 'response' })
    const weights = m.latent('weights', d.normal(0, 3), { dims: [feature] })
    m.observe('y', d.normal(design.matmul(weights), .35), y)
  })
}

function readWeights(bound: Parameters<typeof epRoute>[0]) {
  const route = epRoute(bound)
  if (route.via !== 'ep') throw new Error(`No EP route for censored regression: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 150, config: { tol: 1e-8 } })
  const belief = route.method.posterior?.(run.state, run.config)?.marginal('weights') as MultivariateNormal | undefined
  if (belief === undefined) throw new Error('EP returned no regression coefficients')
  return { mean: toFlat(belief.loc), covariance: toArray(belief.covariance()) as number[][], converged: run.status === 'converged' }
}

function fitFrame(seen: number): CensoredFrame {
  if (seen === 0) return { seen, mean: [0, 0], covariance: [[9, 0], [0, 9]], dropMean: [0, 0], dropCovariance: [[9, 0], [0, 9]], converged: true, censored: 0 }
  const entries = x.slice(0, seen).map((value, i) => ({ x: value, y: reported[i] }))
  const measured = entries.filter((entry): entry is { x: number; y: number } => entry.y !== null && entry.y !== undefined)
  const censored = entries.filter(entry => entry.y === null)
  const design = (items: readonly { x: number }[]) => items.map(entry => [1, entry.x])
  const all = readWeights(censoredModel().bind({ measuredDesign: design(measured), measuredY: measured.map(entry => entry.y), censoredDesign: design(censored), censoredFlag: censored.map(() => 1) }))
  const dropped = readWeights(observedOnlyModel().bind({ design: design(measured), y: measured.map(entry => entry.y) }))
  return { seen, mean: all.mean, covariance: all.covariance, dropMean: dropped.mean, dropCovariance: dropped.covariance, converged: all.converged && dropped.converged, censored: censored.length }
}

serveStory(self, (_seed, say): CensoredResult => ({ x, reported, limit, frames: checkpoints.map((seen, i) => { say(`Run ${i + 1}/5 · incorporating ${seen} readings or limits`); return fitFrame(seen) }) }))
