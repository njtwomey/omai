import type { MultivariateNormal } from 'omai-engine/dists'
import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

type Kind = 36 | 37
export interface ClassificationFrame {
  readonly seen: number
  readonly mean: readonly number[]
  readonly covariance: readonly (readonly number[])[]
  readonly converged: boolean
  readonly sweeps: number
}
export interface ClassificationResult {
  readonly kind: Kind
  readonly x: readonly number[]
  readonly y: readonly number[]
  readonly frames: readonly ClassificationFrame[]
  readonly comparisonFrames?: readonly ClassificationFrame[]
}

const x = [-2.2, -1.8, -1.5, -1.3, -1.1, -.9, -.7, -.5, -.3, -.1, .1, .3, .5, .7, .9, 1.1, 1.3, 1.5, 1.8, 2.2]
const y = [0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1]
const checkpoints = [0, 4, 8, 14, 20]

function classificationModel(kind: Kind) {
  return defineModel(kind === 36 ? 'logistic regression' : 'probit regression', m => {
    const row = m.range('row')
    const feature = m.range('feature')
    const design = m.data('design', { dims: [row, feature] })
    const observed = m.data('observed', { dims: [row], support: 'binary' })
    const weights = m.latent('weights', d.normal(0, 2), { dims: [feature] })
    const score = design.matmul(weights)
    m.observe('observed', kind === 36 ? d.bernoulli({ logits: score }) : d.bernoulli({ probs: ops.probit(score) }), observed)
  })
}

const priorFrame: ClassificationFrame = { seen: 0, mean: [0, 0], covariance: [[4, 0], [0, 4]], converged: true, sweeps: 0 }
function fitFrame(kind: Kind, seen: number): ClassificationFrame {
    const route = epRoute(classificationModel(kind).bind({ design: x.slice(0, seen).map(value => [1, value]), observed: y.slice(0, seen) }))
    if (route.via !== 'ep') throw new Error(`No EP route for classification: ${route.verdict.reason}`)
    const run = session(route.method, { mode: 'eager', steps: 150, config: { tol: 1e-8 } })
    const belief = route.method.posterior?.(run.state, run.config)?.marginal('weights') as MultivariateNormal | undefined
    if (belief === undefined) throw new Error('EP returned no joint classifier belief')
    return { seen, mean: toFlat(belief.loc), covariance: toArray(belief.covariance()) as number[][], converged: run.status === 'converged', sweeps: run.t }
}
function compute(kind: Kind, say: (status: string) => void): ClassificationResult {
  const frames: ClassificationFrame[] = [priorFrame]
  const comparisonFrames: ClassificationFrame[] = [priorFrame]
  for (const [index, seen] of checkpoints.slice(1).entries()) {
    say(`Run ${index + 1}/4 · passing ${seen} labels through EP`)
    frames.push(fitFrame(kind, seen))
    if (kind === 37) comparisonFrames.push(fitFrame(36, seen))
  }
  return { kind, x, y, frames, ...(kind === 37 ? { comparisonFrames } : {}) }
}

serveStory(self, (seed, say) => compute(seed as Kind, say))
