import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface MulticlassFrame {
  readonly seen: number
  readonly mean: readonly number[]
  readonly covariance: readonly (readonly number[])[]
  readonly converged: boolean
  readonly sweeps: number
}
export interface MulticlassResult {
  readonly x: readonly number[]
  readonly y: readonly number[]
  readonly frames: readonly MulticlassFrame[]
}
const x = [-2.2, -1.9, -1.7, -1.5, -1.2, -1, -.8, -.5, -.2, 0, .2, .5, .8, 1, 1.2, 1.5, 1.8, 2.1]
const y = [0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 2, 2]
const checkpoints = [0, 4, 8, 13, 18]

function multiclassModel() {
  return defineModel('three-class softmax regression', m => {
    const row = m.range('row')
    const cls = m.range('class', { size: 3 })
    const x = m.data('x', { dims: [row], role: 'covariate' })
    const y = m.data('y', { dims: [row], support: 'count', role: 'response' })
    const weights = m.latent('weights', d.multivariateNormal([0, 0, 0], { covariance: [[4, 0, 0], [0, 4, 0], [0, 0, 4]] }), { dims: [cls] })
    const logits = x.mul(weights)
    m.observe('y', d.categorical({ logits }, { over: cls }), y)
  })
}

function fitFrame(seen: number): MulticlassFrame {
  if (seen === 0) return { seen, mean: [0, 0, 0], covariance: [[4, 0, 0], [0, 4, 0], [0, 0, 4]], converged: true, sweeps: 0 }
  const route = epRoute(multiclassModel().bind({ x: x.slice(0, seen), y: y.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No EP route for three-class regression: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 160, config: { tol: 1e-8 } })
  const belief = route.method.posterior?.(run.state, run.config)?.marginal('weights')
  if (belief === undefined) throw new Error('EP returned no class-weight belief')
  const mean = toFlat(belief.mean())
  const joint = belief as unknown as { covariance?: () => unknown }
  const covariance = typeof joint.covariance === 'function' ? toArray(joint.covariance() as Parameters<typeof toArray>[0]) as number[][] : toFlat(belief.variance()).map((v, i, all) => all.map((_, j) => i === j ? v : 0))
  return { seen, mean, covariance, converged: run.status === 'converged', sweeps: run.t }
}

serveStory(self, (_seed, say): MulticlassResult => {
  const frames = checkpoints.map((seen, i) => { say(`Run ${i + 1}/5 · inferring three class scores from ${seen} labels`); return fitFrame(seen) })
  return { x, y, frames }
})
