import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { serveStory } from './kit/protocol.ts'
import { epMarginals } from './kit/epMarginals.ts'
import { toFlat } from 'omai-engine/tensor'

export interface DieFrame {
  readonly seen: number
  readonly counts: readonly number[]
  readonly alpha: readonly number[]
  readonly means: readonly number[]
  readonly epMeans: readonly number[] | undefined
  readonly correlationAB: number
}
export interface DieResult {
  readonly values: readonly number[]
  readonly frames: readonly DieFrame[]
  readonly converged: boolean
  readonly maxError: number
}

const values = [0, 2, 1, 0, 2, 0, 1, 1, 2, 0, 0, 1, 2, 0, 1]
const checkpoints = [0, 1, 4, 9, 15]

const model = defineModel('three-outcome spinner', m => {
  const p = m.latent('p', d.dirichlet([1, 1, 1]))
  m.observe('outcome', d.categorical({ probs: p }), m.data('outcome', { dims: ['i'], support: 'count', role: 'response' }))
})

function exact(seen: number, epMeans: readonly number[] | undefined): DieFrame {
  const counts = [0, 1, 2].map(k => values.slice(0, seen).filter(v => v === k).length)
  const alpha = counts.map(n => 1 + n)
  const total = alpha.reduce((a, b) => a + b, 0)
  const correlationAB = -Math.sqrt((alpha[0]! * alpha[1]!) / ((total - alpha[0]!) * (total - alpha[1]!)))
  return { seen, counts, alpha, means: alpha.map(a => a / total), epMeans, correlationAB }
}

function compute(_seed: number, say: (status: string) => void): DieResult {
  const frames: DieFrame[] = [exact(0, undefined)]
  let converged = true
  let maxError = 0
  for (const [index, seen] of checkpoints.slice(1).entries()) {
    say(`Run ${index + 1}/${checkpoints.length - 1} · updating after ${seen} outcomes`)
    const fit = epMarginals(model.bind({ outcome: values.slice(0, seen) }))
    converged &&= fit.converged
    const belief = fit.posterior.marginal('p')
    const epMeans = toFlat(belief.mean())
    const epVariance = toFlat(belief.variance())
    const concentration = epMeans[0]! * (1 - epMeans[0]!) / epVariance[0]! - 1
    const reference = exact(seen, epMeans)
    maxError = Math.max(maxError, ...epMeans.map((mean, i) => Math.abs(mean - reference.means[i]!)))
    frames.push({ seen, counts: reference.counts, means: epMeans, alpha: epMeans.map(mean => mean * concentration), epMeans, correlationAB: -Math.sqrt(epMeans[0]! * epMeans[1]! / ((1 - epMeans[0]!) * (1 - epMeans[1]!))) })
  }
  return { values, frames, converged, maxError }
}

serveStory(self, compute)
