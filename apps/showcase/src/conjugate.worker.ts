import { beta, gamma } from 'omai-engine/dists'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { serveStory } from './kit/protocol.ts'
import { epMarginals } from './kit/epMarginals.ts'

export interface ConjugateFrame {
  readonly seen: number
  readonly means: readonly number[]
  readonly sds: readonly number[]
  readonly epMeans: readonly number[] | undefined
  readonly curves: readonly (readonly number[])[]
}
export interface ConjugateResult {
  readonly kind: 8 | 9 | 10
  readonly values: readonly number[]
  readonly grid: readonly number[]
  readonly frames: readonly ConjugateFrame[]
  readonly labels: readonly string[]
  readonly converged: boolean
  readonly maxError: number
}

const configs = {
  8: { values: [1, 1, 0, 1, 1, 0, 1], labels: ['chance of heads'], grid: Array.from({ length: 151 }, (_, i) => (i + 0.5) / 151) },
  9: { values: [3, 5, 2, 4], labels: ['events per interval'], grid: Array.from({ length: 151 }, (_, i) => (i + 0.5) * 0.06) },
  10: { values: [0, 2, 1, 0, 2, 0, 1], labels: ['face A', 'face B', 'face C'], grid: Array.from({ length: 151 }, (_, i) => (i + 0.5) / 151) },
} as const

function modelOf(kind: 8 | 9 | 10) {
  if (kind === 8) return defineModel('beta-bernoulli showcase', m => {
    const p = m.latent('p', d.beta(2, 2))
    m.observe('y', d.bernoulli({ probs: p }), m.data('y', { dims: ['i'], support: 'binary', role: 'response' }))
  })
  if (kind === 9) return defineModel('gamma-poisson showcase', m => {
    const rate = m.latent('rate', d.gamma(2, 1))
    m.observe('y', d.poisson(rate), m.data('y', { dims: ['i'], support: 'count', role: 'response' }))
  })
  return defineModel('dirichlet-categorical showcase', m => {
    const p = m.latent('p', d.dirichlet([1, 1, 1]))
    m.observe('y', d.categorical({ probs: p }), m.data('y', { dims: ['i'], support: 'count', role: 'response' }))
  })
}

function exact(kind: 8 | 9 | 10, values: readonly number[], grid: readonly number[]): Omit<ConjugateFrame, 'seen' | 'epMeans'> {
  if (kind === 8) {
    const a = 2 + values.filter(v => v === 1).length
    const b = 2 + values.filter(v => v === 0).length
    return { means: [a / (a + b)], sds: [Math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))], curves: [toFlat(beta(a, b).prob(grid))] }
  }
  if (kind === 9) {
    const shape = 2 + values.reduce((sum, v) => sum + v, 0)
    const rate = 1 + values.length
    return { means: [shape / rate], sds: [Math.sqrt(shape) / rate], curves: [toFlat(gamma(shape, rate).prob(grid))] }
  }
  const counts = [0, 1, 2].map(c => values.filter(v => v === c).length)
  const alpha = counts.map(c => 1 + c)
  const total = alpha.reduce((a, b) => a + b, 0)
  return {
    means: alpha.map(a => a / total),
    sds: alpha.map(a => Math.sqrt(a * (total - a) / (total ** 2 * (total + 1)))),
    curves: alpha.map(a => toFlat(beta(a, total - a).prob(grid))),
  }
}

function compute(seed: number, say: (sentence: string) => void): ConjugateResult {
  if (seed !== 8 && seed !== 9 && seed !== 10) throw new Error('Unknown conjugate lesson')
  const kind = seed
  const config = configs[kind]
  const values = [...config.values]
  const grid = [...config.grid]
  const model = modelOf(kind)
  const frames: ConjugateFrame[] = [{ seen: 0, ...exact(kind, [], grid), epMeans: undefined }]
  let converged = true
  let maxError = 0
  for (let i = 1; i <= values.length; i++) {
    say(`Updating after observation ${i} of ${values.length}`)
    const observed = values.slice(0, i)
    const run = epMarginals(model.bind({ y: observed }))
    converged &&= run.converged
    const answer = exact(kind, observed, grid)
    const belief = run.posterior.marginal(kind === 9 ? 'rate' : 'p')
    const epMeans = toFlat(belief.mean())
    const epVariances = toFlat(belief.variance())
    const epSds = epVariances.map(Math.sqrt)
    const curves = kind === 9 ? [toFlat(gamma(epMeans[0]! ** 2 / epVariances[0]!, epMeans[0]! / epVariances[0]!).prob(grid))] : epMeans.map((mean, j) => {
      const concentration = mean * (1 - mean) / epVariances[j]! - 1
      return toFlat(beta(mean * concentration, (1 - mean) * concentration).prob(grid))
    })
    maxError = Math.max(maxError, ...epMeans.map((mean, j) => Math.abs(mean - (answer.means[j] ?? 0))))
    frames.push({ seen: i, means: epMeans, sds: epSds, curves, epMeans })
  }
  return { kind, values, grid, frames, labels: [...config.labels], converged, maxError }
}

serveStory(self, compute)
