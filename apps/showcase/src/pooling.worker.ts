import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface GaussianBelief { readonly mean: number; readonly sd: number }
export interface PoolingFrame {
  readonly seenA: number
  readonly seenB: number
  readonly separateA: GaussianBelief
  readonly separateB: GaussianBelief
  readonly pooled: GaussianBelief
  readonly converged: boolean
}
export interface PoolingResult { readonly a: readonly number[]; readonly b: readonly number[]; readonly frames: readonly PoolingFrame[] }
const a = [1.1, .8]
const b = [2.9, 3.1, 2.7, 3.0, 2.8, 3.2, 2.9, 3.1]
const checkpoints = [[0, 0], [1, 1], [1, 3], [1, 6], [2, 8]] as const
const prior: GaussianBelief = { mean: 0, sd: 3 }

function separateModel() {
  return defineModel('two independent group means', m => {
    const aRow = m.range('aRow')
    const bRow = m.range('bRow')
    const yA = m.data('yA', { dims: [aRow], role: 'response' })
    const yB = m.data('yB', { dims: [bRow], role: 'response' })
    const meanA = m.latent('meanA', d.normal(0, 3))
    const meanB = m.latent('meanB', d.normal(0, 3))
    m.observe('yA', d.normal(meanA, .6), yA)
    m.observe('yB', d.normal(meanB, .6), yB)
  })
}
function pooledModel() {
  return defineModel('one shared group mean', m => {
    const aRow = m.range('aRow')
    const bRow = m.range('bRow')
    const yA = m.data('yA', { dims: [aRow], role: 'response' })
    const yB = m.data('yB', { dims: [bRow], role: 'response' })
    const mean = m.latent('mean', d.normal(0, 3))
    m.observe('yA', d.normal(mean, .6), yA)
    m.observe('yB', d.normal(mean, .6), yB)
  })
}
function read(bound: Parameters<typeof epRoute>[0], names: readonly string[]) {
  const route = epRoute(bound)
  if (route.via !== 'ep') throw new Error(`No EP route for pooling: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 80, config: { tol: 1e-9 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no group belief')
  const beliefs = names.map(name => { const marginal = posterior.marginal(name); return { mean: Number(toFlat(marginal.mean())[0]), sd: Math.sqrt(Number(toFlat(marginal.variance())[0])) } })
  return { beliefs, converged: run.status === 'converged' }
}
function fitFrame(seenA: number, seenB: number): PoolingFrame {
  if (seenA === 0 && seenB === 0) return { seenA, seenB, separateA: prior, separateB: prior, pooled: prior, converged: true }
  const data = { yA: a.slice(0, seenA), yB: b.slice(0, seenB) }
  const separate = read(separateModel().bind(data), ['meanA', 'meanB'])
  const pooled = read(pooledModel().bind(data), ['mean'])
  return { seenA, seenB, separateA: separate.beliefs[0]!, separateB: separate.beliefs[1]!, pooled: pooled.beliefs[0]!, converged: separate.converged && pooled.converged }
}
serveStory(self, (_seed, say): PoolingResult => ({ a, b, frames: checkpoints.map(([seenA, seenB], i) => { say(`Run ${i + 1}/5 · comparing pooling with ${seenA + seenB} observations`); return fitFrame(seenA, seenB) }) }))
