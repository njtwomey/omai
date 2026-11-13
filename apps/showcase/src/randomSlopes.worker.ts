import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface Effect { readonly mean: number; readonly sd: number }
export interface GroupLine { readonly intercept: Effect; readonly slope: Effect }
export interface RandomSlopesFrame {
  readonly counts: readonly number[]
  readonly groups: readonly GroupLine[]
  readonly populationIntercept: Effect
  readonly populationSlope: Effect
  readonly interceptPrecision: Effect
  readonly slopePrecision: Effect
  readonly converged: boolean
  readonly sweeps: number
}
export interface RandomSlopesResult { readonly x: readonly (readonly number[])[]; readonly y: readonly (readonly number[])[]; readonly frames: readonly RandomSlopesFrame[] }
const x = [[-1, 1, .5], [-1, -.5, 0, .5, 1], [-1, -.5, 0, .5, 1], [-1, -.5, 0, .5, 1]]
const truth = [[.9, 1.2], [.2, .4], [-.4, -.2], [1, .8]]
const noise = [[.12, -.1, .06], [.06, -.09, .1, -.08, .07], [-.1, .08, -.06, .09, -.04], [.05, -.07, .08, -.1, .04]]
const y = x.map((xs, g) => xs.map((value, i) => truth[g]![0]! + truth[g]![1]! * value + noise[g]![i]!))
const checkpoints = [[0, 0, 0, 0], [2, 2, 2, 2], [2, 4, 4, 4], [2, 5, 5, 5], [3, 5, 5, 5]] as const

function randomSlopesModel() {
  return defineModel('group-specific intercepts and slopes', m => {
    const populationIntercept = m.latent('populationIntercept', d.normal(0, 3))
    const populationSlope = m.latent('populationSlope', d.normal(0, 3))
    const interceptPrecision = m.latent('interceptPrecision', d.gamma(2, 2))
    const slopePrecision = m.latent('slopePrecision', d.gamma(2, 2))
    for (let g = 0; g < 4; g++) {
      const row = m.range(`row${g}`)
      const input = m.data(`x${g}`, { dims: [row], role: 'covariate' })
      const observed = m.data(`y${g}`, { dims: [row], role: 'response' })
      const intercept = m.latent(`intercept${g}`, d.normal(populationIntercept, ops.div(1, ops.sqrt(interceptPrecision))))
      const slope = m.latent(`slope${g}`, d.normal(populationSlope, ops.div(1, ops.sqrt(slopePrecision))))
      m.observe(`y${g}`, d.normal(intercept.add(slope.mul(input)), .35), observed)
    }
  })
}
function fitFrame(counts: readonly number[]): RandomSlopesFrame {
  if (counts.every(count => count === 0)) {
    const priorEffect = { mean: 0, sd: Math.sqrt(11) }
    return { counts, groups: Array.from({ length: 4 }, () => ({ intercept: priorEffect, slope: priorEffect })), populationIntercept: { mean: 0, sd: 3 }, populationSlope: { mean: 0, sd: 3 }, interceptPrecision: { mean: 1, sd: Math.SQRT1_2 }, slopePrecision: { mean: 1, sd: Math.SQRT1_2 }, converged: true, sweeps: 0 }
  }
  const data = Object.fromEntries(counts.flatMap((count, g) => [[`x${g}`, x[g]!.slice(0, count)], [`y${g}`, y[g]!.slice(0, count)]]))
  const route = epRoute(randomSlopesModel().bind(data))
  if (route.via !== 'ep') throw new Error(`No EP route for group-specific slopes: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 180, config: { tol: 1e-7 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no group posterior')
  const read = (name: string): Effect => { const marginal = posterior.marginal(name); return { mean: Number(toFlat(marginal.mean())[0]), sd: Math.sqrt(Number(toFlat(marginal.variance())[0])) } }
  const groups = Array.from({ length: 4 }, (_, g) => ({ intercept: read(`intercept${g}`), slope: read(`slope${g}`) }))
  return { counts, groups, populationIntercept: read('populationIntercept'), populationSlope: read('populationSlope'), interceptPrecision: read('interceptPrecision'), slopePrecision: read('slopePrecision'), converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): RandomSlopesResult => ({ x, y, frames: checkpoints.map((counts, i) => { say(`Run ${i + 1}/5 · learning group slopes from ${counts.reduce<number>((a, b) => a + b, 0)} readings`); return fitFrame(counts) }) }))
