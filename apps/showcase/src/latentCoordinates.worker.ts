import { epRoute } from 'omai-engine/probprog/inference'
import { alignLatents, fourierFeatures, gplvmFourierModel, simulateGplvm } from 'omai-engine/probprog/models'
import { foldIn, key } from 'omai-engine/random'
import { mul, tensor, toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface LatentFrame { readonly recovered: readonly number[]; readonly spread: readonly number[]; readonly correlation: number; readonly sweeps: number; readonly converged: boolean }
export interface LatentResult { readonly observed: readonly (readonly number[])[]; readonly truth: readonly number[]; readonly frames: readonly LatentFrame[] }
const seed = 2
const points = 20
const outputs = 5
const features = 6
const noise = .1
const data = simulateGplvm(key(seed), { points, coords: 1, outputs, noise })
const observed = toArray(data.y) as number[][]
const truth = toFlat(data.latent)
const waves = fourierFeatures(foldIn(key(seed), 10), { features, coords: 1 })

function fit(say: (message: string) => void): LatentFrame[] {
  const model = gplvmFourierModel({ features, coords: 1, outputs, noise })
  const bound = model.bind({ omega: waves.frequencies, phase: waves.phases, y: observed })
  const route = epRoute(bound)
  if (route.via !== 'ep') throw new Error(`No latent-coordinate EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'live', steps: 100, config: { damping: .5, restarts: 0, tol: 1e-3 } })
  while (run.status === undefined && run.t < 100) { run.advance({ steps: 4 }); say(`EP sweep ${run.t}/100`) }
  const checkpoints = [1, 4, 8, 16, run.t]
  return checkpoints.map(sweeps => {
    const posterior = route.method.posterior?.(run.stateAt(sweeps), run.config)
    if (posterior === undefined) throw new Error(`EP returned no latent-coordinate posterior at sweep ${sweeps}`)
    const aligned = alignLatents(posterior.mean('x'), tensor(truth.map(value => [value])))
    return { recovered: toFlat(aligned.aligned), spread: toFlat(mul(posterior.stddev('x'), aligned.scale)), correlation: Number(toFlat(aligned.correlation)[0]), sweeps, converged: sweeps === run.t && run.status === 'converged' }
  })
}
serveStory(self, (_seed, say): LatentResult => ({ observed, truth, frames: fit(say) }))
