import { gpClassifier } from 'omai-engine/gp'
import { rbfKernel, scaleKernel } from 'omai-engine/kernels'
import { key } from 'omai-engine/random'
import { linspace, meshgrid, reshape, sqrt, stack, take, toArray, toFlat } from 'omai-engine/tensor'
import { serveStory } from './kit/protocol.ts'
import { drawPoints, EXTENT, shuffled } from './stories/where-is-the-boundary/data.ts'

export interface GpClassificationFrame { readonly seen: number; readonly probability: readonly (readonly number[])[]; readonly scoreSd: readonly (readonly number[])[]; readonly accuracy: number; readonly updates: number; readonly converged: boolean }
export interface GpClassificationResult { readonly x: readonly (readonly number[])[]; readonly y: readonly number[]; readonly xs: readonly number[]; readonly ys: readonly number[]; readonly frames: readonly GpClassificationFrame[] }
const size = 41
const xs = toFlat(linspace(EXTENT.x[0], EXTENT.x[1], size))
const ys = toFlat(linspace(EXTENT.y[0], EXTENT.y[1], size))
const cells = stack(meshgrid([xs, ys]).map(grid => reshape(grid, [-1])), 1)

function fit(x: readonly (readonly number[])[], y: readonly number[], seen: number, seed: number): GpClassificationFrame {
  const smooth = scaleKernel(rbfKernel({ lengthScale: 1 }), 4)
  const model = gpClassifier.with({ method: 'ep', likelihood: 'probit', kernel: smooth, optimise: false })
  const data = { x: x.slice(0, seen).map(row => [...row]), y: y.slice(0, seen) }
  const run = model.session(data, { key: key(seed) })
  run.advance()
  const fitted = run.fittedAt(run.t)
  const probability = reshape(take(fitted.predictProba(cells), 1, 1), [size, size])
  const scoreSd = sqrt(reshape(fitted.latent(cells).variance, [size, size]))
  const predictions = toFlat(fitted.predict(data.x))
  const accuracy = predictions.filter((value, i) => value === data.y[i]).length / seen
  return { seen, probability: toArray(probability) as number[][], scoreSd: toArray(scoreSd) as number[][], accuracy, updates: run.t, converged: run.status === 'converged' }
}
serveStory(self, (seed, say): GpClassificationResult => {
  const data = shuffled(drawPoints(40), seed)
  const x = data.x.map(row => [...row])
  const y = [...data.y]
  return { x, y, xs, ys, frames: [6, 12, 20, 30, 40].map((seen, i) => { say(`Run ${i + 1}/5 · EP GP classifier with ${seen} labelled points`); return fit(x, y, seen, seed + i) }) }
})
