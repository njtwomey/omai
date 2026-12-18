import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { type Tensor, tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { type PcaState, pcaSvdAlgorithm, powerPcaAlgorithm } from './pca.ts'

const quantities: Readonly<Record<string, (s: PcaState) => Tensor | number>> = {
  components: (s) => tensor(s.components),
  variance: (s) => tensor(s.explainedVariance),
  ratio: (s) => tensor(s.explainedVarianceRatio),
  noise: (s) => s.noiseVariance,
}

// The algorithms themselves, run to completion on the PCA fixture of scikit-learn: the exact SVD in one step, the power
// iteration one component per step.
for (const solver of ['svd', 'power'] as const) {
  describe(`pca${solver === 'svd' ? 'Svd' : 'Power'}Algorithm against scikit-learn PCA`, () => {
    for (const c of loadFixture('methods/decomposition/pca').cases.filter((k) => k.fn in quantities)) {
      it(c.name, () => {
        const x = decode(c.inputs[0]) as Tensor
        const k = (c.params as Record<string, number>)['k'] as number
        const algorithm = solver === 'svd' ? pcaSvdAlgorithm(x, k) : powerPcaAlgorithm(x, k)
        const state = runAlgorithm(algorithm, { maxSteps: solver === 'svd' ? 1 : k }).state
        expectMatches((quantities[c.fn] as (s: PcaState) => Tensor | number)(state), c.output, c.rtol, c.atol, c.name)
      })
    }
  })
}
