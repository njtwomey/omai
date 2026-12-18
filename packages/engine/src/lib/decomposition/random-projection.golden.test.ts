import { learnGolden, num } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { randomProjection } from './random-projection.ts'

const nonzero = (components: readonly (readonly number[])[]): number[] =>
  components
    .flat()
    .filter((v) => v !== 0)
    .map(Math.abs)

// The draws are omai's own, so a matrix cannot equal scikit-learn's. What is compared is what the two fix: the dimension
// chosen by the Johnson-Lindenstrauss bound, the magnitude of the nonzero entries of a sparse projection (and with it
// the default density), the scale of a Gaussian projection and the mean distance ratio, the last two to a statistical
// tolerance.
learnGolden('randomProjection against what scikit-learn fixes', 'decomposition/random_projection', {
  autoDimension: ([x], p) => {
    const fit = randomProjection({ nComponents: 'auto', eps: num(p, 'eps') }).fit({ x: x as Tensor }, { key: key(1) })
    return { nComponents: [fit.params.components.length] }
  },
  sparseMagnitude: ([x], p) => {
    const fit = randomProjection({
      nComponents: num(p, 'nComponents'),
      kind: 'sparse',
      density: typeof p['density'] === 'number' ? p['density'] : null,
    }).fit({ x: x as Tensor }, { key: key(2) })
    return { magnitude: [Math.max(...nonzero(fit.params.components))] }
  },
  sparseDensity: ([x], p) => {
    const fit = randomProjection({
      nComponents: num(p, 'nComponents'),
      kind: 'sparse',
      density: typeof p['density'] === 'number' ? p['density'] : null,
    }).fit({ x: x as Tensor }, { key: key(2) })
    return { density: [nonzero(fit.params.components).length / fit.params.components.flat().length] }
  },
  gaussianProjection: ([x], p) => {
    const small = randomProjection({ nComponents: num(p, 'nComponents') }).fit({ x: x as Tensor }, { key: key(3) })
    const scale = small.params.components.flat().reduce((a, v) => a + v * v, 0) / small.params.components.flat().length
    const wide = randomProjection({ nComponents: num(p, 'nDistortion') }).fit({ x: x as Tensor }, { key: key(4) })
    return { scale: [scale * num(p, 'nComponents')], meanRatio: [wide.params.distortion.mean] }
  },
})
