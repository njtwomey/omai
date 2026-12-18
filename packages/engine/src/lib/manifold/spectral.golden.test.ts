import { learnGolden, num } from '../../testing/learn.ts'
import { signFixedColumns } from '../../testing/signs.ts'
import type { Tensor } from '../tensor/index.ts'
import { diffusionMap } from './spectral.ts'

// Diffusion maps against the construction written out in numpy and scipy: the eigenvalues of the Markov matrix, its
// right eigenvectors scaled to unit norm in the degree-weighted inner product, and the embedding, with signs fixed.
learnGolden('diffusion map against the Coifman-Lafon construction', 'manifold/spectral', {
  diffusion: ([x], p) => {
    const fit = diffusionMap({
      nComponents: num(p, 'k'),
      epsilon: p['epsilon'] === undefined ? null : num(p, 'epsilon'),
      bandwidth: num(p, 'bandwidth', 1),
      time: num(p, 'time'),
      alpha: num(p, 'alpha'),
      nNeighbors: p['n_neighbors'] === undefined ? null : num(p, 'n_neighbors'),
    }).fit({ x: x as Tensor }).params
    return {
      eigenvalues: fit.eigenvalues ?? [],
      psi: signFixedColumns(fit.psi ?? []),
      embedding: signFixedColumns(fit.embedding),
    }
  },
})
