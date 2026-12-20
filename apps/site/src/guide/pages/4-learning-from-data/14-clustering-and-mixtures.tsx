import { kMeans } from 'omai-engine/cluster'
import { generate } from 'omai-engine/data'
import { blobs } from 'omai-engine/datasets'
import { gaussianMixture } from 'omai-engine/mixture'
import { key } from 'omai-engine/random'
import { exp } from 'omai-engine/tensor'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide
import { densityField, planeOver } from '../../plane.ts' // hide

export const recipe: GuidePage = {
  title: 'Clustering and mixtures',
  lede: 'Groups found without labels: hard assignments from k-means, a density from a Gaussian mixture.',
  body: [
    '`omai-engine/cluster` holds the clustering methods: k-means and its variants, k-medoids, hierarchical clustering, DBSCAN, HDBSCAN, OPTICS, mean shift, spectral clustering and more. Each fits rows with no labels and `predict`s a group for each.',
    '`omai-engine/mixture` models the rows as drawn from a mixture of distributions. A Gaussian mixture fitted by EM gives a density (`scoreSamples`, the log density of each row) and soft memberships (`predictProba`).',
    'Below, three groups of rows are clustered by k-means (the colours of the points) and modelled by a three-component Gaussian mixture (the shading).',
  ],
  reading: [
    'Where the groups are apart, k-means and the mixture agree. The mixture also gives a density: rows far from every centre have a low density whichever group they are put in.',
  ],
  api: ['cluster', 'mixture'],
  examples: ['mixture/gaussian-mixture'],
  next: [
    'Set `nComponents` to 5 and compare `bic` of the two fits.',
    'Replace k-means with `dbscan({ eps: 0.8 })`: how many groups does it find?',
    'Open a session on the mixture and draw the log likelihood at every EM step.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const knobs = { n: 300, centers: 3, clusterStd: 1.3 }
  const { data } = generate(blobs, { knobs, key: key(8) })
  // Hard groups from k-means.
  const groups = kMeans({ nClusters: 3 })
    .fit(data, { key: key(1) })
    .predict(data.x)
  // A density from a Gaussian mixture: the exponential of the log density at each grid point.
  const mixture = gaussianMixture({ nComponents: 3 }).fit(data, { key: key(2) })
  const plane = planeOver(data.x)
  const density = exp(mixture.scoreSamples(plane.grid))
  const names = ['group 1', 'group 2', 'group 3']
  return densityField({ plane, values: density, mode, label: 'mixture density', groups, names })
}
// endregion
