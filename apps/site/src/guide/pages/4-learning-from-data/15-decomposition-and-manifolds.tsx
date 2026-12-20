import { digits } from 'omai-engine/datasets'
import { pca } from 'omai-engine/decomposition'
import { arange, take, toFlat } from 'omai-engine/tensor'
import { cartesian, points } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Decomposition, manifolds and embeddings',
  lede: 'Many features seen through a few: linear projections, curved maps, and learned vectors.',
  body: [
    '`omai-engine/decomposition` finds linear factors: principal components (`pca`), factor analysis, independent components (`fastIca`), non-negative factors (`nmf`), dictionaries and topic models. Each is a transformer: `fit`, then `transform` new rows.',
    '`omai-engine/manifold` places rows on a plane so that neighbours stay neighbours, along curved structure a projection cannot follow: `tsne`, `umap`, `isomap`, `mds` and more. `omai-engine/embedding` learns vectors for nodes of a graph or for items of a hierarchy.',
    'Below, 600 handwritten digits of 8 by 8 pixels (64 features) are projected on their first two principal components.',
  ],
  reading: [
    'Two components keep about a fifth of the variance, and some digits already sit apart: zeros, fours and sixes. Others overlap, which is what a curved map such as t-SNE separates; the digits example shows it.',
  ],
  api: ['decomposition', 'manifold', 'embedding'],
  examples: ['decomposition/pca', 'manifold/digits'],
  next: [
    'Print `fitted.params.explainedVarianceRatio` and find how many components keep 90 percent.',
    'Replace `pca` with `tsne` and compare the map.',
    'Use `pca({ whiten: true })` and look at the scale of the axes.',
  ],
}

// region
export function figure(mode: ColourMode) {
  // The first 600 digits: 64 pixel features each.
  const all = digits()
  const first = arange(600)
  const x = take(all.x, first, 0)
  const labels = toFlat(take(all.y, first, 0))
  // Project on the first two principal components.
  const projected = pca({ nComponents: 2 }).fit({ x }).transform(x)
  // One colour per digit.
  const groups = labels.map((d) => String(d))
  const scatter = points([{ x: projected, groups, size: 5 }], { mode })
  return cartesian([scatter], { mode, x: { label: 'component 1' }, y: { label: 'component 2' } })
}
// endregion
