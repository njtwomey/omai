import { adjacencyMatrix, karateClubGraph, louvain } from 'omai-engine/graph'
import { key } from 'omai-engine/random'
import { take } from 'omai-engine/tensor'
import { cartesian, matrix } from 'omai-render/charts'
import { figure as sized } from 'omai-render/figure'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Graphs',
  lede: 'Nodes and edges: paths, flows, centrality and communities.',
  body: [
    '`omai-engine/graph` has a graph type in the style of NetworkX (directed or not, weighted or not), generators (random graphs, small worlds, scale-free graphs, block models, the karate club), and the classical algorithms: shortest paths, spanning trees, flows and cuts, matching, colouring, centrality (PageRank, betweenness, closeness) and community detection (Louvain, Leiden, label propagation). Many run as algorithms with steps.',
    'Graph networks that learn from nodes and edges are in `omai-engine/networks`, and node vectors in `omai-engine/embedding`.',
    'Below, the karate club network (34 members, 78 friendships) is split into communities by Louvain, and its adjacency matrix is drawn with the members ordered by community.',
  ],
  reading: [
    'Each bright cell is a friendship. Ordered by community, the matrix shows dense blocks on the diagonal: most friendships fall inside a community, which is what Louvain maximises (modularity).',
  ],
  api: ['graph', 'embedding'],
  examples: ['graph/communities'],
  next: [
    "Rank the members with `pagerank` and compare the top two with the club's two leaders, members 0 and 33.",
    'Run `girvanNewmanAlgorithm` step by step and watch the club split.',
    'Generate a `stochasticBlockModel` with three blocks and see whether Louvain finds them.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const club = karateClubGraph()
  // Communities by Louvain: each is a list of members.
  const { components } = louvain(club, { key: key(2) })
  const order = components.flat()
  // The adjacency matrix with rows and columns in community order.
  const adjacency = adjacencyMatrix(club)
  const ordered = take(take(adjacency, order, 0), order, 1)
  const labels = order.map(String)
  const plain = { annotate: false, colourBar: false }
  const cells = matrix(ordered, { mode, rowLabels: labels, colLabels: labels, ...plain })
  return cartesian([cells], {
    mode,
    figure: sized({ width: 520, height: 460, mode }),
    x: { label: `members, in ${components.length} communities` },
    y: { label: 'members' },
  })
}
// endregion
