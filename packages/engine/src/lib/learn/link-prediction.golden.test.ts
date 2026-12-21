import { learnGolden, str } from '../../testing/learn.ts'
import type { LinkScore } from '../graph/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { neighbourhoodLinkPredictor } from './link-prediction.ts'

learnGolden('neighbourhood link-prediction scores against networkx', 'learn/link_prediction', {
  links: ([adjacency, pairs], p) => ({
    scores: neighbourhoodLinkPredictor({ kind: str(p, 'kind') as LinkScore })
      .fit({ x: adjacency as Tensor })
      .predict(pairs as Tensor),
  }),
})
