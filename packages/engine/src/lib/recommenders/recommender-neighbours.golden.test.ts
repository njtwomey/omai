import { learnGolden, num } from '../../testing/learn.ts'
import { asTensor, reshape, stack, type Tensor } from '../tensor/index.ts'
import { itemKnnRecommender, popularityRecommender } from './recommender.ts'

learnGolden(
  'the popularity and item-based neighbour recommenders against their definitions',
  'recommenders/recommender_neighbours',
  {
    popularity: ([rows]) => ({ counts: popularityRecommender().fit({ x: rows as Tensor }).params.counts }),
    itemKnn: ([rows], p) => {
      const fitted = itemKnnRecommender({ neighbours: num(p, 'k'), shrinkage: num(p, 'shrinkage') }).fit({
        x: rows as Tensor,
      })
      const users = fitted.params.history.length
      return {
        similarities: reshape(asTensor(fitted.params.similarities), [fitted.params.nItems, num(p, 'k')]),
        scores: stack(
          Array.from({ length: users }, (_, user) => fitted.scoresFor(user)),
          0,
        ) as Tensor,
      }
    },
  },
)
