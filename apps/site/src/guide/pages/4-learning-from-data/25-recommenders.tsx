import { generate } from 'omai-engine/data'
import { implicitFeedback } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import {
  easeRecommender,
  evaluateRecommenders,
  implicitAlsRecommender,
  itemKnnRecommender,
  popularityRecommender,
} from 'omai-engine/recommenders'
import { barChart } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Recommenders',
  lede: 'Which items a user will want next, learned from what users have done.',
  body: [
    '`omai-engine/recommenders` fits models to interaction logs (who did what, and how much): the popularity baseline, user and item nearest neighbours, matrix factorisation for explicit ratings (SVD++) and implicit feedback (ALS), linear item models (EASE, SLIM) and graph models (LightGCN). Each `recommend`s the top items for a user.',
    "They are compared the way they are used: hold out each user's last interaction, fit on the rest, and see whether the held-out item is among the top k (recall at k) and how high (NDCG at k). `evaluateRecommenders` does this for several at once.",
    'Below, four recommenders are compared on play counts from 100 users and 60 items drawn from a Poisson factor model.',
  ],
  reading: [
    'Every model beats popularity, which recommends the same items to everyone. EASE, a closed-form linear model of items from items, does best here.',
  ],
  api: ['recommenders'],
  examples: ['recommenders/implicit-als'],
  next: [
    'Raise the number of items to 200: which model suffers most?',
    'Add `lightGcnRecommender` to the comparison.',
    'Use `lowRankRatings` and `svdppRecommender` for explicit ratings.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const knobs = { users: 100, items: 60 }
  const { data } = generate(implicitFeedback, { knobs, key: key(3) })
  // Four recommenders, each fitted on all but every user's last item.
  const models = {
    popular: popularityRecommender(),
    'item kNN': itemKnnRecommender(),
    EASE: easeRecommender(),
    ALS: implicitAlsRecommender(),
  }
  const { scores } = evaluateRecommenders(models, data, { k: 10 })
  const names = scores.map((s) => s.name)
  const groups = [
    { name: 'recall at 10', values: scores.map((s) => s.recall) },
    { name: 'NDCG at 10', values: scores.map((s) => s.ndcg) },
  ]
  return barChart(names, groups, { mode, y: { label: 'score' } })
}
// endregion
