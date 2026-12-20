import { generate, trainTestSplit } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { randomForestClassifier } from 'omai-engine/ensembles'
import { key } from 'omai-engine/random'
import { take } from 'omai-engine/tensor'
import { decisionTreeClassifier } from 'omai-engine/trees'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide
import { classField, planeOver } from '../../plane.ts' // hide

export const recipe: GuidePage = {
  title: 'Trees and ensembles',
  lede: 'A tree cuts the plane into boxes; a forest averages many trees grown on resampled rows.',
  body: [
    'A decision tree (`omai-engine/trees`) splits the rows on one feature at a time, choosing the cut that best separates the classes, until its leaves are pure or small. One tree follows its training rows closely and changes a lot when they change.',
    'An ensemble (`omai-engine/ensembles`) fits many models and combines them. A random forest grows each tree on a bootstrap sample with a random subset of features per split and averages their probabilities; boosting fits each new tree to what the previous ones got wrong. Both are sessions: one tree per step.',
    "Below, one tree and a forest of fifty are fitted to three quarters of the two-moons rows and scored on the rest. The map is the forest's probability of class 1.",
  ],
  reading: [
    "The boundary is made of axis-parallel steps, because every tree cuts along one feature; averaging fifty trees makes the steps small and the probability smooth. The colour bar's title gives the test accuracy of the forest and of the single tree.",
  ],
  api: ['trees', 'ensembles'],
  examples: ['trees/classification', 'ensembles/bart'],
  next: [
    'Replace the forest with `gradientBoostingClassifier({ nEstimators: 50 })`.',
    "Draw the single tree's map instead and compare the boundaries.",
    'Open a session on the forest and draw the test accuracy as trees are added.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(moons, { knobs: { n: 300, noise: 0.3 }, key: key(0) })
  const { train, test } = trainTestSplit(data, { testSize: 0.25, key: key(1) })
  // One tree, and a forest of fifty.
  const tree = decisionTreeClassifier().fit(train)
  const forest = randomForestClassifier({ nEstimators: 50 }).fit(train, { key: key(2) })
  const scores = { tree: tree.score?.(test) ?? 0, forest: forest.score?.(test) ?? 0 }
  // The forest's probability of class 1 over a grid.
  const plane = planeOver(train.x)
  const proba = take(forest.predictProba?.(plane.grid) ?? [], [1], 1)
  const label = `forest ${scores.forest.toFixed(2)}, tree ${scores.tree.toFixed(2)}`
  return classField({ plane, values: proba, labels: train.y, mode, label })
}
// endregion
