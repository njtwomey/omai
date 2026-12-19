import { describe, expect, it } from 'vitest'
import { kMeans } from '../../cluster/index.ts'
import { generate } from '../../data/index.ts'
import { moons } from '../../datasets/index.ts'
import { baggingClassifier, stackingClassifier, votingClassifier } from '../../ensembles/index.ts'
import { calibratedClassifierCV } from '../../learn/calibration.ts'
import { pipeline } from '../../learn/compose.ts'
import { crossValidate } from '../../learn/model-selection/cross-validation.ts'
import { gridSearchCV } from '../../learn/model-selection/search.ts'
import { gaussianNaiveBayes } from '../../learn/naive-bayes.ts'
import { standardScaler } from '../../learn/preprocessing/scalers.ts'
import { linearModel } from '../../linear/index.ts'
import { mlpClassifier } from '../../networks/mlp.ts'
import { key } from '../../random/index.ts'
import { policies, type RunNode, recorder, runTree, startRun } from '../../trace/index.ts'
import type { FitOptions, LearnData } from '../estimator.ts'

// Parent first (decision D3 of the December 2026 review): a fit given the caller's run nests its own run under it,
// whatever base it is on, and a composite passes its own run on to its parts, so the caller's tape is one tree of runs.

const data: LearnData = (() => {
  const d = generate(moons, { knobs: { n: 40, noise: 0.2 }, key: key(0) }).data
  return { x: d.x, y: d.y }
})()

/** The tree of runs on a caller's tape after `call` ran under it. */
function treeUnder(call: (options: FitOptions) => unknown): RunNode {
  const rec = recorder()
  const caller = startRun(rec, { name: 'caller', seed: 0, config: {}, policy: policies.debug })
  call({ key: key(1), parent: caller })
  caller.end('completed', 1)
  const roots = runTree(rec.run())
  expect(roots).toHaveLength(1)
  return roots[0] as RunNode
}

const names = (node: RunNode): string[] => node.children.map((c) => c.run.name)
const nb = gaussianNaiveBayes()
const lr = linearModel({ family: 'binomial' })

describe('a fit under the caller’s run', () => {
  it.each([
    ['iterative', () => kMeans({ nClusters: 2 }), 'cluster/kmeans'],
    ['trainer', () => mlpClassifier({ epochs: 2 }), 'mlp-classifier'],
    ['direct', () => lr, 'linear-model/fit'],
    ['defined', () => standardScaler(), 'standard-scaler/fit'],
  ])('nests one run of its own on the %s base, ended', (_base, make, name) => {
    const root = treeUnder((options) => make().fit(data, options))
    expect(names(root)).toEqual([name])
    expect(root.children[0]?.end?.status).toBeDefined()
  })

  it('leaves the fit’s own tape a root run, the same with a parent or without', () => {
    const alone = lr.fit(data, { key: key(1) }).run.events
    const rec = recorder()
    const nested = lr.fit(data, { key: key(1), parent: startRun(rec, { name: 'caller', seed: 0, config: {} }) })
    expect(nested.run.events).toEqual(alone)
    expect(alone.find((e) => e.type === 'run' && e.parent !== undefined && e.runId === alone[0]?.runId)).toBeUndefined()
  })
})

describe('a composite under the caller’s run is one tree', () => {
  it('a pipeline has its steps under its own run', () => {
    const root = treeUnder((options) =>
      pipeline([
        ['scale', standardScaler()],
        ['clf', lr],
      ]).fit(data, options),
    )
    expect(names(root)).toEqual(['pipeline/fit'])
    const fitted = (root.children[0] as RunNode).children.flatMap((c) => [c.run.name, ...names(c)])
    expect(fitted).toEqual(expect.arrayContaining(['standard-scaler/fit', 'linear-model/fit']))
  })

  it.each([
    [
      'voting',
      () =>
        votingClassifier({
          estimators: [
            ['nb', nb],
            ['lr', lr],
          ],
        }),
      ['naive-bayes', 'linear-model/fit'],
    ],
    [
      'bagging',
      () => baggingClassifier({ estimator: nb, nEstimators: 3 }),
      ['naive-bayes', 'naive-bayes', 'naive-bayes'],
    ],
    ['stacking', () => stackingClassifier({ estimators: [['nb', nb]], cv: 2 }), ['naive-bayes', 'cross-val-predict']],
    ['calibration', () => calibratedClassifierCV({ estimator: nb, cv: 2 }), ['naive-bayes', 'naive-bayes']],
  ])('an ensemble (%s) has its members under its own run', (_kind, make, members) => {
    const root = treeUnder((options) => make().fit(data, options))
    expect(root.children).toHaveLength(1)
    expect(names(root.children[0] as RunNode)).toEqual(expect.arrayContaining(members))
  })

  it('a search has each candidate’s folds under it, and each fold’s fit under the fold', () => {
    const root = treeUnder((options) => gridSearchCV(lr, { alpha: [0.1, 1] }, data, { cv: 2, ...options }))
    const search = root.children.find((c) => c.run.name === 'search') as RunNode
    expect(names(search)).toEqual(['cross-validate', 'cross-validate'])
    for (const cv of search.children) {
      expect(names(cv)).toEqual(['fold', 'fold'])
      for (const fold of cv.children) expect(names(fold)).toEqual(['linear-model/fit'])
    }
  })

  it('a cross-validation has one fold per split, each with its fit', () => {
    const root = treeUnder((options) => crossValidate(nb, data, { cv: 3, ...options }))
    const cv = root.children[0] as RunNode
    expect(names(cv)).toEqual(['fold', 'fold', 'fold'])
    for (const fold of cv.children) expect(names(fold)).toEqual(['naive-bayes'])
  })
})
