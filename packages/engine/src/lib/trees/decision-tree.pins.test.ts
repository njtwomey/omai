// The standalone decision tree before its logs, its record and its pruning path were made linear in the number of nodes,
// pinned bit for bit: a hash of the parameters, of the tape (every log of every step, under the default subscription and
// under the teaching policy) and of the exposition of fits, of the states of sessions read out of order, of resumes and
// of the pruning algorithms. The pins were taken from the code before the change.
import { describe, expect, it } from 'vitest'
import { bitExact, hashOf, tapePin, trajectoryPin } from '../../testing/pins.ts'
import type { LearnData } from '../learn/estimator.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { iterate, Log, policies, recorder, runAlgorithm, stateToJson } from '../trace/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor, extraTreeRegressor } from './decision-tree.ts'
import { type GrowOptions, growTree, growTreeAlgorithm, splitProblem, treeData } from './grow.ts'
import { costComplexityPath, pruneTree, weakestLinkAlgorithm } from './prune.ts'
import type { FittedTree } from './tree.ts'

/**
 * Features with ties (every other column rounded to halves) and, at the given rate, missing values (NaN), a label of
 * three classes, a target and weights, drawn from a key.
 */
function dataset(seed: number, n: number, d: number, missing: number) {
  const u = toFlat(uniform(key(seed), [n, d]))
  const m = toFlat(uniform(key(seed + 1), [n, d]))
  const e = toFlat(uniform(key(seed + 2), [n]))
  const x = Array.from({ length: n }, (_, i) =>
    Array.from({ length: d }, (_, j) => {
      if ((m[i * d + j] ?? 0) < missing) return Number.NaN
      const v = 4 * (u[i * d + j] ?? 0) - 2
      return j % 2 === 0 ? Math.round(2 * v) / 2 : v
    }),
  )
  const z = x.map(([a = 0, b = 0], i) => (Number.isNaN(a) ? 0 : a * a) - (Number.isNaN(b) ? 0 : b) + (e[i] ?? 0) - 0.5)
  return {
    x,
    label: z.map((v) => (v > 0.5 ? 2 : v > -0.5 ? 1 : 0)),
    target: z,
    weights: Array.from(e, (v) => 0.5 + v),
  }
}

const A = dataset(11, 150, 4, 0.08)
const B = dataset(21, 120, 4, 0)
const C = dataset(31, 300, 5, 0)

/** One column as category codes. */
const coded = (x: number[][]): number[][] => x.map((row, i) => row.map((v, j) => (j === 2 ? (i * 7) % 5 : v)))

const base = {
  splitter: 'best',
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  minWeightFractionLeaf: 0,
  maxFeatures: 'all',
  minImpurityDecrease: 0,
} as const

const k = key(5)

/** The hashes of a fit's parameters, tape and exposition. */
function fitPin(f: { params: unknown; exposition: unknown; run: { events: unknown } }): string {
  return [f.params, f.run.events, f.exposition].map((v) => hashOf(JSON.stringify(stateToJson(v as never)))).join(' ')
}

/** The tape of the growth algorithm under the teaching policy (every path), and of its states. */
function growPins(data: LearnData, classifier: boolean, options: GrowOptions, categorical: readonly number[] = []) {
  const td = treeData(data, classifier, 'pins')
  const info = { task: classifier ? 'classification' : 'regression', classes: td.classes, nFeatures: td.x.d } as const
  const alg = growTreeAlgorithm(splitProblem(td, options, categorical), options, info)
  const maxSteps = 4 * td.x.n + 10
  return `${tapePin(alg, maxSteps)} ${trajectoryPin(alg, maxSteps)}`
}

/** A grown tree, for the pruning pins. */
function treeOf(data: LearnData, classifier: boolean, options: GrowOptions): FittedTree {
  return growTree(treeData(data, classifier, 'pins'), options).tree
}

/**
 * A complete binary tree of the given depth in heap order (children of i are 2i + 1 and 2i + 2) whose nodes of a level
 * all have the same weight and impurity, so that the alphas of a level are equal and the weakest link is chosen by the
 * order of the nodes (the levels are cut from the bottom up); the impurities of the last internal level alternate a
 * little, so that some alphas differ.
 */
function completeTree(depth: number): FittedTree {
  const n = 2 ** (depth + 1) - 1
  const level = (i: number): number => Math.floor(Math.log2(i + 1))
  const internal = (i: number): boolean => level(i) < depth
  const nodes = Array.from({ length: n }, (_, i) => i)
  return {
    task: 'regression',
    classes: [],
    nFeatures: 1,
    feature: nodes.map((i) => (internal(i) ? 0 : -2)),
    threshold: nodes.map((i) => (internal(i) ? i : -2)),
    left: nodes.map((i) => (internal(i) ? 2 * i + 1 : -1)),
    right: nodes.map((i) => (internal(i) ? 2 * i + 2 : -1)),
    value: nodes.map((i) => [i]),
    impurity: nodes.map((i) =>
      internal(i) ? 0.1 * 4 ** (depth - 1 - level(i)) + (level(i) === depth - 1 ? 0.001 * (i % 3) : 0) : 0,
    ),
    nSamples: nodes.map((i) => 2 ** (depth - level(i))),
    weightedNSamples: nodes.map((i) => 2 ** (depth - level(i))),
    missingLeft: nodes.map(() => false),
    categories: nodes.map(() => []),
  }
}

/** The pruning of a tree: its states, its tape, the path to the root and the tree cut at three alphas. */
function prunePins(tree: FittedTree, stopAlpha?: number): string {
  const n = tree.feature.length + 1
  const alg = weakestLinkAlgorithm(tree, stopAlpha)
  const path = (() => {
    try {
      return hashOf(JSON.stringify(stateToJson(costComplexityPath(tree))))
    } catch (e) {
      return `throws ${(e as Error).message}`
    }
  })()
  const cuts = [0.001, 0.01, 0.05].map((a) => hashOf(JSON.stringify(stateToJson(pruneTree(tree, a)))))
  return [trajectoryPin(alg, n), tapePin(alg, n), path, ...cuts].join(' ')
}

describe.skipIf(!bitExact)('the decision tree, pinned', () => {
  it('fits with the default logs: classification and regression, three growth orders, weights, missing values', () => {
    const rows = {
      'clf/gini/weights/ties/missing': decisionTreeClassifier().fit({ x: A.x, y: A.label, weights: A.weights }),
      'clf/entropy/best-first': decisionTreeClassifier({ criterion: 'entropy', maxLeafNodes: 9 }).fit({
        x: B.x,
        y: B.label,
      }),
      'clf/gain-ratio/breadth/category': decisionTreeClassifier({
        criterion: 'gain_ratio',
        growth: 'breadth',
        categorical: [2],
        maxDepth: 6,
      }).fit({ x: coded(A.x), y: A.label }),
      'clf/ccp': decisionTreeClassifier({ ccpAlpha: 0.01 }).fit({ x: C.x, y: C.label }),
      'reg/squared/full': decisionTreeRegressor().fit({ x: B.x, y: B.target }),
      'reg/friedman/breadth/weights': decisionTreeRegressor({ criterion: 'friedman_mse', growth: 'breadth' }).fit({
        x: A.x,
        y: A.target,
        weights: A.weights,
      }),
      'reg/absolute/depth-4': decisionTreeRegressor({ criterion: 'absolute_error', maxDepth: 4 }).fit({
        x: A.x,
        y: A.target,
      }),
      'reg/best-first/leaf-limit': decisionTreeRegressor({ maxLeafNodes: 12, record: 'all' }).fit({
        x: C.x,
        y: C.target,
      }),
      'reg/no-record': decisionTreeRegressor({ record: 0 }).fit({ x: B.x, y: B.target }),
      'reg/rows': decisionTreeRegressor({ recordRows: true, maxDepth: 5 }).fit({ x: B.x, y: B.target }),
      'extra/regressor': extraTreeRegressor().fit({ x: C.x, y: C.target }, { key: k }),
    }
    const pins = Object.fromEntries(Object.entries(rows).map(([name, f]) => [name, fitPin(f)]))
    expect(pins).toEqual(PINS.fits)
  })

  it('the growth algorithm: every path of the tape and every state, for the growth orders and criteria', () => {
    const pins = {
      'clf/gini/depth': growPins({ x: A.x, y: A.label, weights: A.weights }, true, { ...base, criterion: 'gini' }),
      'clf/entropy/breadth': growPins({ x: B.x, y: B.label }, true, {
        ...base,
        criterion: 'entropy',
        growth: 'breadth',
        maxDepth: 7,
      }),
      'clf/gini/best': growPins({ x: C.x, y: C.label }, true, { ...base, criterion: 'gini', maxLeafNodes: 25 }),
      'clf/category': growPins(
        { x: coded(A.x), y: A.label },
        true,
        { ...base, criterion: 'entropy', maxDepth: 6 },
        [2],
      ),
      'reg/squared/depth': growPins({ x: B.x, y: B.target }, false, { ...base, criterion: 'squared_error' }),
      'reg/friedman/best/weights': growPins({ x: A.x, y: A.target, weights: A.weights }, false, {
        ...base,
        criterion: 'friedman_mse',
        maxLeafNodes: 20,
      }),
      'reg/poisson/breadth': growPins({ x: B.x, y: B.target.map((v) => Math.exp(v / 2)) }, false, {
        ...base,
        criterion: 'poisson',
        growth: 'breadth',
        maxDepth: 6,
      }),
      'reg/all-candidates': growPins({ x: A.x, y: A.target }, false, {
        ...base,
        criterion: 'squared_error',
        record: 'all',
        maxDepth: 5,
      }),
      'reg/random-splitter': growPins({ x: C.x, y: C.target }, false, {
        ...base,
        criterion: 'squared_error',
        splitter: 'random',
        maxFeatures: 2,
      }),
      'reg/min-leaf': growPins({ x: C.x, y: C.target }, false, {
        ...base,
        criterion: 'squared_error',
        minSamplesLeaf: 4,
        minImpurityDecrease: 0.01,
      }),
    }
    expect(pins).toEqual(PINS.growth)
  })

  it('a session read out of order: states and tape after stepping, seeking back and stepping on', () => {
    const est = decisionTreeRegressor()
    const s = est.session({ x: C.x, y: C.target, weights: C.weights }, { key: k })
    s.advance({ steps: 40 })
    const early = stateToJson(s.stateAt(9))
    s.advance({ steps: 60 })
    const middle = stateToJson(s.stateAt(55))
    s.advance({ steps: 300 })
    const last = stateToJson(s.stateAt(s.t))
    const fitted = s.fittedAt(s.t)
    expect({
      t: s.t,
      states: hashOf(JSON.stringify([early, middle, last])),
      tape: hashOf(JSON.stringify(stateToJson(s.run().events))),
      params: hashOf(JSON.stringify(stateToJson(fitted.params))),
    }).toEqual(PINS.session)
  })

  it('logs asked for every few steps, singly, and read in between: the figures are rebuilt where they were skipped', () => {
    const run = (
      logs: Record<string, ReturnType<typeof Log>>,
      classifier: boolean,
      growth: 'depth' | 'breadth' | 'best',
    ) => {
      const est = classifier
        ? decisionTreeClassifier({ growth, ...(growth === 'best' ? { maxLeafNodes: 40 } : {}) })
        : decisionTreeRegressor({ growth, ...(growth === 'best' ? { maxLeafNodes: 40 } : {}) })
      const s = est.session(
        { x: C.x, y: classifier ? C.label : C.target, weights: C.weights },
        { key: k, steps: 600, logs: logs as never },
      )
      s.advance({ steps: 90 })
      const early = stateToJson(s.stateAt(31))
      s.advance({ steps: 600 })
      return hashOf(JSON.stringify([s.t, early, stateToJson(s.run().events)]))
    }
    const pins = {
      'reg/every': run(
        { 'tree/impurity': Log({ every: 4 }), 'eval/r2': Log({ every: 7 }), 'tree/depth': Log({ every: 5 }) },
        false,
        'depth',
      ),
      'reg/r2-only': run({ 'eval/r2': Log({ every: 3 }) }, false, 'breadth'),
      'reg/all-best': run(
        { 'tree/leaves': Log(), 'tree/impurity': Log(), 'eval/r2': Log(), 'tree/depth': Log() },
        false,
        'best',
      ),
      'clf/every': run(
        { 'tree/impurity': Log({ every: 4 }), 'eval/accuracy': Log({ every: 6 }), 'tree/depth': Log({ every: 5 }) },
        true,
        'depth',
      ),
      'clf/accuracy-only': run({ 'eval/accuracy': Log({ every: 2 }) }, true, 'breadth'),
      'clf/all-best': run(
        { 'tree/leaves': Log(), 'tree/impurity': Log(), 'eval/accuracy': Log(), 'tree/depth': Log() },
        true,
        'best',
      ),
    }
    expect(pins).toEqual(PINS.logs)
  })

  it('a run resumed from a stored state, and a state stepped twice', () => {
    const td = treeData({ x: C.x, y: C.label }, true, 'pins')
    const info = { task: 'classification', classes: td.classes, nFeatures: td.x.d } as const
    const options = { ...base, criterion: 'gini' } as const
    const alg = growTreeAlgorithm(splitProblem(td, options), options, info)
    let at7: unknown
    for (const s of iterate(alg, { maxSteps: 7 })) at7 = s.state
    const stored = stateToJson(at7 as never)
    const resumed = (state: unknown): string => {
      const rec = recorder()
      const r = runAlgorithm(alg, {
        maxSteps: 400,
        tracer: rec,
        policy: policies.teaching,
        start: { state, step: 7, serialised: true },
      })
      return `${r.steps} ${hashOf(JSON.stringify(rec.run().events))} ${hashOf(JSON.stringify(stateToJson(r.state)))}`
    }
    // The same stored state twice, with the run of the algorithm in between: nothing it remembers may leak across.
    const first = resumed(stored)
    const whole = tapePin(alg, 400)
    const second = resumed(stored)
    expect({ first, second, whole }).toEqual(PINS.resume)
  })

  it('the pruning algorithms: states, tape, the path to the root and the tree cut at three alphas', () => {
    const regular = completeTree(5)
    // One with a NaN impurity: its alpha is never the smallest, and the path to the root cannot be recorded.
    const odd: FittedTree = {
      ...regular,
      impurity: regular.impurity.map((v, i) => (i === 3 ? Number.NaN : v)),
    }
    const pins = {
      'clf/full': prunePins(treeOf({ x: A.x, y: A.label, weights: A.weights }, true, { ...base, criterion: 'gini' })),
      'clf/depth-5': prunePins(
        treeOf({ x: B.x, y: B.label }, true, { ...base, criterion: 'entropy', maxDepth: 5 }),
        0.03,
      ),
      'reg/full': prunePins(treeOf({ x: C.x, y: C.target }, false, { ...base, criterion: 'squared_error' })),
      'reg/best-first': prunePins(
        treeOf({ x: B.x, y: B.target }, false, { ...base, criterion: 'friedman_mse', maxLeafNodes: 30 }),
        0.012,
      ),
      'clf/pure': prunePins(treeOf({ x: C.x, y: C.label }, true, { ...base, criterion: 'gini' }), 0.004),
      'ties/regular': prunePins(regular),
      'ties/nan': prunePins(odd),
    }
    expect(pins).toEqual(PINS.prune)
  })
})

/** The pins, taken from the code before the change. */
const PINS: Record<'fits' | 'growth' | 'session' | 'logs' | 'resume' | 'prune', Record<string, unknown>> = {
  logs: {
    'clf/accuracy-only': '5ffebb56ce58c20e',
    'clf/all-best': '26aa0f1e88f0979e',
    'clf/every': 'e8ceac68efaf2da4',
    'reg/all-best': 'c894bacc97371b06',
    'reg/every': '6c834d836afa9ccd',
    'reg/r2-only': '82142994072f0876',
  },
  fits: {
    'clf/ccp': 'df076505bbffc8f5 cfac73d1e9576507 4e978e1d721c0e39',
    'clf/entropy/best-first': 'f124d359d853708f 39aece6ae13b89c0 d57c8b8f3184359b',
    'clf/gain-ratio/breadth/category': '47f929b69e9c2ad0 55f87a5c091d7ea0 a71eae16307e11ec',
    'clf/gini/weights/ties/missing': '2f78fa4620b1827e 0b49928676dfd04e a2272aa83decbbd2',
    'extra/regressor': '40535794a89ce55c 46756aedde4a8365 5f813cdc4903ee60',
    'reg/absolute/depth-4': 'bbca6ad9974b9ffb 9a0692cab8498ddc d20ccbbb97573bc7',
    'reg/best-first/leaf-limit': 'cc6111e12056a959 76dbbaff56208fad 752ddf3912d2b74f',
    'reg/friedman/breadth/weights': 'eb5852bd50dd8cb1 38115f67751719a9 b99b7884a14dd0da',
    'reg/no-record': '1f75dc959dfaa749 7a94410bd328b05f 6dfb3b7d0468c5cf',
    'reg/rows': '2e6aee3c9465617a 7abc21e757623bd3 145f61ab11cb79f7',
    'reg/squared/full': '1f75dc959dfaa749 7a94410bd328b05f 4997506c18c5b494',
  },
  growth: {
    'clf/category': '39 converged b1ecac4001e3acac 39 converged 731ffa26ec8e548e',
    'clf/entropy/breadth': '43 converged 7e6203e31a86004f 43 converged dde27b884f59c950',
    'clf/gini/best': '24 converged 87d8ccb3d46072e9 24 converged b0114195d4cbc009',
    'clf/gini/depth': '51 converged fb8526f2d655944a 51 converged 310184ae88180bf0',
    'reg/all-candidates': '55 converged 7db96ccce32afb52 55 converged f8f812379450eb43',
    'reg/friedman/best/weights': '19 converged 46d4c299a3b41a63 19 converged 16c79f556b7eeb89',
    'reg/min-leaf': '39 converged e33a5b459adab1d7 39 converged 1bbcf44ff1368693',
    'reg/poisson/breadth': '91 converged a7f0b975c2536457 91 converged 53f6ceb0dea1febc',
    'reg/random-splitter': '599 converged 32724fce9100eb84 599 converged 142e2a98a57adba2',
    'reg/squared/depth': '239 converged c96fee60dbf53000 239 converged ce432d2286c1c046',
  },
  session: {
    params: 'c3724166a8611d12',
    states: '33e8deadb8811cf7',
    t: 400,
    tape: '002fe0b3eedfc017',
  },
  resume: {
    first: '79 43fec071ed469779 e057e77d0bacadc9',
    second: '79 43fec071ed469779 e057e77d0bacadc9',
    whole: '79 converged 49d06f936f5e9357',
  },
  prune: {
    'clf/depth-5':
      '4 converged 2ffdd4bbd68a7a91 4 converged 1fc4a231c5f5dc11 0024de06c36deb70 f7c5413bf5258327 f7c5413bf5258327 8a26f33077198b0e',
    'clf/full':
      '13 converged f5c5f24558fcfe77 13 converged 50a8291090328886 a6992073447fa2df 2f78fa4620b1827e f39365cd67632bdb 5f2fb1bb3c0f102f',
    'clf/pure':
      '5 converged 4e243179fafe1665 5 converged 6d3e52c4bf8d4c04 54a61c391aa149b5 f19d22d0e85db940 df076505bbffc8f5 3c80a5199bd04c4b',
    'reg/best-first':
      '9 converged c706ea7f87032b3b 9 converged a84e687c6dbfc286 6c628e7187cf8a8d 9fc094b2ff0a9564 3dd18edb42000d21 ee5c308de256e5df',
    'reg/full':
      '276 converged 4a969fc4395e8fd4 276 converged c30965d1a77b0257 f5623c5acd11f268 7f3e62fedaf29d94 71d4daa4a9d4f156 8a94f06bc28f981d',
    'ties/nan':
      '30 converged 33cbb8c36fbc973b 30 converged 170402224f6cf09a 04efaa4510c8d871 df8f5b6e37b60bec e5e56fd4351706a2 ba6393395381dc9b',
    'ties/regular':
      '31 converged 9056a0d134b14a6b 31 converged 06335a693430628b b9015270d10cd37e dd3bcdfbdddc4fab 37f3635df9c482ed ed4f50d85215c85c',
  },
}
