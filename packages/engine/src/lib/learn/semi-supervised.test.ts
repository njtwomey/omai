import { describe, expect, it } from 'vitest'
import { adjacencyMatrix, stochasticBlockModel } from '../graph/index.ts'
import { pairwiseKernels } from '../kernels/index.ts'
import { linearModel } from '../linear/index.ts'
import { solve } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import { svc } from '../svm/index.ts'
import { mul, toArray, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  Log,
  metricSeries,
  type Run,
  recorder,
  runAlgorithm,
  stateFromJson,
  stateToJson,
} from '../trace/index.ts'
import { gaussianNaiveBayes } from './naive-bayes.ts'
import {
  coTraining,
  coTrainingAlgorithm,
  harmonicLabels,
  isUnlabelled,
  labelPropagation,
  labelPropagationAlgorithm,
  labelSpreading,
  labelSpreadingAlgorithm,
  laplacianRlsAlgorithm,
  laplacianRlsClassifier,
  laplacianRlsRegressor,
  s3vm,
  selfTraining,
  selfTrainingAlgorithm,
  spreadLabels,
  triTraining,
} from './semi-supervised.ts'

/** Run an algorithm to its end, recording its metrics. */
function traced<S>(alg: Algorithm<S>, maxSteps: number, runKey = key(0)): { state: S; status: string; run: Run } {
  const rec = recorder()
  const r = runAlgorithm(alg, { maxSteps, tracer: rec, key: runKey })
  return { state: r.state, status: r.status, run: rec.run() }
}

const twoClusters = {
  x: [[-2.4], [-2.1], [-1.9], [-1.7], [-1.5], [1.5], [1.7], [1.9], [2.1], [2.4]],
  y: [0, -1, -1, -1, -1, -1, -1, -1, -1, 1],
}
const truth = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]

const twoViews = {
  x: [
    [-2.5, -2.4],
    [-2.2, -2.0],
    [-1.9, -2.1],
    [-1.7, -1.8],
    [-1.5, -1.6],
    [1.5, 1.6],
    [1.7, 1.8],
    [1.9, 2.1],
    [2.2, 2.0],
    [2.5, 2.4],
  ],
  y: [0, 0, -1, -1, -1, -1, -1, -1, 1, 1],
}

describe('the unlabelled marker', () => {
  it('is -1 or NaN', () => {
    expect(isUnlabelled(-1)).toBe(true)
    expect(isUnlabelled(Number.NaN)).toBe(true)
    expect(isUnlabelled(0)).toBe(false)
    expect(isUnlabelled(2)).toBe(false)
  })
})

describe('self-training', () => {
  it('labels the unlabelled clusters, keeps the given labels, and records the round of each', () => {
    const f = selfTraining({ estimator: gaussianNaiveBayes(), threshold: 0.8 }).fit(twoClusters)
    expect(f.transduction).toEqual(truth)
    expect(f.labelledIter[0]).toBe(0)
    expect(f.labelledIter[9]).toBe(0)
    expect(f.labelledIter.slice(1, 9).every((r) => r >= 1)).toBe(true)
    expect(toFlat(f.predict([[-2], [2]]))).toEqual([0, 1])
    expect(f.score({ x: twoClusters.x, y: truth })).toBe(1)
  })

  it('under k_best adds exactly k rows per round until none are left', () => {
    const alg = selfTrainingAlgorithm(twoClusters, {
      estimator: gaussianNaiveBayes(),
      criterion: 'k_best',
      threshold: 0.75,
      kBest: 3,
      maxIterations: 10,
    })
    const run = traced(alg, 12)
    expect(metricSeries(run.run, 'added').values.slice(1)).toEqual([3, 3, 2])
    expect(run.state.stop).toBe('all-labelled')
    // Labelling every row is a count, which ends completed with its reason (the end-status rule, review P2-D3).
    expect(run.status).toBe('completed')
  })

  it('stops with no change when nothing clears the threshold, and keeps unlabelled rows labelled -1', () => {
    const f = selfTraining({ estimator: gaussianNaiveBayes(), threshold: 1 }).fit(twoClusters)
    expect(f.transduction.filter((v) => isUnlabelled(v)).length).toBe(8)
    expect(f.params.stop).toBe('no-change')
  })

  it('serialises its state and revives the fitted value from its parameters', () => {
    const est = selfTraining({ estimator: gaussianNaiveBayes() })
    const f = est.fit(twoClusters)
    const state = runAlgorithm(selfTrainingAlgorithm(twoClusters, { ...est.hyper }), { maxSteps: 3 }).state
    expect(stateFromJson(stateToJson(state))).toEqual(state)
    const again = est.revive(JSON.parse(JSON.stringify(f.params)))
    expect(toFlat(again.predict([[-2], [2]]))).toEqual([0, 1])
  })

  it('in a session shows the model at an early step with fewer labels', () => {
    const s = selfTraining({ estimator: gaussianNaiveBayes(), threshold: 0.8 }).session(twoClusters, { mode: 'eager' })
    expect(s.fittedAt(0).transduction.filter((v) => !isUnlabelled(v)).length).toBe(2)
    expect(s.fittedAt(s.t).transduction.filter((v) => !isUnlabelled(v)).length).toBe(10)
  })
})

describe('co-training', () => {
  it('teaches each view from the other and combines them', () => {
    const f = coTraining({ estimator: gaussianNaiveBayes(), viewA: [0], viewB: [1], growth: 2, threshold: 0.6 }).fit(
      twoViews,
    )
    expect(f.transduction).toEqual(truth)
    expect(f.score({ x: twoViews.x, y: truth })).toBe(1)
    const p = toArray((f.predictProba as NonNullable<typeof f.predictProba>)([[-2, -2]])) as number[][]
    expect(p[0]?.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
  })

  it('draws the pool from the key, so a run is reproducible and the state round-trips', () => {
    const alg = coTrainingAlgorithm(twoViews, {
      estimator: gaussianNaiveBayes(),
      viewA: [0],
      viewB: [1],
      growth: 1,
      pool: 3,
      threshold: 0.5,
      maxRounds: 20,
    })
    const a = runAlgorithm(alg, { maxSteps: 20, key: key(3) }).state
    const b = runAlgorithm(alg, { maxSteps: 20, key: key(3) }).state
    expect(a).toEqual(b)
    expect(stateFromJson(stateToJson(a))).toEqual(a)
    expect(a.labels).toEqual(truth)
  })
})

describe('tri-training', () => {
  it('trains three members on bootstrap samples and votes', () => {
    const f = triTraining({ estimator: gaussianNaiveBayes() }).fit(twoViews, { key: key(7) })
    expect(
      toFlat(
        f.predict([
          [-2, -2],
          [2, 2],
        ]),
      ),
    ).toEqual([0, 1])
    expect(f.transduction).toEqual(truth)
    expect(f.params.models.length).toBe(3)
  })
})

describe('label propagation and spreading', () => {
  const chain = {
    x: [
      [0, 0],
      [0.2, 0],
      [0.4, 0],
      [0.6, 0],
      [0, 2],
      [0.2, 2],
      [0.4, 2],
      [0.6, 2],
    ],
    y: [0, -1, -1, -1, 1, -1, -1, -1],
  }
  const gold = [0, 0, 0, 0, 1, 1, 1, 1]

  it('clamps the given labels exactly and labels the chains', () => {
    const f = labelPropagation({ gamma: 8 }).fit(chain)
    expect(f.transduction).toEqual(gold)
    expect(f.labelDistributions[0]).toEqual([1, 0])
    expect(f.labelDistributions[4]).toEqual([0, 1])
    expect(
      toFlat(
        f.predict([
          [0.5, 0],
          [0.5, 2],
        ]),
      ),
    ).toEqual([0, 1])
  })

  it('converges to the harmonic solution: the closed form of the unlabelled block', () => {
    // Three points on a line, the ends labelled: with weights w01 and w12 the middle gets w01/(w01+w12) of class 0.
    const x = [[0], [1], [3]]
    const f = labelPropagation({ gamma: 0.5, tol: 1e-14, maxIterations: 10000 }).fit({ x, y: [0, -1, 1] })
    const w01 = Math.exp(-0.5)
    const w12 = Math.exp(-0.5 * 4)
    // The middle row's fixed point is (w01 F0 + w12 F2) / (w01 + w12): the kernel's diagonal term cancels.
    const middle = f.labelDistributions[1] ?? []
    expect(middle[0]).toBeCloseTo(w01 / (w01 + w12), 10)
    expect(middle[1]).toBeCloseTo(w12 / (w01 + w12), 10)
  })

  it('spreading holds the labels softly and its change falls', () => {
    const f = labelSpreading({ gamma: 8, alpha: 0.8, maxIterations: 100 }).fit(chain)
    expect(f.transduction).toEqual(gold)
    const run = traced(
      labelSpreadingAlgorithm(chain, {
        kernel: 'rbf',
        gamma: 8,
        nNeighbors: 7,
        alpha: 0.8,
        maxIterations: 100,
        tol: 1e-3,
      }),
      100,
    )
    const changes = metricSeries(run.run, 'change').values
    expect(changes.at(-1)).toBeLessThan(1e-3)
    expect(changes.at(-1) ?? 1).toBeLessThan(changes[1] ?? 0)
  })

  it('works over a neighbour graph, and rejects alpha outside (0, 1)', () => {
    const f = labelPropagation({ kernel: 'knn', nNeighbors: 3 }).fit(chain)
    expect(f.transduction).toEqual(gold)
    expect(
      toFlat(
        f.predict([
          [0.3, 0.1],
          [0.3, 1.9],
        ]),
      ),
    ).toEqual([0, 1])
    expect(() => labelSpreading({ alpha: 1 }).fit(chain)).toThrow(/alpha/)
  })

  it('stops by tolerance (converged) or by the iteration cap (completed)', () => {
    const base = { kernel: 'rbf', gamma: 1, nNeighbors: 7, alpha: 0.2, tol: 1e-3 } as const
    expect(
      runAlgorithm(labelPropagationAlgorithm(chain, { ...base, maxIterations: 1000 }), { maxSteps: 1000 }).status,
    ).toBe('converged')
    expect(
      runAlgorithm(labelPropagationAlgorithm(chain, { ...base, maxIterations: 2, tol: 1e-12 }), { maxSteps: 1000 })
        .status,
    ).toBe('completed')
  })
})

describe('Laplacian regularised least squares', () => {
  const chain = {
    x: [
      [0, 0],
      [0.2, 0],
      [0.4, 0],
      [0.6, 0],
      [0, 2],
      [0.2, 2],
      [0.4, 2],
      [0.6, 2],
    ],
    y: [0, -1, -1, -1, 1, -1, -1, -1],
  }

  it('without the graph term is kernel ridge on the labelled rows, in closed form', () => {
    const x = [[0], [1], [2], [3]]
    const y = [1, Number.NaN, 3, Number.NaN]
    const f = laplacianRlsRegressor({ gamma: 0.5, gammaA: 0.1, gammaI: 0 }).fit({ x, y })
    // alpha_l = (K_ll + gammaA l I)^{-1} y_l with l = 2 labelled rows, zero on the unlabelled ones.
    const k = (a: number, b: number): number => Math.exp(-0.5 * (a - b) ** 2)
    const kll = [
      [1 + 0.2, k(0, 2)],
      [k(0, 2), 1 + 0.2],
    ]
    const alpha = toFlat(solve(kll, [1, 3]))
    const want = (q: number): number => (alpha[0] ?? 0) * k(0, q) + (alpha[1] ?? 0) * k(2, q)
    const got = toFlat(f.predict([[1], [2.5]]))
    expect(got[0]).toBeCloseTo(want(1), 10)
    expect(got[1]).toBeCloseTo(want(2.5), 10)
  })

  it('a session with the decision surface subscribed runs on unlabelled (NaN) targets', () => {
    // The surface draws the training rows with their targets, and a NaN target used to make the record throw at step 0.
    const x = [[0], [1], [2], [3]]
    const y = [1, Number.NaN, 3, Number.NaN]
    const s = laplacianRlsRegressor({ gamma: 0.5, gammaA: 0.1, gammaI: 0 }).session(
      { x, y },
      { mode: 'eager', logs: { 'model/decision-surface': Log() } },
    )
    s.advance()
    const surface = s.probe(s.t, 'model/decision-surface') as {
      readonly rows?: { readonly points: unknown[]; readonly targets?: unknown }
    }
    expect(surface.rows?.points).toHaveLength(4)
    expect(surface.rows?.targets).toBeUndefined()
  })

  it('lowers the graph smoothness of the expansion as the intrinsic penalty grows, and classifies the chains', () => {
    const smooth = (gammaI: number): number => {
      const run = traced(
        laplacianRlsAlgorithm(
          chain,
          {
            kernel: 'rbf',
            gamma: 2,
            degree: 3,
            coef0: 1,
            gammaA: 0.01,
            gammaI,
            nNeighbors: 3,
            graphGamma: 8,
            normalised: false,
          },
          'classification',
        ),
        3,
      )
      return metricSeries(run.run, 'smoothness').values.at(-1) ?? Number.NaN
    }
    expect(smooth(5)).toBeLessThan(smooth(0))
    const f = laplacianRlsClassifier({ gamma: 2, gammaA: 0.01, gammaI: 5, nNeighbors: 3, graphGamma: 8 }).fit(chain)
    expect(toFlat(f.predict(chain.x))).toEqual([0, 0, 0, 0, 1, 1, 1, 1])
  })
})

describe('the transductive SVM', () => {
  it('switches labels until the margin sits in the gap between the clusters', () => {
    const x = [[-2.4], [-2.1], [-1.9], [-1.7], [-1.5], [1.5], [1.7], [1.9], [2.1], [2.4]]
    const est = s3vm({ estimator: svc({ kernel: 'linear', C: 10 }), unlabelledWeight: 1, startWeight: 0.05 })
    const f = est.fit({ x, y: [0, -1, -1, -1, -1, -1, -1, -1, -1, 1] })
    expect(f.transduction).toEqual(truth)
    expect(toFlat(f.predict([[-1.8], [1.8]]))).toEqual([0, 1])
    expect(f.params.stop).toBe('converged')
    // The boundary is in the gap: the decision function changes sign between the clusters.
    const d = toFlat(f.decisionFunction([[-1], [0], [1]]))
    expect((d[0] ?? 0) * (d[2] ?? 0)).toBeLessThan(0)
  })
})

describe('label propagation and spreading on a given graph', () => {
  // Two groups of twelve nodes, dense inside and sparse across, one node of each labelled.
  const x = adjacencyMatrix(
    stochasticBlockModel(
      key(2),
      [12, 12],
      [
        [0.6, 0.05],
        [0.05, 0.6],
      ],
    ),
  )
  const y = Array.from({ length: 24 }, (_, i) => (i === 0 ? 0 : i === 12 ? 1 : -1))

  it('reaches the harmonic solution and the closed form of spreading', () => {
    const propagated = labelPropagation({ kernel: 'precomputed', tol: 1e-12, maxIterations: 5000 }).fit({ x, y })
    const exact = harmonicLabels(x, y)
    const wanted = toArray(exact.scores) as number[][]
    for (const [i, row] of propagated.labelDistributions.entries())
      for (const [c, v] of row.entries()) expect(v).toBeCloseTo(wanted[i]?.[c] as number, 8)
    expect(propagated.transduction).toEqual(exact.labels)
    const spread = labelSpreading({ kernel: 'precomputed', alpha: 0.5, tol: 1e-12, maxIterations: 5000 }).fit({ x, y })
    const closed = toArray(spreadLabels(x, y, { alpha: 0.5 }).scores) as number[][]
    for (const [i, row] of spread.labelDistributions.entries())
      for (const [c, v] of row.entries()) expect(v).toBeCloseTo(closed[i]?.[c] as number, 8)
    expect(propagated.transduction.filter((v, i) => v === (i < 12 ? 0 : 1)).length).toBeGreaterThan(20)
  })

  it('labels a new node from its own edges, and leaves a node with no edge out of it', () => {
    const fitted = labelPropagation({ kernel: 'precomputed' }).fit({ x, y })
    const fromSecond = Array.from({ length: 24 }, (_, i) => (i >= 12 && i < 16 ? 1 : 0))
    expect(toFlat(fitted.predict([fromSecond]))).toEqual([1])
    const alone = labelPropagation({ kernel: 'precomputed' }).fit({
      x: [
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 0],
      ],
      y: [0, -1, 1],
    })
    expect(alone.transduction.slice(0, 2)).toEqual([0, 0])
    expect(() =>
      labelPropagation({ kernel: 'precomputed' }).fit({
        x: [
          [0, 1],
          [0, 0],
        ],
        y: [0, Number.NaN],
      }),
    ).toThrow(/symmetric/)
  })
})

describe('exact graph labelling', () => {
  // sklearn.semi_supervised.LabelPropagation and LabelSpreading (rbf, gamma 0.5, alpha 0.3) run to tol 1e-15 on these rows.
  const x = [[0], [0.5], [1.1], [1.9], [3], [3.4], [4.2], [5]]
  const y = [0, -1, -1, -1, 1, -1, -1, 2]
  const w = pairwiseKernels(x, undefined, 'rbf', { gamma: 0.5 })

  it('the harmonic solution is the limit of scikit-learn label propagation', () => {
    const sklearn = [
      [1, 0, 0],
      [0.7242814001268688, 0.241417744481398, 0.03430085539173316],
      [0.6213188631067287, 0.33171340054313936, 0.046967736350132024],
      [0.416737027684737, 0.5033508666035663, 0.0799121057116967],
      [0, 1, 0],
      [0.09909647189727486, 0.6263059973941543, 0.27459753070857096],
      [0.05325991403288884, 0.485406603530524, 0.4613334824365871],
      [0, 0, 1],
    ]
    const exact = harmonicLabels(w, y)
    expect(toFlat(exact.scores)).toEqual(sklearn.flat().map((v) => expect.closeTo(v, 9)))
    expect(exact.labels).toEqual([0, 0, 0, 1, 1, 1, 1, 2])
    expect(exact.classes).toEqual([0, 1, 2])
  })

  it('the closed form of spreading is the limit of scikit-learn label spreading', () => {
    const sklearn = [
      [0.9903582392837744, 0.008829362118699795, 0.0008123985975258773],
      [0.9032568846381775, 0.08873245915229562, 0.008010656209526892],
      [0.7478671752277325, 0.23099329100175361, 0.02113953377051384],
      [0.3277897296585901, 0.6017613578583999, 0.07044891248301006],
      [0.008485408556730615, 0.9492668908498962, 0.04224770059337319],
      [0.023665783312273037, 0.6358974068979644, 0.34043680978976265],
      [0.007601434169876713, 0.36324128214072576, 0.6291572836893975],
      [0.0007892452971740041, 0.04270733638270946, 0.9565034183201165],
    ]
    const exact = spreadLabels(w, y, { alpha: 0.3 })
    expect(toFlat(exact.scores)).toEqual(sklearn.flat().map((v) => expect.closeTo(v, 9)))
    expect(exact.labels).toEqual([0, 0, 0, 1, 1, 1, 2, 2])
  })

  it('rows no label reaches keep zero scores and the label -1', () => {
    // Two components: {0, 1} with a label, {2, 3} without.
    const a = [
      [0, 1, 0, 0],
      [1, 0, 0, 0],
      [0, 0, 0, 1],
      [0, 0, 1, 0],
    ]
    const h = harmonicLabels(a, [1, -1, -1, -1])
    expect(h.labels).toEqual([1, 1, -1, -1])
    expect(toArray(h.scores)).toEqual([[1], [1], [0], [0]])
    expect(spreadLabels(a, [1, -1, -1, -1]).labels).toEqual([1, 1, -1, -1])
    expect(() => spreadLabels(a, [1, -1, -1, -1], { alpha: 1 })).toThrow(/alpha/)
  })
})

describe('self-training rounds', () => {
  const x = [[0], [0.2], [0.4], [0.6], [5], [5.2], [5.4], [5.6], [5.8]]
  const y = [0, -1, -1, -1, 1, -1, -1, -1, -1]

  it('keep the confidence, the proposed rows and their count per class', () => {
    const alg = selfTrainingAlgorithm(
      { x, y },
      { estimator: gaussianNaiveBayes(), criterion: 'k_best_per_class', threshold: 0.75, kBest: 1, maxIterations: 10 },
    )
    const run = runAlgorithm(alg, { maxSteps: 1 })
    expect(run.state.round).toBe(1)
    expect(run.state.confidence).toHaveLength(9)
    expect(run.state.proposed).toHaveLength(2)
    expect(run.state.proposedPerClass).toEqual([1, 1])
    const full = runAlgorithm(alg, { maxSteps: 20 })
    expect(full.state.labels).toEqual([0, 0, 0, 0, 1, 1, 1, 1, 1])
  })

  it('scores only the unlabelled rows, and chooses as the scoring of every row does', () => {
    // 60 rows in two overlapping clusters, 3 of each class labelled. With fullConfidence every row is scored each round
    // (the code before scored only the unlabelled rows when it chose, and every row since the state showed confidence).
    const shift = toArray(mul(normal(key(3), [60, 2]), 1.2)) as number[][]
    const rows = shift.map((p, i) => p.map((v) => v + (i % 2 === 0 ? 1 : -1)))
    const labels = rows.map((_, i) => (i < 6 ? i % 2 : -1))
    const criteria = ['threshold', 'k_best', 'k_best_per_class'] as const
    for (const base of [gaussianNaiveBayes(), linearModel({ family: 'binomial', alpha: 0.5 })]) {
      for (const criterion of criteria) {
        const hyper = { estimator: base, criterion, threshold: 0.8, kBest: 5, maxIterations: 6 }
        const lean = runAlgorithm(selfTrainingAlgorithm({ x: rows, y: labels }, hyper), { maxSteps: 3, seed: 0 }).state
        const fullHyper = { ...hyper, fullConfidence: true }
        const full = runAlgorithm(selfTrainingAlgorithm({ x: rows, y: labels }, fullHyper), {
          maxSteps: 3,
          seed: 0,
        }).state
        expect([lean.labels, lean.iter, lean.proposed, lean.proposedPerClass]).toEqual([
          full.labels,
          full.iter,
          full.proposed,
          full.proposedPerClass,
        ])
        expect(lean.meanConfidence).toBe(full.meanConfidence)
        // The lean state holds the confidence of the rows unlabelled when the round began, NaN for the others.
        const open = lean.iter.map((t) => t === -1 || t === lean.round)
        expect(lean.confidence).toEqual(full.confidence.map((c, r) => (open[r] ? c : Number.NaN)))
        expect(full.confidence.every(Number.isFinite)).toBe(true)
      }
    }
  })

  it('k_best takes the most confident rows whatever their class', () => {
    const alg = selfTrainingAlgorithm(
      { x, y },
      { estimator: gaussianNaiveBayes(), criterion: 'k_best', threshold: 0.75, kBest: 3, maxIterations: 10 },
    )
    const s = runAlgorithm(alg, { maxSteps: 1 }).state
    expect(s.proposed).toHaveLength(3)
    const conf = s.confidence
    const chosen = Math.min(...s.proposed.map((r) => conf[r] ?? 0))
    const left = y.flatMap((v, i) => (v === -1 && !s.proposed.includes(i) ? [conf[i] ?? 0] : []))
    expect(Math.max(...left)).toBeLessThanOrEqual(chosen)
  })
})
