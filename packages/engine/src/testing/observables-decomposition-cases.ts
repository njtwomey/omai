/**
 * The table of the observability test of decomposition: one row per indexed algorithm and estimator, each a small problem that
 * runs in a few milliseconds. The data are built with the tensor library: twelve rows of four smooth columns for the
 * projections and the regressions on them, a positive matrix of eight rows and five columns for the factorisations, a
 * corpus of six documents over eight words, a mixture of two sources, and a low-rank matrix with a few spikes. Not part of the
 * public API: `lib/decomposition/observables.test.ts` reads it, with the exemptions beside it.
 */

import { toRows } from '../lib/base/index.ts'
import * as D from '../lib/decomposition/index.ts'
import {
  add,
  arange,
  cos,
  div,
  equal,
  eye,
  floor,
  mod,
  mul,
  reshape,
  sin,
  stack,
  sub,
  toFlat,
  transpose,
  where,
} from '../lib/tensor/index.ts'
import {
  bayesianCase,
  estimatorCase,
  failureFixture,
  methodCase,
  type ObservableCase,
  solverCase,
} from '../lib/trace/index.ts'

// The data. Row i of the design has the columns 3 sin(i), cos(2i) plus half the first, 0.2 sin(5i + 1) and (i mod 5) - 2.
const N = 12
const i = arange(N)
const c0 = mul(sin(i), 3)
const c1 = add(cos(mul(i, 2)), mul(c0, 0.5))
const c2 = mul(sin(add(mul(i, 5), 1)), 0.2)
const c3 = sub(mod(i, 5), 2)
// Loadings of six features on two factors, and the same so large that the criterion overflows.
const pattern = [
  [0.8, 0.1],
  [0.7, 0.2],
  [0.6, 0.6],
  [0.2, 0.8],
  [0.1, 0.7],
  [0.5, -0.4],
]
const hugePattern = pattern.map((row) => row.map((v) => v * 1e160))
const x4 = stack([c0, c1, c2, c3], 1)
const x3 = stack([c0, c1, c2], 1)
// Two responses and one, linear in the design with a little wobble.
const wobble = mul(sin(mul(i, 11)), 0.1)
const y2 = stack([add(add(c0, c1), wobble), sub(c3, c0)], 1)
const y1 = add(sub(mul(c0, 2), c1), wobble)
const x3Rows = toRows(toFlat(x3), N, 3)
const y2Rows = toRows(toFlat(y2), N, 2)
// A positive matrix of eight rows and five columns, and the same as plain rows.
const rowIndex = reshape(arange(8), [8, 1])
const columnIndex = reshape(arange(5), [1, 5])
const positive = add(
  mul(add(sin(mul(rowIndex, 0.7)), 1.2), add(cos(mul(columnIndex, 0.9)), 1.5)),
  mul(mod(add(rowIndex, columnIndex), 3), 0.2),
)
const positiveRows = toRows(toFlat(positive), 8, 5)
const w0 = toRows(toFlat(add(mod(arange(16), 3), 1)), 8, 2)
const h0 = toRows(toFlat(add(mod(arange(10), 4), 1)), 2, 5)
// A corpus of six documents over eight words: even documents use the first four words, odd ones the last four.
const docIndex = reshape(arange(6), [6, 1])
const wordIndex = reshape(arange(8), [1, 8])
const counts = add(where(equal(mod(docIndex, 2), floor(div(wordIndex, 4))), 5, 0), mod(add(docIndex, wordIndex), 2))
const countRows = toRows(toFlat(counts), 6, 8)
const topics0 = toRows(toFlat(add(mod(arange(16), 5), 1)), 2, 8)
// Two sources, a sine and a saw, mixed into two signals.
const t20 = arange(20)
const sine = sin(mul(t20, 0.7))
const saw = sub(mod(t20, 5), 2)
const mixed = stack([add(sine, mul(saw, 0.5)), add(mul(sine, 0.4), saw)], 1)
const sources = toRows(toFlat(transpose(mixed)), 2, 20)
const identity2 = toRows(toFlat(eye(2)), 2, 2)
// A rank-one matrix of eight rows and six columns with a few large entries.
const lowRankRows = reshape(arange(8), [8, 1])
const lowRankColumns = reshape(arange(6), [1, 6])
const spiked = add(
  mul(add(lowRankRows, 1), add(lowRankColumns, 1)),
  where(equal(mod(add(lowRankRows, lowRankColumns), 7), 0), 30, 0),
)
// A wide design, for the random projection.
const wide = sin(mul(reshape(arange(12), [12, 1]), reshape(arange(10), [1, 10])))

// The failure fixtures: an all-zero design (a variance of 0 over 0), the design scaled by 1e200 (every square overflows) and a
// target that is constant (a partial least squares step that has nothing left to explain).
const flat = mul(x3, 0)
const hugeX3 = mul(x3, 1e200)
const hugePositiveRows = positiveRows.map((row) => row.map((v) => v * 1e200))
const constantY = toRows(toFlat(mul(y2, 0)), N, 2)

// Why a method has no objective or stop-test metric: the judgement of the audit, by group of methods.
const closedForm =
  'a closed-form decomposition (one SVD or eigen-solve): it iterates nothing, so it has no objective and no stop test'
const oneBatchPerStep =
  'one batch folded in per step by a closed-form update: no objective across batches and no stop test'
const perComponent =
  'one component per step, each found on the residual of the last: each step is its own problem, so there is no objective across steps and no stop test'
const fixedPasses = 'a fixed number of passes by design: there is no stop test'

const designOnly = { x: x4 }
const regression = { x: x4, y: y1 }
const twoResponses = { x: x3, y: y2 }
const plainFit = 'the fit is one call that has no session: the tape is what the tracer it is given receives'

/** The cases of decomposition. */
const standardised = 'the columns are standardised first, so large values cannot overflow the network'

export const cases: readonly ObservableCase[] = [
  // algorithms
  solverCase('pcaSvdAlgorithm', () => D.pcaSvdAlgorithm(x3, 2), {
    steps: 4,
    skip: { R3: closedForm },
    failure: failureFixture(() => D.pcaSvdAlgorithm(flat, 2)),
  }),
  solverCase('powerPcaAlgorithm', () => D.powerPcaAlgorithm(x3, 2), {
    randomSteps: true,
    steps: 4,
    skip: { R3: perComponent },
    failure: failureFixture(() => D.powerPcaAlgorithm(flat, 2)),
  }),
  solverCase('truncatedSvdAlgorithm', () => D.truncatedSvdAlgorithm(x3, 2, { solver: 'full' }), {
    steps: 4,
    skip: { R3: closedForm },
    failure: failureFixture(() => D.truncatedSvdAlgorithm(hugeX3, 2, { solver: 'full' })),
  }),
  solverCase('plsAlgorithm', () => D.plsAlgorithm(x3Rows, y2Rows, 'regression', 2), {
    steps: 4,
    skip: { R3: perComponent },
    failure: failureFixture(() => D.plsAlgorithm(x3Rows, constantY, 'regression', 2)),
  }),
  solverCase('fastIcaDeflationAlgorithm', () => D.fastIcaDeflationAlgorithm(sources, identity2), { steps: 40 }),
  solverCase('miniBatchNmfAlgorithm', () => D.miniBatchNmfAlgorithm(positiveRows, w0, h0, { batchSize: 4 }), {
    steps: 20,
    failure: failureFixture(() => D.miniBatchNmfAlgorithm(hugePositiveRows, w0, h0, { batchSize: 4 })),
  }),
  bayesianCase('ldaAlgorithm', () => D.ldaAlgorithm(countRows, topics0), { randomSteps: true, steps: 10 }),
  solverCase('obliqueRotationAlgorithm', () => D.obliqueRotationAlgorithm(pattern, 'oblimin'), {
    steps: 200,
    failure: failureFixture(() => D.obliqueRotationAlgorithm(hugePattern, 'oblimin')),
  }),
  // estimators: projections and the variants of PCA
  estimatorCase('pca', () => D.pca.with({ nComponents: 2 }), designOnly, {
    steps: 4,
    skip: { R3: closedForm },
    failure: failureFixture(() => D.pcaSvdAlgorithm(flat, 2)),
  }),
  estimatorCase('incrementalPca', () => D.incrementalPca.with({ nComponents: 2, batchSize: 4 }), designOnly, {
    steps: 6,
    skip: { R3: oneBatchPerStep },
  }),
  estimatorCase('sparsePca', () => D.sparsePca.with({ nComponents: 2 }), designOnly, {
    startOnly: true,
    steps: 30,
    skip: { R3: perComponent },
  }),
  estimatorCase('truncatedSvd', () => D.truncatedSvd.with({ nComponents: 2, solver: 'full' }), designOnly, {
    steps: 4,
    skip: { R3: closedForm },
    failure: failureFixture(() => D.truncatedSvdAlgorithm(hugeX3, 2, { solver: 'full' })),
  }),
  estimatorCase('probabilisticPca', () => D.probabilisticPca.with({ nComponents: 2 }), designOnly, {
    steps: 4,
    skip: { R3: closedForm },
    failure: failureFixture(() => D.pcaSvdAlgorithm(flat, 2)),
  }),
  estimatorCase('ojaPca', () => D.ojaPca.with({ nComponents: 2, batchSize: 4, epochs: 3 }), designOnly, {
    startOnly: true,
    steps: 12,
    skip: { 'R3.stop': fixedPasses },
    failure: failureFixture(() => D.ojaPcaAlgorithm(x3, { nComponents: 2, rate: 1e200, batchSize: 4, epochs: 3 })),
  }),
  estimatorCase('factorAnalysis', () => D.factorAnalysis.with({ nComponents: 2, maxIter: 30 }), designOnly, {
    steps: 30,
    failure: failureFixture(() => D.factorAnalysisAlgorithm(flat, 2)),
  }),
  estimatorCase('robustPca', () => D.robustPca.with({ maxIter: 30 }), { x: spiked }, { steps: 30 }),
  estimatorCase('randomProjection', () => D.randomProjection({ nComponents: 4 }), { x: wide }, { plain: plainFit }),
  // estimators: independent components, non-negative factors and topics
  estimatorCase('fastIca', () => D.fastIca.with({ nComponents: 2 }), { x: mixed }, { randomSteps: true, steps: 40 }),
  estimatorCase(
    'nmf',
    () => D.nmf.with({ nComponents: 2, maxIter: 30 }),
    { x: positive },
    {
      steps: 30,
      failure: failureFixture(() => D.nmfAlgorithm(hugePositiveRows, w0, h0)),
    },
  ),
  estimatorCase(
    'miniBatchNmf',
    () => D.miniBatchNmf.with({ nComponents: 2, batchSize: 4, maxIter: 20 }),
    { x: positive },
    {
      steps: 20,
      failure: failureFixture(() => D.miniBatchNmfAlgorithm(hugePositiveRows, w0, h0, { batchSize: 4 })),
    },
  ),
  estimatorCase(
    'latentDirichletAllocation',
    () => D.latentDirichletAllocation.with({ nComponents: 2, maxIter: 6 }),
    { x: counts },
    { randomSteps: true, kind: 'bayesian', steps: 10 },
  ),
  // estimators: dictionaries
  estimatorCase('dictionaryLearning', () => D.dictionaryLearning.with({ nComponents: 3, maxIter: 8 }), designOnly, {
    steps: 10,
  }),
  estimatorCase(
    'miniBatchDictionaryLearning',
    () => D.miniBatchDictionaryLearning.with({ nComponents: 3, batchSize: 4, maxIter: 8 }),
    designOnly,
    { startOnly: true, steps: 10 },
  ),
  estimatorCase(
    'sparseCoder',
    () => D.sparseCoder({ dictionary: identity2, transformNonzeroCoefs: 1 }),
    { x: x3 },
    {
      plain: plainFit,
    },
  ),
  methodCase('solver', 'convolutionalDictionaryMethod', () => D.convolutionalDictionaryMethod, {
    startOnly: true,
    steps: 4,
    config: { n: 60, pulses: 1, pulseLength: 6, occurrences: 2, filters: 1, length: 6, codeSteps: 5, filterSteps: 5 },
  }),
  // nonlinear ICA by contrastive learning: three segments of the twelve rows
  solverCase(
    'contrastiveIcaAlgorithm',
    () => D.contrastiveIcaAlgorithm({ x: x3, u: floor(div(i, 4)) }, { steps: 4, hidden: [4] }),
    { randomSteps: true, steps: 6, skip: { 'R7.failure': standardised } },
  ),
  estimatorCase(
    'timeContrastiveLearning',
    () => D.timeContrastiveLearning.with({ steps: 4, hidden: [4] }),
    { x: x3, y: floor(div(i, 4)) },
    { randomSteps: true, steps: 6, skip: { 'R7.failure': standardised } },
  ),
  estimatorCase(
    'permutationContrastiveLearning',
    () => D.permutationContrastiveLearning.with({ steps: 4 }),
    { x: x3 },
    { randomSteps: true, steps: 6, skip: { 'R7.failure': standardised } },
  ),
  estimatorCase(
    'generalisedContrastiveLearning',
    () => D.generalisedContrastiveLearning.with({ steps: 4 }),
    { x: x3, y: c3 },
    { randomSteps: true, steps: 6, skip: { 'R7.failure': standardised } },
  ),
  // estimators: cross-decomposition and the regressions on components
  estimatorCase('plsRegression', () => D.plsRegression.with({ nComponents: 2 }), twoResponses, {
    steps: 4,
    skip: { R3: perComponent },
    failure: failureFixture(() => D.plsAlgorithm(x3Rows, constantY, 'regression', 2)),
  }),
  estimatorCase('plsCanonical', () => D.plsCanonical.with({ nComponents: 2 }), twoResponses, {
    steps: 4,
    skip: { R3: perComponent },
  }),
  estimatorCase('cca', () => D.cca.with({ nComponents: 2 }), twoResponses, { steps: 4, skip: { R3: perComponent } }),
  estimatorCase('plsSvd', () => D.plsSvd({ nComponents: 2 }), twoResponses, { plain: plainFit }),
  estimatorCase('pcr', () => D.pcr({ nComponents: 2 }), regression, { plain: plainFit }),
  estimatorCase('reducedRankRegression', () => D.reducedRankRegression({ rank: 1 }), twoResponses, { plain: plainFit }),
  estimatorCase('regularisedCca', () => D.regularisedCca({ nComponents: 2 }), twoResponses, { plain: plainFit }),
]

/** The indexed algorithms and estimators with no case, each with why. */
export const notCovered: Readonly<Record<string, string>> = {}
