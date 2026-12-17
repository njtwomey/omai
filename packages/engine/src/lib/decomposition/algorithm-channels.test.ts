import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { toRows } from '../base/index.ts'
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
  toArray,
  toFlat,
  transpose,
  where,
} from '../tensor/index.ts'
import { plsChannels } from './cross-decomposition.ts'
import { dictionaryLearningChannels } from './dictionary-learning.ts'
import { miniBatchDictionaryLearningChannels } from './dictionary-learning-online.ts'
import { fastIcaChannels, fastIcaDeflationChannels } from './ica.ts'
import * as D from './index.ts'
import { ldaChannels } from './lda.ts'
import { miniBatchNmfChannels } from './minibatch-nmf.ts'
import { nmfChannels } from './nmf.ts'
import { contrastiveIcaChannels } from './nonlinear-ica.ts'
import { ojaPcaChannels } from './oja.ts'
import { incrementalPcaChannels, pcaChannels, powerPcaChannels } from './pca.ts'
import { factorAnalysisChannels } from './probabilistic.ts'
import { robustPcaChannels } from './robust-pca.ts'
import { truncatedSvdChannels } from './truncated-svd.ts'

const N = 12
const i = arange(N)
const c0 = mul(sin(i), 3)
const c1 = add(cos(mul(i, 2)), mul(c0, 0.5))
const c2 = mul(sin(add(mul(i, 5), 1)), 0.2)
const c3 = sub(mod(i, 5), 2)
const x3 = stack([c0, c1, c2], 1)
const wobble = mul(sin(mul(i, 11)), 0.1)
const y2 = stack([add(add(c0, c1), wobble), sub(c3, c0)], 1)
const x3Rows = toRows(toFlat(x3), N, 3)
const y2Rows = toRows(toFlat(y2), N, 2)
const rowIndex = reshape(arange(8), [8, 1])
const columnIndex = reshape(arange(5), [1, 5])
const positive = add(
  mul(add(sin(mul(rowIndex, 0.7)), 1.2), add(cos(mul(columnIndex, 0.9)), 1.5)),
  mul(mod(add(rowIndex, columnIndex), 3), 0.2),
)
const positiveRows = toRows(toFlat(positive), 8, 5)
const w0 = toRows(toFlat(add(mod(arange(16), 3), 1)), 8, 2)
const h0 = toRows(toFlat(add(mod(arange(10), 4), 1)), 2, 5)
const docIndex = reshape(arange(6), [6, 1])
const wordIndex = reshape(arange(8), [1, 8])
const counts = add(where(equal(mod(docIndex, 2), floor(div(wordIndex, 4))), 5, 0), mod(add(docIndex, wordIndex), 2))
const countRows = toRows(toFlat(counts), 6, 8)
const topics0 = toRows(toFlat(add(mod(arange(16), 5), 1)), 2, 8)
const t20 = arange(20)
const sine = sin(mul(t20, 0.7))
const saw = sub(mod(t20, 5), 2)
const mixed = stack([add(sine, mul(saw, 0.5)), add(mul(sine, 0.4), saw)], 1)
const sources = toRows(toFlat(transpose(mixed)), 2, 20)
const identity2 = toRows(toFlat(eye(2)), 2, 2)
const xt = arange(16)
const xx = stack([sin(mul(xt, 1.3)), cos(mul(xt, 0.7)), sin(mul(xt, 0.4)), cos(mul(xt, 2.1))], 1)
const exMatrix = () => toArray(xx) as number[][]
const exColumns = () => [0, 1, 2, 3].map((j) => exMatrix().map((r) => r[j] as number))
const exIdentity = () => [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((c) => (r === c ? 1 : 0)))
const exPositive = () => exMatrix().map((r) => r.map((v) => v + 2))
const exAtoms = () => [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 0.6, 0.8],
]
const exW = () => exMatrix().map((_, r) => [1 + (r % 3), 1 + (r % 2)])
const exH = () => [
  [1, 0.5, 0.2, 0.1],
  [0.1, 0.2, 0.5, 1],
]
const exBatches = [
  [0, 8],
  [8, 16],
] as const

describeAlgorithmChannels([
  algorithmRow(
    () => D.contrastiveIcaAlgorithm({ x: mixed, u: floor(div(t20, 5)) }, { steps: 12 }),
    contrastiveIcaChannels,
    15,
  ),
  algorithmRow(() => D.plsAlgorithm(x3Rows, y2Rows, 'regression', 2), plsChannels, 4),
  algorithmRow(
    () => D.miniBatchDictionaryLearningAlgorithm(exMatrix(), exAtoms(), { batchSize: 4 }),
    miniBatchDictionaryLearningChannels,
    20,
  ),
  algorithmRow(
    () => D.dictionaryLearningAlgorithm(exMatrix(), exAtoms(), { alpha: 0.1 }),
    dictionaryLearningChannels,
    20,
  ),
  algorithmRow(() => D.fastIcaAlgorithm(exColumns(), exIdentity()), fastIcaChannels, 20),
  algorithmRow(() => D.fastIcaDeflationAlgorithm(sources, identity2), fastIcaDeflationChannels, 40),
  algorithmRow(() => D.ldaAlgorithm(countRows, topics0), ldaChannels, 10),
  algorithmRow(() => D.miniBatchNmfAlgorithm(positiveRows, w0, h0, { batchSize: 4 }), miniBatchNmfChannels, 20),
  algorithmRow(() => D.nmfAlgorithm(exPositive(), exW(), exH()), nmfChannels, 20),
  algorithmRow(() => D.ojaPcaAlgorithm(xx, { nComponents: 2 }), ojaPcaChannels, 20),
  algorithmRow(() => D.pcaSvdAlgorithm(x3, 2), pcaChannels, 4),
  algorithmRow(() => D.sparsePcaAlgorithm(xx, 2), pcaChannels, 20),
  algorithmRow(() => D.powerPcaAlgorithm(x3, 2), powerPcaChannels, 4),
  algorithmRow(() => D.incrementalPcaAlgorithm(xx, 2, exBatches), incrementalPcaChannels, 20),
  algorithmRow(() => D.factorAnalysisAlgorithm(xx, 2), factorAnalysisChannels, 20),
  algorithmRow(() => D.robustPcaAlgorithm(xx), robustPcaChannels, 20),
  algorithmRow(() => D.truncatedSvdAlgorithm(x3, 2, { solver: 'full' }), truncatedSvdChannels, 4),
])
