import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { item, tensor, type Value } from '../tensor/index.ts'
import * as L from './index.ts'

// Each loss that takes two tensors refuses a pair of shapes it would otherwise broadcast into a wrong answer, and still
// takes the shapes it documents. The mismatched pairs are ones the losses took silently before, except for the losses on
// class indices that already failed later in a gather: there the pair checks that the loss's own check now names it.

const column = tensor([[0.2], [0.4], [0.7], [0.1]])
const row = tensor([0.3, 0.5, 0.6, 0.9])
const logits = tensor([
  [0.1, 0.2, 0.3],
  [0.3, -0.2, 0.5],
])
const probs = tensor([
  [0.2, 0.3, 0.5],
  [0.6, 0.1, 0.3],
])
const hot = tensor([
  [0, 0, 1],
  [1, 0, 0],
])
const labels = tensor([2, 0])
const tooMany = tensor([2, 0, 1])
// One label for a batch of two rows, and the labels as a column: both were broadcast before.
const oneLabel = tensor([2])
const labelColumn = tensor([[2], [0]])
const oneHotRow = tensor([[0, 0, 1]])
const scores = tensor([
  [0.3, -1.2, 2, 0.7],
  [0.5, 0.15, -0.7, 1.9],
])
const relevance = tensor([
  [2, 0, 1, 1],
  [0, 3, 1, 0],
])
const embeddings = tensor([
  [1, 0.2],
  [0.9, 0.1],
  [-0.3, 1],
  [-0.2, 0.8],
])
const classes = tensor([0, 0, 1, 1])
const other = tensor([
  [0.5, 0.1],
  [0.2, 0.7],
  [-0.4, 0.3],
])
const chosen = tensor([-0.3, -0.5, -0.6, -0.9])
const rejected = tensor([[-0.2], [-0.4], [-0.7], [-0.1]])
const signs = tensor([1, -1, 1, -1])
const classColumn = tensor([[0], [0], [1], [1]])

/** A loss, a call it documents, and a call with shapes it must refuse. */
type Case = readonly [name: string, ok: () => Value, mismatched: () => Value]

const cases: readonly Case[] = [
  ['categoricalFocal', () => L.categoricalFocal(logits, labels), () => L.categoricalFocal(logits, tooMany)],
  ['multiLabelSoftMargin', () => L.multiLabelSoftMargin(logits, hot), () => L.multiLabelSoftMargin(column, row)],
  ['crossEntropy (indices)', () => L.crossEntropy(logits, labels), () => L.crossEntropy(logits, labelColumn)],
  ['crossEntropy (probabilities)', () => L.crossEntropy(logits, hot), () => L.crossEntropy(logits, oneHotRow)],
  ['nllLoss', () => L.nllLoss(logits, labels), () => L.nllLoss(logits, tooMany)],
  [
    'generalisedCrossEntropy',
    () => L.generalisedCrossEntropy(logits, labels),
    () => L.generalisedCrossEntropy(logits, tooMany),
  ],
  [
    'truncatedCrossEntropy',
    () => L.truncatedCrossEntropy(logits, labels),
    () => L.truncatedCrossEntropy(logits, tooMany),
  ],
  [
    'symmetricCrossEntropy',
    () => L.symmetricCrossEntropy(logits, labels),
    () => L.symmetricCrossEntropy(logits, tooMany),
  ],
  ['probabilityMae', () => L.probabilityMae(logits, labels), () => L.probabilityMae(logits, tooMany)],
  ['bootstrapped', () => L.bootstrapped(logits, labels), () => L.bootstrapped(logits, tooMany)],
  ['biTemperedLogistic', () => L.biTemperedLogistic(logits, labels), () => L.biTemperedLogistic(logits, oneLabel)],
  ['crammerSinger', () => L.crammerSinger(logits, labels), () => L.crammerSinger(logits, tooMany)],
  ['westonWatkins', () => L.westonWatkins(logits, labels), () => L.westonWatkins(logits, tooMany)],
  ['evidentialNll', () => L.evidentialNll(probs, labels), () => L.evidentialNll(probs, oneLabel)],
  ['lovaszSoftmax', () => L.lovaszSoftmax(probs, labels), () => L.lovaszSoftmax(probs, labelColumn)],
  ['dice (indices)', () => L.dice(probs, labels), () => L.dice(probs, oneLabel)],
  ['dice (one-hot)', () => L.dice(probs, hot), () => L.dice(probs, oneHotRow)],
  ['tversky', () => L.tversky(probs, hot), () => L.tversky(probs, oneLabel)],
  ['focalTversky', () => L.focalTversky(probs, hot), () => L.focalTversky(probs, oneHotRow)],
  ['rankNet', () => L.rankNet(scores, relevance), () => L.rankNet(scores, row)],
  ['pairwiseHinge', () => L.pairwiseHinge(scores, relevance), () => L.pairwiseHinge(scores, row)],
  ['lambdaRank', () => L.lambdaRank(scores, relevance), () => L.lambdaRank(scores, row)],
  ['listNet', () => L.listNet(scores, relevance), () => L.listNet(scores, row)],
  ['softmaxRanking', () => L.softmaxRanking(scores, relevance), () => L.softmaxRanking(scores, row)],
  ['listMle', () => L.listMle(scores, relevance), () => L.listMle(scores, row)],
  ['approxNdcg', () => L.approxNdcg(scores, relevance), () => L.approxNdcg(scores, row)],
  [
    'approxNdcg (mask)',
    () => L.approxNdcg(scores, relevance, { mask: relevance }),
    () => L.approxNdcg(scores, relevance, { mask: row }),
  ],
  ['bpr', () => L.bpr(scores, tensor([[0.1], [-0.4]])), () => L.bpr(column, row)],
  ['bradleyTerry', () => L.bradleyTerry(chosen, row), () => L.bradleyTerry(column, row)],
  ['orpo', () => L.orpo(chosen, chosen), () => L.orpo(rejected, chosen)],
  ['simpo', () => L.simpo(chosen, chosen), () => L.simpo(rejected, chosen)],
  ['alignment', () => L.alignment(embeddings, embeddings), () => L.alignment(column, row)],
  [
    'bernoulliLogLikelihood',
    () => L.bernoulliLogLikelihood(column, column),
    () => L.bernoulliLogLikelihood(column, row),
  ],
  ['gaussianLogLikelihood', () => L.gaussianLogLikelihood(column, column), () => L.gaussianLogLikelihood(column, row)],
  ['gaussianKl', () => L.gaussianKl(column, column), () => L.gaussianKl(column, row)],
  ['negativeElbo', () => L.negativeElbo(row, row), () => L.negativeElbo(column, row)],
  ['hingeEmbedding', () => L.hingeEmbedding(row, signs), () => L.hingeEmbedding(column, signs)],
  ['klDivergence', () => L.klDivergence(probs, probs), () => L.klDivergence(probs, tensor([0.2, 0.3, 0.5]))],
  ['jensenShannon', () => L.jensenShannon(probs, probs), () => L.jensenShannon(probs, tensor([0.2, 0.3, 0.5]))],
  ['lovaszHinge', () => L.lovaszHinge(logits, hot), () => L.lovaszHinge(column, row)],
  ['sequenceLogProb', () => L.sequenceLogProb(logits, hot), () => L.sequenceLogProb(logits, tensor([1, 1, 0]))],
  ['ntXent', () => L.ntXent(embeddings, classes), () => L.ntXent(embeddings, oneLabel)],
  [
    'supervisedContrastive',
    () => L.supervisedContrastive(embeddings, classes),
    () => L.supervisedContrastive(embeddings, classColumn),
  ],
  ['coral', () => L.coral(embeddings, other), () => L.coral(embeddings, tensor([0.5, 0.2, 0.1]))],
  ['mmd', () => L.mmd(embeddings, other), () => L.mmd(embeddings, classColumn)],
  ['sinkhorn', () => L.sinkhorn(embeddings, other), () => L.sinkhorn(embeddings, classColumn)],
]

describe('the shapes a two-tensor loss accepts', () => {
  for (const [name, ok, mismatched] of cases) {
    it(`${name} takes its documented shapes and refuses a mismatch`, () => {
      const value = ok()
      expect(Number.isFinite(item(value.shape.length === 0 ? value : L.mse(value, value)))).toBe(true)
      expect(mismatched).toThrow(OmaiError)
      const loss = name.split(' ')[0]
      try {
        mismatched()
      } catch (error) {
        expect((error as OmaiError).code).toBe('shape')
        expect((error as OmaiError).message.startsWith(`${loss}: `)).toBe(true)
      }
    })
  }

  it('keeps the two batches of a discriminator apart: their sizes may differ', () => {
    expect(Number.isFinite(item(L.discriminatorLoss([2, 0], [-1, 1, 0.5])))).toBe(true)
  })

  it('lets bpr broadcast axis by axis only, several negatives per positive', () => {
    const positive = tensor([[1], [2]])
    const negatives = tensor([
      [0, 0.5, 1],
      [1, 1.5, 0],
    ])
    const each = L.bpr(positive, negatives, { reduction: 'none' })
    expect(each.shape).toEqual([2, 3])
    expect(() => L.bpr(tensor([1, 2]), negatives)).toThrow(/bpr: positive \[2\] and negative \[2, 3\]/)
  })

  it('names the loss and both shapes in the message', () => {
    expect(() => L.nllLoss(logits, tooMany)).toThrow(
      'nllLoss: target [3] must be class indices [2] for logProbs [2, 3]',
    )
    expect(() => L.mmd(embeddings, probs)).toThrow('mmd: x [4, 2] and y [2, 3] are not samples of the same points')
  })
})
