/**
 * The table of the observability test of text: one row per indexed algorithm, the dynamic-programming tables of each kind,
 * and each function that runs one of them in a single call. The data are a few words, sentences and counts; the failures
 * hold a number that is not finite. Not part of the public API: `lib/text/observables.test.ts` reads it, with the
 * exemptions beside it.
 */

import * as text from '../lib/text/index.ts'
import * as subword from '../lib/text/subword/index.ts'
import { failureFixture, type ObservableCase, pathCase, simulationCase, solverCase } from '../lib/trace/index.ts'

const nan = Number.NaN

const words = ['apply', 'ape', 'maple', 'pineapple', 'a']
const corpus = [
  ['a', 'b'],
  ['a', 'c'],
  ['b', 'b', 'c'],
]
const eats = text.grammar("S -> NP VP\nVP -> V NP\nNP -> 'she' | 'fish'\nV -> 'eats'")
const sentence = ['she', 'eats', 'fish']
const pcfg = text.grammar("S -> S S [0.3] | 'a' [0.7]")
const strings = [['a'], ['a', 'a'], ['a', 'a', 'a']]
const lostPcfg = { ...pcfg, productions: pcfg.productions.map((p) => ({ ...p, probability: nan })) }
const vectors = [0, 0, 0, 0, 0, 0, 1, 1].map((l) => Int32Array.of(l, l))
const levels = [2, 2]
const counts = new Map([
  ['low', 5],
  ['lower', 2],
  ['newest', 6],
  ['widest', 3],
])
const lostCounts = new Map([...counts, ['newer', nan]])
const pieces = new Map([
  ['▁hello', 4],
  ['▁help', 3],
  ['▁yellow', 2],
])
const bpe = subword.bpeModel(
  new Map([
    ['[UNK]', 0],
    ['a', 1],
    ['b', 2],
    ['ab', 3],
  ]),
  [['a', 'b']],
  { unkToken: '[UNK]' },
)
const wordPiece = subword.wordPieceModel(['[UNK]', 'un', '##aff', '##able'])
const prose = 'Dr. Who came. He left. '.repeat(4)

const schedule = 'the schedule is fixed: a set number of EM passes between prunings'

/**
 * The rows.
 *
 * @returns One case per method and configuration.
 */
export const cases: readonly ObservableCase[] = [
  simulationCase('topKFuzzyAlgorithm', () => text.topKFuzzyAlgorithm('apple', words, 2)),
  simulationCase('indexingAlgorithm', () => text.indexingAlgorithm(corpus)),
  solverCase('pcfgEmAlgorithm', () => text.pcfgEmAlgorithm(pcfg, strings), {
    failure: failureFixture(() => text.pcfgEmAlgorithm(lostPcfg, strings)),
  }),
  solverCase('wordAlignmentAlgorithm', () =>
    text.wordAlignmentAlgorithm({ source: corpus, target: corpus.map((s) => s.map((w) => w.toUpperCase())) }),
  ),
  simulationCase('dpAlgorithm', () => text.dpAlgorithm('kitten', 'sitting'), {
    failure: failureFixture(() => text.dpAlgorithm('kitten', 'sitting', { weights: { substitution: nan } })),
  }),
  simulationCase('dpAlgorithm:lcs', () => text.dpAlgorithm('kitten', 'sitting', { kind: 'lcs' })),
  simulationCase('dpAlgorithm:sellers', () => text.dpAlgorithm('abc', 'xxabcxx', { kind: 'sellers', k: 1 })),
  solverCase('fellegiSunterAlgorithm', () => text.fellegiSunterAlgorithm(vectors, levels), {
    steps: 500,
    failure: failureFixture(() => text.fellegiSunterAlgorithm(vectors, levels, { lambda: nan })),
  }),
  simulationCase('ngramTrainingAlgorithm', () => text.ngramTrainingAlgorithm(corpus, { order: 2 }, corpus)),
  simulationCase('bpeTrainingAlgorithm', () => subword.bpeTrainingAlgorithm(counts, { vocabSize: 20 }), {
    steps: 40,
    failure: failureFixture(() => subword.bpeTrainingAlgorithm(lostCounts, { vocabSize: 20 })),
  }),
  simulationCase('bpeTokenizeAlgorithm', () => subword.bpeTokenizeAlgorithm(bpe, 'ababz')),
  solverCase('unigramTrainingAlgorithm', () => subword.unigramTrainingAlgorithm(pieces, { vocabSize: 12 }), {
    steps: 60,
    skip: { 'R3.stop': schedule },
    failure: failureFixture(() => subword.unigramTrainingAlgorithm(new Map([['▁hello', nan]]), { vocabSize: 12 })),
  }),
  simulationCase('wordPieceAlgorithm', () => subword.wordPieceAlgorithm(wordPiece, 'unaffable')),
  simulationCase('cykAlgorithm', () => text.cykAlgorithm(eats, sentence)),
  simulationCase('earleyAlgorithm', () => text.earleyAlgorithm(eats, sentence), { steps: 100 }),
  simulationCase('trainPunktAlgorithm', () => text.trainPunktAlgorithm(prose)),
  pathCase('topKFuzzy', (tracer, policy) => text.topKFuzzy('apple', words, 2, { tracer, policy })),
  pathCase('trainPcfg', (tracer, policy) => text.trainPcfg(pcfg, strings, { tracer, policy })),
  pathCase('dpTable', (tracer, policy) => text.dpTable('kitten', 'sitting', { tracer, policy })),
  pathCase('fellegiSunter', (tracer, policy) => text.fellegiSunter(vectors, levels, { tracer, policy })),
  pathCase('trainBpe', (tracer, policy) => subword.trainBpe(counts, { vocabSize: 20, tracer, policy })),
  pathCase('bpeTokenize', (tracer, policy) => subword.bpeTokenize(bpe, 'ababz', { tracer, policy })),
  pathCase('trainUnigram', (tracer, policy) => subword.trainUnigram(pieces, { vocabSize: 12, tracer, policy })),
  pathCase('wordPieceTokenize', (tracer, policy) =>
    subword.wordPieceTokenize(wordPiece, 'unaffable', { tracer, policy }),
  ),
  pathCase('cyk', (tracer, policy) => text.cyk(eats, sentence, { tracer, policy })),
  pathCase('earley', (tracer, policy) => text.earley(eats, sentence, { tracer, policy })),
  pathCase('trainPunkt', (tracer, policy) => text.trainPunkt(prose, { tracer, policy })),
]

/** Indexed algorithms and estimators of the area that no row covers, each with the reason. */
export const notCovered: Readonly<Record<string, string>> = {}
