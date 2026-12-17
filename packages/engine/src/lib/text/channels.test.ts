import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { topKFuzzyChannels } from './approximate-search.ts'
import { dpChannels } from './dp-tables.ts'
import * as text from './index.ts'
import { ngramTrainingChannels } from './language-models.ts'
import { fellegiSunterChannels } from './linkage.ts'
import { cykChannels, earleyChannels } from './parsing.ts'
import { pcfgEmChannels } from './pcfg.ts'
import { indexingChannels } from './retrieval.ts'
import { trainPunktChannels } from './sentences.ts'
import { bpeTokenizeChannels, bpeTrainingChannels } from './subword/bpe.ts'
import * as subword from './subword/index.ts'
import { unigramTrainingChannels } from './subword/unigram.ts'
import { wordPieceChannels } from './subword/wordpiece.ts'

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
const vectors = [0, 0, 0, 0, 0, 0, 1, 1].map((l) => Int32Array.of(l, l))
const levels = [2, 2]
const counts = new Map([
  ['low', 5],
  ['lower', 2],
  ['newest', 6],
  ['widest', 3],
])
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

describeAlgorithmChannels([
  algorithmRow(() => text.topKFuzzyAlgorithm('apple', words, 2), topKFuzzyChannels, 30),
  algorithmRow(() => text.dpAlgorithm('kitten', 'sitting'), dpChannels, 30, [
    () => text.dpAlgorithm('kitten', 'sitting', { kind: 'lcs' }),
  ]),
  algorithmRow(() => text.ngramTrainingAlgorithm(corpus, { order: 2 }, corpus), ngramTrainingChannels, 30),
  algorithmRow(() => text.fellegiSunterAlgorithm(vectors, levels), fellegiSunterChannels, 60),
  algorithmRow(() => text.cykAlgorithm(eats, sentence), cykChannels, 30),
  algorithmRow(() => text.earleyAlgorithm(eats, sentence), earleyChannels, 60),
  algorithmRow(() => text.pcfgEmAlgorithm(pcfg, strings), pcfgEmChannels, 30),
  algorithmRow(() => text.indexingAlgorithm(corpus), indexingChannels, 30),
  algorithmRow(() => text.trainPunktAlgorithm(prose), trainPunktChannels, 30),
  algorithmRow(() => subword.bpeTrainingAlgorithm(counts, { vocabSize: 20 }), bpeTrainingChannels, 40),
  algorithmRow(() => subword.bpeTokenizeAlgorithm(bpe, 'ababz'), bpeTokenizeChannels, 30),
  algorithmRow(() => subword.unigramTrainingAlgorithm(pieces, { vocabSize: 12 }), unigramTrainingChannels, 60),
  algorithmRow(() => subword.wordPieceAlgorithm(wordPiece, 'unaffable'), wordPieceChannels, 30),
])
