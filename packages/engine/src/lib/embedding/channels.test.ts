import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { key } from '../random/index.ts'
import { gloveAdaGradChannels } from './glove.ts'
import * as E from './index.ts'
import { word2vecSgdChannels } from './word2vec.ts'

const sentences = [
  ['a', 'b', 'c', 'd'],
  ['b', 'c', 'e', 'a'],
  ['d', 'e', 'a', 'c'],
  ['c', 'a', 'b', 'e'],
]
const glove = () => E.gloveProblem(sentences, { dimension: 4 }, key(0))
const words = () => E.word2vecProblem(sentences, { dimension: 4 }, key(0))

describeAlgorithmChannels([
  algorithmRow(() => E.gloveAdaGradAlgorithm(glove(), { epochs: 2, batch: 8 }), gloveAdaGradChannels, 20),
  algorithmRow(() => E.word2vecSgdAlgorithm(words(), { epochs: 1, batch: 8 }), word2vecSgdChannels, 20),
])
