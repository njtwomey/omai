import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { type Tensor, tensor, toArray } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { ldaAlgorithm } from './lda.ts'

// The algorithm itself on the LDA fixture of scikit-learn, from the fixed initial topics: the variational topic-word
// parameters, the document-topic parameters and the perplexity of the corpus after the last step.
describe('ldaAlgorithm against scikit-learn LatentDirichletAllocation', () => {
  const kinds = ['components', 'docTopic', 'perplexity']
  for (const c of loadFixture('decomposition/lda').cases.filter((k) => kinds.includes(k.fn))) {
    it(c.name, () => {
      const [x, start] = c.inputs.map((t) => decode(t) as Tensor)
      const o = c.params as Record<string, unknown>
      const method = o['learning_method'] as 'batch' | 'online'
      const docs = (x as Tensor).shape[0] ?? 0
      const batch = o['batch_size'] as number
      const passes = o['max_iter'] as number
      const options = {
        ...(typeof o['doc_topic_prior'] === 'number' ? { docTopicPrior: o['doc_topic_prior'] } : {}),
        ...(typeof o['topic_word_prior'] === 'number' ? { topicWordPrior: o['topic_word_prior'] } : {}),
        learningMethod: method,
        learningDecay: (o['learning_decay'] as number | undefined) ?? 0.7,
        learningOffset: (o['learning_offset'] as number | undefined) ?? 10,
        batchSize: batch,
        maxDocUpdateIter: 200,
        meanChangeTol: 1e-6,
        docInit: 'constant' as const,
      }
      const maxSteps = passes * (method === 'online' ? Math.ceil(docs / batch) : 1)
      const state = runAlgorithm(
        ldaAlgorithm(toArray(x as Tensor) as number[][], toArray(start as Tensor) as number[][], options),
        { maxSteps },
      ).state
      // The fixture's document-topic values are scikit-learn's `transform`: gamma normalised per document.
      const proportions = state.docTopic.map((row) => row.map((v) => v / row.reduce((a, b) => a + b, 0)))
      const got =
        c.fn === 'components' ? tensor(state.components) : c.fn === 'docTopic' ? tensor(proportions) : state.perplexity
      expectMatches(got, c.output, c.rtol, c.atol, c.name)
    })
  }
})
