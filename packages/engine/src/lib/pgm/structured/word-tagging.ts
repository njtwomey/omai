/**
 * Tagging the words of sentences (parts of speech, names) with the structured models: a tagged dataset as the data the
 * taggers take, and the extractor that gives a linear-chain CRF the attributes of each word. `crf({ features:
 * wordExtractor() })` is then a word tagger, and `hmmTagger` takes the same data.
 */

import type { SequenceLabellingData } from '../../data/index.ts'
import { wordAttributes } from '../../text/index.ts'
import { type CrfData, crfData } from './crf-estimator.ts'
import { type FeatureExtractor, functionExtractor } from './features.ts'

/**
 * The extractor of a word tagger: the attributes of `wordAttributes` at every word of a sentence, with plain
 * transitions between the tags.
 *
 * @returns The extractor over sentences of words.
 * @concept crf-features
 * @concept sequence-tagging
 * @index function Word attributes as a CRF feature extractor, for tagging sentences.
 * @example
 * ```ts
 * import { crf, taggingData, wordExtractor } from 'omai-engine/pgm'
 * import { taggedEnglish } from 'omai-engine/datasets'
 * const train = taggingData(taggedEnglish({ part: 'train' }))
 * const test = taggingData(taggedEnglish({ part: 'test' }))
 * const tagger = crf({ features: wordExtractor(), c2: 0.1, maxIterations: 30 }).fit(train)
 * tagger.score(test.sequences, test.labels) > 0.85 // => true
 * ```
 */
export function wordExtractor(): FeatureExtractor<readonly string[]> {
  return functionExtractor<readonly string[]>('word', {
    length: (words) => words.length,
    unigram: (words, t) => wordAttributes(words, t),
  })
}

/**
 * A tagged dataset (words and tag ids per sentence) as the data of the sequence taggers: the sentences as they are and
 * the tags by name.
 *
 * @param data - A sequence-labelling dataset such as `taggedEnglish()`.
 * @returns The data for `crf` with `wordExtractor()`, and for `hmmTagger`.
 * @concept sequence-tagging
 * @example
 * ```ts
 * import { taggingData } from 'omai-engine/pgm'
 * import { sequenceLabelling } from 'omai-engine/data'
 * taggingData(sequenceLabelling([['the', 'cat']], [[0, 1]], ['DET', 'NOUN'])).labels // => [['DET', 'NOUN']]
 * ```
 */
export function taggingData(data: SequenceLabellingData): CrfData<readonly string[]> {
  return crfData<readonly string[]>(
    data.tokens,
    data.tags.map((tags) => tags.map((k) => data.tagNames[k] ?? String(k))),
  )
}
