/**
 * A small corpus of English sentences tagged with parts of speech and with the names in them (people, places,
 * organisations), written by hand, with a fixed held-out part: the classic sequence labelling tasks at a size that
 * trains in a tab.
 */

import { type SequenceLabellingData, sequenceLabelling } from '../data/index.ts'
import { TAGGED_ENGLISH_TEST, TAGGED_ENGLISH_TRAIN } from './_data/tagged-english.data.ts'

/** The part-of-speech tags of {@link taggedEnglish}, by id. */
export const TAGGED_ENGLISH_POS: readonly string[] = [
  'ADJ',
  'ADP',
  'ADV',
  'AUX',
  'CONJ',
  'DET',
  'INTJ',
  'NOUN',
  'NUM',
  'PART',
  'PRON',
  'PROPN',
  'PUNCT',
  'SCONJ',
  'VERB',
]

/** The entity tags of {@link taggedEnglish}, by id: outside, then the beginning and inside of each kind of name. */
export const TAGGED_ENGLISH_ENTITIES: readonly string[] = ['O', 'B-PER', 'I-PER', 'B-LOC', 'I-LOC', 'B-ORG', 'I-ORG']

/** Which tags and which sentences {@link taggedEnglish} returns. */
export interface TaggedEnglishOptions {
  /** Parts of speech (default) or names in the BIO scheme. */
  readonly tags?: 'pos' | 'entities'
  /** The sentences to learn from, the held-out ones, or both (default). */
  readonly part?: 'train' | 'test' | 'all'
}

/**
 * Around two hundred short English sentences with one tag per token: parts of speech (the universal set, simplified) or
 * the names in them (`PER`, `LOC`, `ORG` in the BIO scheme). The split is part of the data: the `test` part is never
 * among the `train` part, and some of its words and names are new, so a held-out score says something.
 *
 * @param options - The tags and the part.
 * @returns The dataset, tokens as strings and tags as ids into `tagNames`.
 * @index dataset English sentences with part-of-speech or name tags and a held-out part.
 * @concept datasets
 * @concept sequence-tagging
 * @example
 * ```ts
 * import { taggedEnglish } from 'omai-engine/datasets'
 * const d = taggedEnglish({ part: 'test' })
 * [d.tokens[0]?.slice(0, 3), d.tags[0]?.slice(0, 3).map((t) => d.tagNames[t])] // => [['The', 'cat', 'watched'], ['DET', 'NOUN', 'VERB']]
 * const names = taggedEnglish({ tags: 'entities' })
 * names.tagNames.length // => 7
 * ```
 */
export function taggedEnglish(options: TaggedEnglishOptions = {}): SequenceLabellingData {
  const kind = options.tags ?? 'pos'
  const part = options.part ?? 'all'
  const lines = [...(part === 'test' ? [] : TAGGED_ENGLISH_TRAIN), ...(part === 'train' ? [] : TAGGED_ENGLISH_TEST)]
  const tagNames = kind === 'pos' ? TAGGED_ENGLISH_POS : TAGGED_ENGLISH_ENTITIES
  const ids = new Map(tagNames.map((name, i) => [name, i]))
  const sentences = lines.map((line) => line.split(' ').map((token) => token.split('/')))
  const tokens = sentences.map((s) => s.map(([word = '']) => word))
  const tags = sentences.map((s) => s.map(([, pos = '', entity = 'O']) => ids.get(kind === 'pos' ? pos : entity) ?? -1))
  return sequenceLabelling(tokens, tags, tagNames, {
    name: 'taggedEnglish',
    description: `${lines.length} English sentences with ${kind === 'pos' ? 'part-of-speech' : 'name'} tags (${part}).`,
    source: 'omai (written by hand)',
    licence: 'MIT (with the library)',
  })
}
