/**
 * Parallel sentences with the word alignment known: English and French from a small grammar, so that which English word
 * each French word translates is true by construction. It has what an alignment model has to find: words that agree in
 * gender (`the` is `le` or `la`), adjectives that move after their noun, adverbs that move after the verb, one English
 * word that is two French ones (`not` is `ne ... pas`) and French words with no English counterpart (`du pain`).
 */

import { type DatasetGenerator, type NoTruthFields, type ParallelData, parallel, type Truth } from '../data/index.ts'
import { foldIn, uniform } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import { toFlat } from '../tensor/index.ts'
import { stamp } from './_util.ts'

/** English, French masculine, French feminine. */
type Gendered = readonly [string, string, string]

const NOUNS: readonly (readonly [string, string, 'm' | 'f'])[] = [
  ['cat', 'chat', 'm'],
  ['dog', 'chien', 'm'],
  ['book', 'livre', 'm'],
  ['garden', 'jardin', 'm'],
  ['boy', 'garçon', 'm'],
  ['house', 'maison', 'f'],
  ['car', 'voiture', 'f'],
  ['girl', 'fille', 'f'],
  ['door', 'porte', 'f'],
  ['window', 'fenêtre', 'f'],
  ['flower', 'fleur', 'f'],
  ['letter', 'lettre', 'f'],
]
/** Mass nouns, which French introduces with words English does not have. */
const MASS: readonly (readonly [string, readonly string[], string])[] = [
  ['bread', ['du'], 'pain'],
  ['cheese', ['du'], 'fromage'],
  ['soup', ['de', 'la'], 'soupe'],
  ['salad', ['de', 'la'], 'salade'],
]
const BEFORE: readonly Gendered[] = [
  ['small', 'petit', 'petite'],
  ['big', 'grand', 'grande'],
  ['pretty', 'joli', 'jolie'],
]
const AFTER: readonly Gendered[] = [
  ['black', 'noir', 'noire'],
  ['white', 'blanc', 'blanche'],
  ['green', 'vert', 'verte'],
  ['red', 'rouge', 'rouge'],
  ['blue', 'bleu', 'bleue'],
]
const DETERMINERS: readonly Gendered[] = [
  ['the', 'le', 'la'],
  ['a', 'un', 'une'],
]
/** English third person, English infinitive, French; whether it can take a mass noun. */
const VERBS: readonly (readonly [string, string, string, boolean])[] = [
  ['sees', 'see', 'voit', true],
  ['wants', 'want', 'veut', true],
  ['takes', 'take', 'prend', true],
  ['finds', 'find', 'trouve', true],
  ['likes', 'like', 'aime', false],
  ['draws', 'draw', 'dessine', false],
]
const PRONOUNS: readonly (readonly [string, string])[] = [
  ['he', 'il'],
  ['she', 'elle'],
]

/** The truth of {@link translationPairs}. */
export type TranslationPairsTruth = Truth<
  NoTruthFields,
  {
    readonly alignments: (number | null)[][]
  }
>

/**
 * English sentences and their French translations from a small grammar, with the alignment of every French word as the
 * truth: `truth.extra.alignments[i][j]` is the English position that French word `j` of sentence `i` translates, or
 * `null` for a word with no counterpart. Knobs set how many sentences, how often a noun has an adjective, how often a
 * sentence is negated and how often the object is a mass noun.
 *
 * @index dataset English and French sentences from a grammar, word alignments known.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { translationPairs } from 'omai-engine/datasets'
 * const { data, truth } = generate(translationPairs, { knobs: { sentences: 3 } })
 * data.source.length // => 3
 * ;(truth?.extra?.['alignments'] as unknown[]).length // => 3
 * ```
 */
export const translationPairs: DatasetGenerator<ParallelData, TranslationPairsTruth> = {
  name: 'translationPairs',
  kind: 'parallel',
  description: 'English sentences with French translations from a small grammar, word alignments as truth.',
  knobs: dict({
    sentences: int(1, 100_000, { label: 'sentences', description: 'The number of sentence pairs.', default: 300 }),
    adjectives: real(0, 1, { label: 'adjectives', description: 'How often a noun has an adjective.', default: 0.5 }),
    negation: real(0, 1, { label: 'negation', description: 'How often a sentence is negated.', default: 0.15 }),
    mass: real(0, 1, { label: 'mass nouns', description: 'How often the object is a mass noun.', default: 0.25 }),
  }),
  generate: (k, knobs) => {
    const source: string[] = []
    const target: string[] = []
    const alignments: (number | null)[][] = []
    for (let s = 0; s < (knobs['sentences'] as number); s++) {
      const draws = toFlat(uniform(foldIn(k, s), [20]))
      let at = 0
      const chance = (p: number): boolean => (draws[at++] as number) < p
      const pick = <T>(list: readonly T[]): T => list[Math.floor((draws[at++] as number) * list.length)] as T
      const english: string[] = []
      const french: string[] = []
      const links: (number | null)[] = []
      const say = (word: string): number => english.push(word) - 1
      const write = (word: string, from: number | null): void => {
        french.push(word)
        links.push(from)
      }
      const nounPhrase = (): void => {
        const [noun, translated, gender] = pick(NOUNS)
        const agree = (words: Gendered): string => (gender === 'm' ? words[1] : words[2])
        const determiner = pick(DETERMINERS)
        const described = chance(knobs['adjectives'] as number)
        const early = chance(0.4)
        const adjective = pick(early ? BEFORE : AFTER)
        const d = say(determiner[0])
        const a = described ? say(adjective[0]) : -1
        const n = say(noun)
        write(agree(determiner), d)
        if (described && early) write(agree(adjective), a)
        write(translated, n)
        if (described && !early) write(agree(adjective), a)
      }
      if (chance(0.25)) {
        const [he, il] = pick(PRONOUNS)
        write(il, say(he))
      } else nounPhrase()
      const negated = chance(knobs['negation'] as number)
      const massed = chance(knobs['mass'] as number)
      const often = chance(0.2)
      const [third, plain, verb] = pick(massed ? VERBS.filter(([, , , mass]) => mass) : VERBS)
      const adverb = (): number => say('often')
      if (negated) {
        say('does')
        const not = say('not')
        const o = often ? adverb() : -1
        const v = say(plain)
        write('ne', not)
        write(verb, v)
        write('pas', not)
        if (often) write('souvent', o)
      } else {
        const o = often ? adverb() : -1
        write(verb, say(third))
        if (often) write('souvent', o)
      }
      if (massed) {
        const [noun, partitive, translated] = pick(MASS)
        const n = say(noun)
        for (const word of partitive) write(word, null)
        write(translated, n)
      } else nounPhrase()
      source.push(english.join(' '))
      target.push(french.join(' '))
      alignments.push(links)
    }
    return {
      data: parallel(source, target, {
        ...stamp('translationPairs', translationPairs.description, knobs),
        sourceLanguage: 'en',
        targetLanguage: 'fr',
      }),
      truth: { extra: { alignments } },
    }
  },
}
