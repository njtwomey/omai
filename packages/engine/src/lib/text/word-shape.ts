/**
 * What a word looks like, for taggers that have to say something about words they have never seen: its shape (capitals,
 * digits, punctuation), a coarse class by ending, and the attributes a sequence model reads at each position of a
 * sentence.
 */

const upper = /^\p{Lu}$/u
const lower = /^\p{Ll}$/u
const digit = /^\p{Nd}$/u

/**
 * The shape of a word: each capital becomes `X`, each small letter `x`, each digit `d`, other characters stay, and
 * runs of one symbol collapse, so `Alice` is `Xx`, `NATO` is `X`, `2019` is `d` and `e-mail` is `x-x`.
 *
 * @param word - The word.
 * @returns Its shape.
 * @concept sequence-tagging
 * @example
 * ```ts
 * import { wordShape } from 'omai-engine/text'
 * ;['Alice', 'NATO', '2019', 'e-mail', 'Dr.'].map(wordShape) // => ['Xx', 'X', 'd', 'x-x', 'Xx.']
 * ```
 */
export function wordShape(word: string): string {
  const symbols = [...word].map((c) => (upper.test(c) ? 'X' : lower.test(c) ? 'x' : digit.test(c) ? 'd' : c))
  return symbols.filter((s, i) => s !== symbols[i - 1]).join('')
}

/** The endings that say something about an English word's part of speech, longest first where one ends another. */
const ENDINGS = ['tion', 'ment', 'ness', 'able', 'ing', 'ful', 'ous', 'ive', 'est', 'ed', 'ly', 'er', 'al', 's']

/**
 * A coarse class of a word, the stand-in a counting model uses for a word it has not seen: a number, punctuation, a
 * capitalised word, one of a few English endings (`-ing`, `-ed`, `-ly`, `-s` and so on) or anything else.
 *
 * @param word - The word.
 * @returns The class, one of `<num>`, `<punct>`, `<cap>`, `<-ing>`-like endings and `<other>`.
 * @concept sequence-tagging
 * @example
 * ```ts
 * import { wordClass } from 'omai-engine/text'
 * ;['42', '!', 'Oslo', 'singing', 'cats', 'and'].map(wordClass) // => ['<num>', '<punct>', '<cap>', '<-ing>', '<-s>', '<other>']
 * ```
 */
export function wordClass(word: string): string {
  if (/\p{Nd}/u.test(word)) return '<num>'
  if (/^\p{P}+$/u.test(word)) return '<punct>'
  if (/^\p{Lu}/u.test(word)) return '<cap>'
  const ending = ENDINGS.find((e) => word.length > e.length + 1 && word.endsWith(e))
  return ending === undefined ? '<other>' : `<-${ending}>`
}

/**
 * The attributes of the word at one position of a sentence, the features a linear-chain CRF tagger reads: the word
 * itself, its first letter and last two and three, its shape, whether it is capitalised (and whether away from the
 * start, the strongest sign of a name), digits and hyphens, and the words before and after.
 *
 * @param words - The sentence.
 * @param t - The position.
 * @returns The attribute names, each of which fires once.
 * @concept crf-features
 * @index function Word, ending, shape and neighbour attributes of a word in its sentence.
 * @example
 * ```ts
 * import { wordAttributes } from 'omai-engine/text'
 * wordAttributes(['in', 'Oslo'], 1) // => ['bias', 'w=oslo', 'pre1=o', 'suf2=lo', 'suf3=slo', 'shape=Xx', 'cap', 'cap-inside', 'prev=in', 'EOS']
 * ```
 */
export function wordAttributes(words: readonly string[], t: number): string[] {
  const word = words[t] ?? ''
  const small = word.toLowerCase()
  const capital = /^\p{Lu}/u.test(word)
  const before = words[t - 1]
  const after = words[t + 1]
  return [
    'bias',
    `w=${small}`,
    `pre1=${small.slice(0, 1)}`,
    `suf2=${small.slice(-2)}`,
    `suf3=${small.slice(-3)}`,
    `shape=${wordShape(word)}`,
    ...(capital ? ['cap'] : []),
    ...(capital && t > 0 ? ['cap-inside'] : []),
    ...(/\p{Nd}/u.test(word) ? ['digit'] : []),
    ...(word.includes('-') ? ['hyphen'] : []),
    before === undefined ? 'BOS' : `prev=${before.toLowerCase()}`,
    after === undefined ? 'EOS' : `next=${after.toLowerCase()}`,
  ]
}
