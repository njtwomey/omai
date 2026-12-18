import { describe, expect, it } from 'vitest'
import { wordAttributes, wordClass, wordShape } from './word-shape.ts'

describe('word shape, class and attributes', () => {
  it('reads capitals, digits and punctuation in any script', () => {
    expect(['Éire', 'ÆSIR', '3.14', 'B-52', ''].map(wordShape)).toEqual(['Xx', 'X', 'd.d', 'X-d', ''])
  })
  it('classes a word by number, punctuation, capital and ending, in that order', () => {
    expect(['1990s', '...', 'Reading', 'reading', 'quickly', 'is', 'kindness'].map(wordClass)).toEqual([
      '<num>',
      '<punct>',
      '<cap>',
      '<-ing>',
      '<-ly>',
      '<other>',
      '<-ness>',
    ])
  })
  it('names the neighbours and the ends of the sentence', () => {
    const words = ['Ada', 'wrote', 'B-52']
    expect(wordAttributes(words, 0)).toEqual(expect.arrayContaining(['BOS', 'next=wrote', 'cap', 'w=ada']))
    expect(wordAttributes(words, 0)).not.toContain('cap-inside')
    expect(wordAttributes(words, 2)).toEqual(
      expect.arrayContaining(['EOS', 'prev=wrote', 'cap-inside', 'digit', 'hyphen']),
    )
  })
})
