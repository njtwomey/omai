import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { translationPairs } from './translation.ts'

describe('translationPairs', () => {
  const { data, truth } = generate(translationPairs, { knobs: { sentences: 500 } })
  const links = truth?.extra?.['alignments'] as (number | null)[][]
  const source = data.source.map((s) => s.split(' '))
  const target = data.target.map((s) => s.split(' '))

  it('gives every French word an English position, except the words English does not have', () => {
    expect(links.map((l) => l.length)).toEqual(target.map((t) => t.length))
    for (const [n, sentence] of links.entries())
      for (const [j, i] of sentence.entries()) {
        const word = target[n]?.[j] as string
        if (i === null) expect(['du', 'de', 'la']).toContain(word)
        else expect(source[n]?.[i]).toBeDefined()
      }
  })

  it('links negation to not twice, and nothing to does', () => {
    const n = data.target.findIndex((s) => s.includes(' ne '))
    const where = (word: string) => links[n]?.[target[n]?.indexOf(word) as number]
    expect([where('ne'), where('pas')]).toEqual([source[n]?.indexOf('not'), source[n]?.indexOf('not')])
    expect(links.flatMap((l, k) => l.filter((i) => i !== null && source[k]?.[i] === 'does'))).toEqual([])
  })

  it('is the same from the same key', () => {
    expect(generate(translationPairs, { knobs: { sentences: 500 } }).data.target).toEqual(data.target)
  })
})
