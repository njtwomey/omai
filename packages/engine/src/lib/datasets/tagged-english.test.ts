import { describe, expect, it } from 'vitest'
import { bioViolations } from '../metrics/index.ts'
import { TAGGED_ENGLISH_ENTITIES, TAGGED_ENGLISH_POS, taggedEnglish } from './tagged-english.ts'

describe('taggedEnglish', () => {
  it('has a tag from its list for every word, in both readings of the same sentences', () => {
    const pos = taggedEnglish()
    const entities = taggedEnglish({ tags: 'entities' })
    expect(pos.tokens).toEqual(entities.tokens)
    expect(pos.tagNames).toEqual([...TAGGED_ENGLISH_POS])
    expect(entities.tagNames).toEqual([...TAGGED_ENGLISH_ENTITIES])
    for (const data of [pos, entities]) {
      expect(data.tags.map((t) => t.length)).toEqual(data.tokens.map((t) => t.length))
      expect(data.tags.flat().every((k) => k >= 0 && k < data.tagNames.length)).toBe(true)
    }
  })

  it('splits into sentences to learn from and sentences held out', () => {
    const train = taggedEnglish({ part: 'train' }).tokens.map((s) => s.join(' '))
    const test = taggedEnglish({ part: 'test' }).tokens.map((s) => s.join(' '))
    expect([train.length, test.length, taggedEnglish().tokens.length]).toEqual([170, 40, 210])
    expect(test.filter((s) => train.includes(s))).toEqual([])
  })

  it('opens every name before it continues it', () => {
    const data = taggedEnglish({ tags: 'entities' })
    const names = data.tags.map((t) => t.map((k) => data.tagNames[k] as string))
    expect(names.flatMap((s) => bioViolations(s))).toEqual([])
  })
})
