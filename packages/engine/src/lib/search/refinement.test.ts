import { describe, expect, it } from 'vitest'
import { recorder } from '../trace/index.ts'
import { refinementBeamSearch, refinementBestFirst, refinementExhaustive } from './index.ts'

describe('a pattern whose quality is not a number', () => {
  // Words of increasing letters; a word holding b has no quality.
  const words = {
    root: '',
    refine: (s: string): string[] => ['a', 'b', 'c'].filter((l) => l > (s.at(-1) ?? '')).map((l) => s + l),
    quality: (s: string): number => (s.includes('b') ? Number.NaN : (s.includes('a') ? 2 : 0) + s.length),
  }
  const searches = [refinementExhaustive, refinementBestFirst, refinementBeamSearch] as const

  it.each(searches)('%o is no result, and is counted', (search) => {
    const rec = recorder()
    const r = search(words, { k: 7, tracer: rec })
    expect(r.top.some((t) => t.pattern.includes('b'))).toBe(false)
    expect(r.top[0]?.pattern).toBe('ac')
    expect(r.tally.nan).toBeGreaterThan(0)
    expect(r.tally.succeeded + r.tally.nan).toBe(r.evaluated)
    const end = rec.run().events.find((e) => e.type === 'end')
    expect(end).toMatchObject({ status: 'converged' })
    expect(end?.type === 'end' ? end.reason : '').toContain('gave a value that is not a number')
  })

  it.each(searches)('%o ends diverged when no pattern has a quality', (search) => {
    const rec = recorder()
    const r = search({ ...words, quality: () => Number.NaN }, { k: 3, tracer: rec })
    expect([r.top.length, r.tally.succeeded]).toEqual([0, 0])
    expect(rec.run().events.find((e) => e.type === 'end')).toMatchObject({ status: 'diverged' })
  })
})
