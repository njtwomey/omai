import { describe, expect, it } from 'vitest'
import { foldIn, key } from '../random/index.ts'
import { type Algorithm, type RunOptions, runAlgorithm } from './algorithm.ts'
import { checkpointEvery, seek } from './checkpoint.ts'
import type { RunEvent } from './events.ts'
import { recorder } from './tracer.ts'

// A state that depends on the key of every step, so a seek from another key gives another number.
const hashed: Algorithm<number> = {
  name: 'hashed',
  config: {},
  init: () => 0,
  step: (s, ctx) => (s * 31 + ((ctx.key.words[0] as number) % 1000)) % 100003,
  serialise: (s) => s,
  deserialise: (j) => j as number,
}

const record = (options: Partial<RunOptions>) => {
  const rec = recorder()
  const result = runAlgorithm(hashed, { maxSteps: 10, tracer: rec, policy: checkpointEvery(3), ...options })
  const run = rec.run()
  const opened = run.events.find((e): e is RunEvent => e.type === 'run') as RunEvent
  return { state: result.state, run, opened }
}

describe('seek with no options', () => {
  it('draws from the key a run was given, not from the seed it was told with it', () => {
    const k = foldIn(key(7), 5)
    const { state, run, opened } = record({ key: k, seed: 7 })
    expect(opened.key).toEqual([...k.words])
    expect(seek(hashed, run, 10)).toBe(state)
    expect(seek(hashed, run, 10, { key: k })).toBe(state)
  })

  it('draws from a key given alone', () => {
    const k = foldIn(key(7), 5)
    const { state, run } = record({ key: k })
    expect(seek(hashed, run, 10)).toBe(state)
    const named = record({ key: key(4) })
    expect(seek(hashed, named.run, 10)).toBe(named.state)
  })

  it('writes the seed alone where the seed is what the run drew from, so those tapes are as they were', () => {
    for (const options of [{ seed: 3 }, { seed: 3, key: key(3) }, {}, { key: key(0) }]) {
      const { state, run, opened } = record(options)
      expect(opened.key).toBeUndefined()
      expect(seek(hashed, run, 10)).toBe(state)
    }
    expect(record({ seed: 3 }).opened.seed).toBe(3)
    expect(record({}).opened.seed).toBeNull()
  })
})
