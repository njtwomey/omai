// Checkpoints compared three ways, for an algorithm: encoded when they are made (`OMAI_EAGER_CHECKPOINTS=1`, what they were before
// they became lazy), captured as a copy and encoded when first read (the default), and, for a `persistent` algorithm, captured by
// reference. The tapes the three leave (every event, checkpoints included) and every state `seek` returns must be the same text.
// An algorithm declares `persistent` only where this holds. Node only; not published.
import { expect } from 'vitest'
import type { Key } from '../lib/random/index.ts'
import {
  type Algorithm,
  checkpointEvery,
  exportRun,
  recorder,
  runAlgorithm,
  seek,
  stateToJson,
} from '../lib/trace/index.ts'

interface Taken {
  readonly tape: string
  readonly states: readonly string[]
  readonly checkpoints: number
}

function take<S>(
  algorithm: Algorithm<S>,
  options: { readonly maxSteps: number; readonly every: number; readonly seed?: number; readonly key?: Key },
): Taken {
  const rec = recorder()
  const where = options.key === undefined ? { seed: options.seed ?? 0 } : { key: options.key }
  const result = runAlgorithm(algorithm, {
    maxSteps: options.maxSteps,
    tracer: rec,
    policy: checkpointEvery(options.every),
    ...where,
  })
  const run = rec.run()
  const states: string[] = []
  const encode = algorithm.serialise ?? stateToJson
  if (algorithm.deserialise !== undefined)
    for (let t = 0; t <= result.steps; t++) states.push(JSON.stringify(encode(seek(algorithm, run, t, where))))
  return { tape: exportRun(run), states, checkpoints: run.events.filter((e) => e.type === 'checkpoint').length }
}

/** Run `algorithm` eager, lazy and (when it declares `persistent`) by copy as well, and expect the same tape and the same seeks. */
export function expectCheckpointsEqual<S>(
  algorithm: Algorithm<S>,
  options: { readonly maxSteps: number; readonly every?: number; readonly seed?: number; readonly key?: Key },
): number {
  const full = { every: 1, ...options }
  const env = (globalThis as { process: { env: Record<string, string | undefined> } }).process.env
  const before = env['OMAI_EAGER_CHECKPOINTS']
  let eager: Taken
  env['OMAI_EAGER_CHECKPOINTS'] = '1'
  try {
    eager = take(algorithm, full)
  } finally {
    if (before === undefined) delete env['OMAI_EAGER_CHECKPOINTS']
    else env['OMAI_EAGER_CHECKPOINTS'] = before
  }
  const lazy = take(algorithm, full)
  expect(lazy.checkpoints).toBeGreaterThan(0)
  expect(lazy.checkpoints).toBe(eager.checkpoints)
  expect(lazy.tape).toBe(eager.tape)
  expect(lazy.states).toEqual(eager.states)
  if (algorithm.persistent === true) {
    const copied = take({ ...algorithm, persistent: false }, full)
    expect(copied.tape).toBe(eager.tape)
    expect(copied.states).toEqual(eager.states)
  }
  return lazy.checkpoints
}
