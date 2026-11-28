// A run pinned bit for bit: a hash of every state it passes through (serialised, so -0 and the non-finite numbers count) and of its
// tape, for a change that must not move a number (a speed fix, a refactoring). The pins are taken from the code before the change
// and written into the test. Node only; not published.
import { type Algorithm, iterate, policies, recorder, runAlgorithm, stateToJson } from '../lib/trace/index.ts'

/** A running 64-bit FNV-1a style hash (two 32-bit halves with different primes) fed one text after another. */
function hasher(): { readonly add: (text: string) => void; readonly hex: () => string } {
  let a = 0x811c9dc5
  let b = 0x01000193
  return {
    add: (text) => {
      for (let i = 0; i < text.length; i++) {
        const c = text.charCodeAt(i)
        a = Math.imul(a ^ c, 0x01000193) >>> 0
        b = Math.imul(b ^ c, 0x5bd1e995) >>> 0
      }
      a = Math.imul(a ^ 10, 0x01000193) >>> 0
      b = Math.imul(b ^ 10, 0x5bd1e995) >>> 0
    },
    hex: () => a.toString(16).padStart(8, '0') + b.toString(16).padStart(8, '0'),
  }
}

/** The hash of a text, as sixteen hex digits. */
export function hashOf(text: string): string {
  const h = hasher()
  h.add(text)
  return h.hex()
}

/** Every state of a run up to `maxSteps`, as `<steps> <status> <hash>` (the status of a run cut short is `completed`). */
export function trajectoryPin<S>(alg: Algorithm<S>, maxSteps: number): string {
  const h = hasher()
  let steps = 0
  let status = 'running'
  // One state at a time: a long run of a large state is never held whole.
  for (const s of iterate(alg, { maxSteps })) {
    h.add(JSON.stringify(stateToJson(s.state)))
    steps = s.t
    status = s.status ?? status
  }
  return `${steps} ${status} ${h.hex()}`
}

/** The tape of a run under the teaching policy (every step observed), as `<steps> <status> <hash>`. */
export function tapePin<S>(alg: Algorithm<S>, maxSteps: number): string {
  const rec = recorder()
  const r = runAlgorithm(alg, { maxSteps, tracer: rec, policy: policies.teaching })
  return `${r.steps} ${r.status} ${hashOf(JSON.stringify(rec.run().events))}`
}
