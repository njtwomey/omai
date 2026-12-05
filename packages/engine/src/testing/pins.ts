// A run pinned bit for bit: a hash of every state it passes through (serialised, so -0 and the non-finite numbers count) and of its
// tape, for a change that must not move a number (a speed fix, a refactoring). The pins are taken from the code before the change
// and written into the test. Node only; not published.
import { grad } from '../lib/autodiff/index.ts'
import { add, sin, sum, toFlat, treeLeaves, type Value } from '../lib/tensor/index.ts'
import { type Algorithm, iterate, policies, recorder, runAlgorithm, stateToJson } from '../lib/trace/index.ts'

/**
 * Whether the bit-for-bit pins can hold on this machine. The pins were taken on Apple silicon (macOS, arm64), and the JavaScript
 * engine's own `Math.sin`, `exp`, `log`, `pow` and `tanh` differ in the last bits between arm64 and x64, so a hash of numbers that
 * went through one of them cannot match elsewhere (the CI runners are x64). A pin block runs only where this is true and is skipped
 * elsewhere, where the golden and tolerance tests carry the correctness. `OMAI_BIT_PINS=1` or `0` forces it either way.
 */
export const bitExact: boolean =
  process.env['OMAI_BIT_PINS'] === undefined
    ? process.platform === 'darwin' && process.arch === 'arm64'
    : process.env['OMAI_BIT_PINS'] === '1'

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

/** The hash of tensors' values, entry by entry, as sixteen hex digits (a -0 hashes as 0: a split may turn it into +0). */
export function valuesPin(xs: readonly Value[]): string {
  return hashOf(JSON.stringify(xs.map((x) => toFlat(x))))
}

/**
 * The hash of tensors bit for bit, as sixteen hex digits: dtype, shape and every entry, with the sign of a zero and the non-finite
 * numbers kept (`valuesPin` reads a -0 as 0). For a change that must not move a bit of a filter or a kernel.
 */
export function bitsPin(xs: readonly Value[]): string {
  const h = hasher()
  for (const x of xs) {
    h.add(`${x.dtype} [${x.shape.join(',')}]`)
    let line = ''
    for (const v of toFlat(x)) {
      line += Object.is(v, -0) ? '-0,' : `${v},`
      if (line.length > 4096) {
        h.add(line)
        line = ''
      }
    }
    h.add(line)
  }
  return h.hex()
}

/**
 * The hash of the outputs of `run` at `inputs` and of the gradient, with respect to every leaf of `inputs`, of the sum of the
 * sines of those outputs: what a speed fix to a differentiable function must leave as it was.
 */
export function gradientPin<P>(
  inputs: P,
  run: (p: P) => Value[],
): { readonly values: string; readonly gradient: string } {
  const loss = (p: P): Value =>
    run(p)
      .map((y) => sum(sin(y)))
      .reduce((total, s) => add(total, s))
  return { values: valuesPin(run(inputs)), gradient: valuesPin(treeLeaves(grad(loss)(inputs))) }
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
