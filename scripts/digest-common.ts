/**
 * What the digests of the repository share (`ep-digest-core.ts` for expectation propagation, `vi-digest-core.ts` for variational
 * inference): canonical JSON (sorted keys, full-precision numbers, no whitespace), its sha256, the rounding of a number to 12
 * significant digits, the choice of items by `--only`, the walk that lists where two plain values differ, and the readable
 * difference of two graphs. Nothing here knows what an item is; both digests build on it and a change here must keep the EP
 * digest bit for bit (`make ep-digest-check ARGS="--only atom/gaussian,atom/logistic"` says so).
 */

import { createHash } from 'node:crypto'

/** A JSON value as a digest keeps it. */
export type J = null | boolean | number | string | readonly J[] | { readonly [k: string]: J }

/** The text of a number at full precision (the shortest string that reads back to the same double); the non-finite ones are named. */
const numText = (n: number): string =>
  Number.isNaN(n)
    ? '"NaN"'
    : n === Number.POSITIVE_INFINITY
      ? '"Infinity"'
      : n === Number.NEGATIVE_INFINITY
        ? '"-Infinity"'
        : Object.is(n, -0)
          ? '-0'
          : String(n)

/**
 * Canonical JSON: keys sorted, no whitespace, numbers at full precision, `undefined` members dropped, typed arrays as arrays,
 * a function as the word `[function]` (a space carries a `when` or a guard; a graph never should).
 *
 * @param v - The value.
 * @returns The text.
 */
export function canonical(v: unknown): string {
  if (v === undefined) return 'null'
  if (v === null) return 'null'
  if (typeof v === 'number') return numText(v)
  if (typeof v === 'boolean') return v ? 'true' : 'false'
  if (typeof v === 'string') return JSON.stringify(v)
  if (typeof v === 'bigint') return JSON.stringify(String(v))
  if (typeof v === 'function') return '"[function]"'
  if (ArrayBuffer.isView(v)) return canonical(Array.from(v as unknown as ArrayLike<number>))
  if (Array.isArray(v)) return `[${v.map(canonical).join(',')}]`
  if (v instanceof Map) return canonical(Object.fromEntries([...v.entries()].map(([k, x]) => [String(k), x])))
  if (v instanceof Set) return canonical([...v])
  const o = v as Record<string, unknown>
  const keys = Object.keys(o)
    .filter((k) => o[k] !== undefined)
    .sort()
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonical(o[k])}`).join(',')}}`
}

/** sha256 of a text, in hex. */
export const sha256 = (s: string): string => createHash('sha256').update(s).digest('hex')

/** A canonical value read back as a plain value (the non-finite names stay strings). */
export const plain = (v: unknown): J => JSON.parse(canonical(v)) as J

/** A number rounded to 12 significant digits (what the committed digests keep). */
export function round12(n: number): number {
  return Number.isFinite(n) && n !== 0 ? Number(n.toPrecision(12)) : n
}

/** Whether a key is chosen by `--only` (a prefix of the name, or of the whole key). */
export const chosen = (only: readonly string[] | undefined, key: string): boolean =>
  only === undefined ||
  only.some((o) => key === o || key.startsWith(o) || key.slice(key.indexOf('/') + 1).startsWith(o))

/** A short text of a value for a report line. */
export const short = (v: unknown): string => {
  const s = typeof v === 'string' ? v : canonical(v)
  return s.length > 160 ? `${s.slice(0, 157)}...` : s
}

/** Walk two plain values and list the paths where they differ (arrays by index; arrays of objects with a `name` or `id` by that key). */
export function walk(
  a: J | undefined,
  b: J | undefined,
  path: string,
  out: (path: string, a: J | undefined, b: J | undefined) => void,
): void {
  if (
    a === undefined ||
    b === undefined ||
    a === null ||
    b === null ||
    typeof a !== 'object' ||
    typeof b !== 'object'
  ) {
    if (!(a === b || (typeof a === 'number' && typeof b === 'number' && Object.is(a, b)))) out(path, a, b)
    return
  }
  if (Array.isArray(a) !== Array.isArray(b)) {
    out(path, a, b)
    return
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) {
      out(`${path}.length`, a.length, b.length)
      return
    }
    for (let i = 0; i < a.length; i++) walk(a[i], b[i], `${path}[${i}]`, out)
    return
  }
  const oa = a as Record<string, J>
  const ob = b as Record<string, J>
  for (const k of [...new Set([...Object.keys(oa), ...Object.keys(ob)])].sort())
    walk(oa[k], ob[k], path === '' ? k : `${path}.${k}`, out)
}

const keyOf = (el: J): string | undefined => {
  if (el === null || typeof el !== 'object' || Array.isArray(el)) return undefined
  const o = el as Record<string, J>
  const k = o['id'] ?? o['name'] ?? o['site']
  return typeof k === 'string' ? k : undefined
}

/**
 * The paths at which two graph JSONs differ, for a report: arrays of objects that carry an `id`, `name` or `site` are matched by it
 * (a factor that moved is one change, not a shift of every later index), the rest by position.
 *
 * @param a - The old graph.
 * @param b - The new graph.
 * @param limit - The most lines returned.
 * @returns Lines such as `factors[factor:y].params.exposure: 1 -> 2`, `variables[w]: removed`.
 */
export function diffPaths(a: J, b: J, limit = 40): string[] {
  const out: string[] = []
  const go = (x: J | undefined, y: J | undefined, path: string): void => {
    if (out.length >= limit) return
    if (x === undefined) return void out.push(`${path}: added ${short(y)}`)
    if (y === undefined) return void out.push(`${path}: removed ${short(x)}`)
    if (x === null || y === null || typeof x !== 'object' || typeof y !== 'object') {
      if (x !== y) out.push(`${path}: ${short(x)} -> ${short(y)}`)
      return
    }
    if (Array.isArray(x) !== Array.isArray(y)) return void out.push(`${path}: ${short(x)} -> ${short(y)}`)
    if (Array.isArray(x) && Array.isArray(y)) {
      const kx = x.map(keyOf)
      const ky = y.map(keyOf)
      const keyed =
        kx.every((k) => k !== undefined) &&
        ky.every((k) => k !== undefined) &&
        new Set(kx).size === x.length &&
        new Set(ky).size === y.length
      if (keyed) {
        const mx = new Map(x.map((e, i) => [kx[i] as string, e]))
        const my = new Map(y.map((e, i) => [ky[i] as string, e]))
        for (const k of new Set([...mx.keys(), ...my.keys()])) go(mx.get(k), my.get(k), `${path}[${k}]`)
        if (kx.join() !== ky.join() && [...mx.keys()].every((k) => my.has(k)) && mx.size === my.size)
          out.push(`${path}: the same members in another order`)
      } else {
        if (x.length !== y.length) out.push(`${path}.length: ${x.length} -> ${y.length}`)
        for (let i = 0; i < Math.min(x.length, y.length); i++) go(x[i], y[i], `${path}[${i}]`)
      }
      return
    }
    const ox = x as Record<string, J>
    const oy = y as Record<string, J>
    for (const k of [...new Set([...Object.keys(ox), ...Object.keys(oy)])].sort())
      go(ox[k], oy[k], path === '' ? k : `${path}.${k}`)
  }
  go(a, b, '')
  return out
}
