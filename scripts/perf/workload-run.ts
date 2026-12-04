/**
 * One sample of one workload in one process, for `scripts/perf/compare.ts` (not run by hand, except to debug a workload):
 *
 *   node --conditions=source --experimental-transform-types --no-warnings scripts/perf/workload-run.ts --root <repo root> --id <workload id> [--trace]
 *
 * It loads the engine domains the workload asks for from `<root>/packages/engine/src/lib`, prepares the inputs, makes the first call
 * (whose result is hashed, outside the timing), warms up with a few more calls and times a window of calls (as many as fill the
 * workload's budget, at least one). It never forces a collection: an explicit full collection made the next call of some code up to ten
 * times slower (the optimised code is thrown away with it), a cost no program pays. The last line it prints is `@@RESULT <json>`: the milliseconds per call, the
 * calls timed, the setup time, the hash of the result and a strided sketch of its numbers (for the size of a difference between two trees).
 * With `--trace` the time of every call is printed to stderr.
 */
import { createHash } from 'node:crypto'
import { pathToFileURL } from 'node:url'
import { workloads } from './workloads/index.ts'
import type { Libs } from './workloads/libs.ts'
import type { Use } from './workloads/types.ts'

const argValue = (name: string): string | undefined => {
  const i = process.argv.indexOf(name)
  return i >= 0 ? process.argv[i + 1] : undefined
}

const root = argValue('--root')
const id = argValue('--id')
if (root === undefined || id === undefined) {
  console.error('usage: workload-run.ts --root <repo root> --id <workload id>')
  process.exit(2)
}

const emit = (payload: object): never => {
  process.stdout.write(`\n@@RESULT ${JSON.stringify(payload)}\n`, () => process.exit(0))
  return undefined as never
}

const modules = new Map<string, Promise<unknown>>()
const use: Use = <K extends keyof Libs>(domain: K): Promise<Libs[K]> => {
  let m = modules.get(domain)
  if (m === undefined) {
    m = import(pathToFileURL(`${root}/packages/engine/src/lib/${domain}/index.ts`).href)
    modules.set(domain, m)
  }
  return m as Promise<Libs[K]>
}

/** What the digest of a value needs from the tree's tensor module. */
interface TensorLib {
  readonly toFlat: (t: unknown) => number[]
}

/** The numbers of a value in a fixed order (shapes and string codes included, so a change of structure changes the hash). */
function numbersOf(v: unknown, lib: TensorLib, out: number[], depth = 0): void {
  if (typeof v === 'number') out.push(Number.isNaN(v) ? Number.NaN : v)
  else if (typeof v === 'boolean') out.push(v ? 1 : 0)
  else if (typeof v === 'bigint') out.push(Number(v))
  else if (typeof v === 'string') {
    out.push(v.length)
    for (let i = 0; i < v.length; i++) out.push(v.charCodeAt(i))
  } else if (v === null || v === undefined) out.push(-7.5)
  else if (ArrayBuffer.isView(v)) {
    const a = v as unknown as ArrayLike<number>
    out.push(a.length)
    for (let i = 0; i < a.length; i++) out.push(Number(a[i]))
  } else if (Array.isArray(v)) {
    out.push(v.length)
    for (const x of v) numbersOf(x, lib, out, depth + 1)
  } else if (typeof v === 'object' && depth < 12) {
    const o = v as { readonly shape?: unknown; readonly dtype?: unknown }
    if (Array.isArray(o.shape) && typeof o.dtype === 'string') {
      out.push(o.shape.length, ...(o.shape as number[]))
      const flat = lib.toFlat(v)
      for (let i = 0; i < flat.length; i++) out.push(flat[i] as number)
    } else {
      for (const k of Object.keys(o).sort()) {
        numbersOf(k, lib, out, depth + 1)
        numbersOf((o as Record<string, unknown>)[k], lib, out, depth + 1)
      }
    }
  }
}

/** The sha256 of the float64 bytes of the numbers of a value, the count, and about 2048 of them at an even stride. */
function digest(v: unknown, lib: TensorLib): { hash: string; count: number; sketch: number[] } {
  const nums: number[] = []
  numbersOf(v, lib, nums)
  const bytes = new Float64Array(nums.length)
  for (let i = 0; i < nums.length; i++) bytes[i] = nums[i] as number
  const hash = createHash('sha256').update(new Uint8Array(bytes.buffer)).digest('hex').slice(0, 16)
  const stride = Math.max(1, Math.ceil(nums.length / 2048))
  const sketch: number[] = []
  for (let i = 0; i < nums.length; i += stride) sketch.push(nums[i] as number)
  return { hash, count: nums.length, sketch }
}

try {
  const w = workloads.find((x) => x.id === id)
  if (w === undefined) throw new Error(`no workload named ${id}`)
  const tensorLib = (await use('tensor')) as unknown as TensorLib
  const s0 = performance.now()
  const fn = await w.setup(use)
  const setupMs = performance.now() - s0

  const trace: number[] = []
  const timed = (): { ms: number; value: unknown } => {
    const t = performance.now()
    const value = fn()
    const ms = performance.now() - t
    trace.push(ms)
    return { ms, value }
  }
  const first = timed()
  const result = digest(first.value, tensorLib)
  let best = first.ms
  let spent = first.ms
  let calls = 1
  if (first.ms < 1000) {
    // a call of 400 ms or more is warm after one more call; shorter ones are repeated for about 60 ms and at least three calls
    const least = first.ms >= 400 ? 2 : 3
    while (calls < least || (first.ms < 100 && spent < 60 && calls < 400)) {
      const r = timed()
      best = Math.min(best, r.ms)
      spent += r.ms
      calls++
    }
  }
  const budget = w.budgetMs ?? 150
  const reps = first.ms >= 1000 ? 1 : Math.max(1, Math.min(2000, Math.floor(budget / Math.max(best, 1e-4))))
  const t = performance.now()
  for (let i = 0; i < reps; i++) fn()
  const ms = (performance.now() - t) / reps
  if (process.argv.includes('--trace'))
    console.error(`calls (ms): ${trace.map((x) => x.toFixed(1)).join(' ')}; window ${reps} x ${ms.toFixed(1)}`)
  emit({ ms, reps, firstMs: first.ms, setupMs, ...result })
} catch (e) {
  emit({ error: e instanceof Error ? `${e.message.split('\n')[0]}` : String(e) })
}
