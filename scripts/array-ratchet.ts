/**
 * The ratchet on hand-built arrays in the engine: counts `new Array`, `.fill(`, `Array.from({ length` and typed arrays
 * made by hand in the published source of each domain of `packages/engine/src/lib`, and fails when a domain's count
 * is above its baseline in `scripts/array-ratchet.json`. Counts may go down but never up; after a conversion,
 * `--update` lowers the baseline to the counts now (it refuses to raise one).
 *
 *   node scripts/array-ratchet.ts            # check (part of make lint)
 *   node scripts/array-ratchet.ts --update   # record lower counts (make array-ratchet)
 *
 * The counting rules are in `scripts/banned-arrays.ts`; there is no allow-list and no exemption comment.
 */
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { join, relative } from 'node:path'
import { handBuiltCount, RATCHET_ROOT, ratchetDomain, ratchetProblems } from './banned-arrays.ts'

const ROOT = join(import.meta.dirname, '..')
const BASELINE = join(import.meta.dirname, 'array-ratchet.json')

function walk(dir: string, out: string[] = []): string[] {
  if (!existsSync(dir)) return out
  for (const name of readdirSync(dir)) {
    const path = join(dir, name)
    if (statSync(path).isDirectory()) walk(path, out)
    else out.push(path)
  }
  return out
}

const counts: Record<string, number> = {}
for (const file of walk(join(ROOT, RATCHET_ROOT))) {
  const domain = ratchetDomain(relative(ROOT, file))
  if (domain === undefined) continue
  counts[domain] = (counts[domain] ?? 0) + handBuiltCount(readFileSync(file, 'utf8'))
}
const baseline: Record<string, number> = existsSync(BASELINE) ? JSON.parse(readFileSync(BASELINE, 'utf8')) : {}
const problems = ratchetProblems(baseline, counts)
const total = (r: Record<string, number>): number => Object.values(r).reduce((a, b) => a + b, 0)

if (process.argv.includes('--update')) {
  if (existsSync(BASELINE) && problems.length > 0) {
    for (const p of problems) console.error(p)
    console.error('array-ratchet: a count went up; the baseline is never raised')
    process.exit(1)
  }
  const next = Object.fromEntries(
    Object.keys(counts)
      .sort()
      .map((d) => [d, counts[d] ?? 0]),
  )
  writeFileSync(BASELINE, `${JSON.stringify(next, null, 2)}\n`)
  console.log(`array-ratchet: baseline ${total(baseline)} -> ${total(next)}`)
} else {
  if (problems.length > 0) {
    for (const p of problems) console.error(p)
    process.exit(1)
  }
  const lower = Object.keys(counts).filter((d) => (counts[d] ?? 0) < (baseline[d] ?? 0))
  const note = lower.length > 0 ? ` (lower in ${lower.join(', ')}: make array-ratchet records it)` : ''
  console.log(`array-ratchet: ${total(counts)} hand-built arrays, none over the baseline${note}`)
}
