/**
 * The VI digest: the proof that a change to variational inference moved, or did not move, what the suite measures. It computes,
 * for every cell of the default grid (the targets of the suite against the settings read from the registry, at small fixed
 * budgets and seeds), the verdict and the numbers behind it, and the registry (the three tables, the settings, the targets and
 * their declared differences), and compares them to the committed baseline `docs/probprog/vi-digest.json`.
 *
 *   make vi-digest                      compute and write `.cache/vi-digest/digest.json`
 *   make vi-digest-check                compare to the baseline; exit 1 with what moved (which cell, which field, old and new)
 *   make vi-digest-check ARGS="--exact"             fail unless every verdict, count and word is identical and numbers equal to 12 digits
 *   make vi-digest-check ARGS="--bits"              fail unless every number is identical at full precision
 *   make vi-digest-check ARGS="--only gaussian-2d"  one target, setting, family or difficulty (a name or prefix); several with commas
 *   make vi-digest-check ARGS="--fast"              every setting on the cheapest target of each difficulty and the targets with a batch or an
 *                                                   external method, and the registry: a fraction of the time (`fastTargets` in vi-digest-core.ts)
 *   make vi-digest-check ARGS="--all"               print every move instead of the first 25
 *   make vi-digest ARGS="--grid all"                compute every pair of an automatic guide and an estimator (not compared; no baseline)
 *   make vi-digest-check ARGS="--accept"            rewrite the baseline: only for a deliberate change, in a commit of its own
 *
 * Levels reached by a comparison, from the strictest: `bits` (every number identical at full precision), `exact` (verdicts,
 * statuses, counts and words identical, numbers equal to 12 significant digits), `tolerant` (numbers within 1e-6 relative,
 * bounds within 1e-4 nats, every verdict identical), or none. `--bits` and `--exact` fail below their level; the default fails
 * only below `tolerant`. The matrix is serial and keyed, so a digest of unchanged code is byte-identical on one machine; the
 * seconds are not kept.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { sha256 } from './digest-common.ts'
import {
  compactVi,
  compareVi,
  computeViDigest,
  defaultViTolerances,
  fastTargets,
  type ViDigest,
  viDigestText,
} from './vi-digest-core.ts'
import { viFitters } from './vi-fitters.ts'

const ROOT = join(import.meta.dirname, '..')
const BASELINE = join(ROOT, 'docs/probprog/vi-digest.json')
const args = process.argv.slice(2)
const flag = (name: string): boolean => args.includes(`--${name}`)
const option = (name: string): string | undefined => {
  const i = args.indexOf(`--${name}`)
  return i >= 0 ? args[i + 1] : undefined
}
// `--fast` is `--only` on the cells of the fast targets, with the registry compared as well (it has every setting on it)
const fast = flag('fast')
const only = fast ? fastTargets().map((t) => `cell/${t.name}/`) : option('only')?.split(',')
const cache = resolve(ROOT, option('cache') ?? '.cache/vi-digest')
const baselinePath = resolve(ROOT, option('baseline') ?? BASELINE)
const tolerances = {
  number: Number(option('tol-number') ?? defaultViTolerances.number),
  floor: defaultViTolerances.floor,
  elbo: Number(option('tol-elbo') ?? defaultViTolerances.elbo),
}

const out = (s: string): void => void process.stdout.write(`${s}\n`)
const t0 = Date.now()
let done = 0
out(
  `vi-digest: computing${only === undefined ? ' every cell' : fast ? ` the ${only.length} fast targets` : ` ${only.join(', ')}`} (serial, in this process)`,
)
const grid = option('grid') === 'all' ? 'all' : 'default'
if (grid === 'all' && (flag('check') || flag('accept'))) {
  out('vi-digest: the baseline is the default grid; --grid all only computes (into .cache/vi-digest/)')
  process.exit(2)
}
const digest = computeViDigest({
  grid,
  fitters: viFitters,
  ...(only === undefined ? {} : { only }),
  ...(flag('quiet')
    ? {}
    : {
        progress: (key: string, ms: number): void => {
          done += 1
          if (flag('verbose') || ms >= 3000)
            out(`  ${String(done).padStart(4)}  ${key.padEnd(72)} ${(ms / 1000).toFixed(2)} s`)
        },
      }),
})
const kept = compactVi(digest)
const text = viDigestText(kept)
out(
  `vi-digest: ${Object.keys(kept.items).length} cells in ${((Date.now() - t0) / 1000).toFixed(1)} s, digest sha256 ${sha256(text).slice(0, 16)}`,
)

if (flag('accept')) {
  if (only !== undefined) {
    out('vi-digest: --accept rewrites the whole baseline; run it without --only')
    process.exit(2)
  }
  writeFileSync(baselinePath, text)
  out(
    `vi-digest: baseline written to ${baselinePath} (${(text.length / 1e6).toFixed(2)} MB); commit it on its own, with the reason`,
  )
  process.exit(0)
}

if (!flag('check')) {
  mkdirSync(cache, { recursive: true })
  writeFileSync(join(cache, 'digest.json'), text)
  out(`vi-digest: wrote ${join(cache, 'digest.json')}`)
  if (existsSync(baselinePath) && only === undefined)
    out(
      `vi-digest: ${readFileSync(baselinePath, 'utf8') === text ? 'identical to the committed baseline' : 'differs from the committed baseline (run make vi-digest-check)'}`,
    )
  process.exit(0)
}

// ----- check -----
if (!existsSync(baselinePath)) {
  out(`vi-digest-check: no baseline at ${baselinePath}; run make vi-digest-check ARGS="--accept" on the unchanged code`)
  process.exit(2)
}
const base = JSON.parse(readFileSync(baselinePath, 'utf8')) as ViDigest
const { level, moves, compared } = compareVi(base, kept, tolerances, only, { registry: fast || only === undefined })

const worst = moves.filter((m) => m.level === 'exact' || m.level === 'number')
const noted = moves.filter((m) => m.level === 'rounded' || m.level === 'bits')
const want = flag('bits') ? 'bits' : flag('exact') ? 'exact' : 'tolerant'
const order = ['none', 'tolerant', 'exact', 'bits']
const ok = order.indexOf(level) >= order.indexOf(want)

const show = (list: typeof moves, limit: number): void => {
  const byItem = new Map<string, typeof moves>()
  for (const m of list) byItem.set(m.item, [...(byItem.get(m.item) ?? []), m])
  let shown = 0
  for (const [item, ms] of byItem) {
    if (shown >= limit) return void out(`  ... ${byItem.size - shown} more cells (use --only to narrow)`)
    shown += 1
    out(`  ${item}`)
    for (const m of ms.slice(0, 8))
      out(`    ${m.path}: ${m.was} -> ${m.now}${m.by === undefined ? '' : `  (by ${m.by.toExponential(2)})`}`)
    if (ms.length > 8) out(`    ... ${ms.length - 8} more fields`)
  }
}

if (worst.length > 0) {
  out(`vi-digest-check: ${worst.length} moves in ${new Set(worst.map((m) => m.item)).size} of ${compared} cells`)
  show(worst, flag('all') ? Number.POSITIVE_INFINITY : 25)
}
if (noted.length > 0 && (worst.length === 0 || flag('verbose'))) {
  out(
    `vi-digest-check: ${noted.length} numbers differ within the tolerance or in the last digits only, in ${new Set(noted.map((m) => m.item)).size} cells`,
  )
  show(noted, flag('verbose') ? 25 : 5)
}
out(
  `vi-digest-check: compared ${compared} cells; level reached: ${level.toUpperCase()}${level === 'bits' ? ' (every number identical at full precision)' : level === 'exact' ? ' (verdicts, counts and words identical, numbers to 12 digits)' : level === 'tolerant' ? ' (numbers within the tolerance, the rest identical)' : ''}`,
)
out(
  `vi-digest-check: ${ok ? 'PASS' : 'FAIL'} (wanted at least ${want.toUpperCase()}; tolerances: numbers ${tolerances.number} relative, bounds ${tolerances.elbo} nats)`,
)
process.exit(ok ? 0 : 1)
