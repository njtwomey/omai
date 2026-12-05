/**
 * The before and after benchmark of the engine: the same workloads (`scripts/perf/workloads/`, small functions of the public API
 * that exist in both trees) run against two source trees, one fresh node process per tree per sample, alternating before and after
 * (A B A B ...), and the median, spread and gain of each written to a markdown table.
 *
 * One command:
 *
 *   node scripts/perf/compare.ts --before <root of the older tree> --after <root of the newer tree>
 *
 * A root is a checkout of the repository: the engine is read from `<root>/packages/engine/src/lib` with its own `node_modules`. The
 * older tree is made with `git worktree add --detach <path> <commit>` and `pnpm install` (do not commit in it). The harness nices every
 * process it starts. About 150 workloads take about an hour on a shared machine; the agents' lock (`.scratch/heavy.sh`) counts a lock
 * older than 20 minutes as stale, so under it run one group at a time (the results merge into the json, and each call rewrites the table):
 *
 *   for g in tensor autodiff linalg interpolation fft special distances random learners sessions splines \
 *     reductions nn models signal vision logic dynamics measures; do
 *     sh .scratch/heavy.sh node scripts/perf/compare.ts --before <older root> --after <newer root> --group $g
 *   done
 *
 * What it does for each workload: one discarded pair of runs (primes the file cache and the compile cache), then `--samples` pairs
 * (9 by default). A sample is a process (`workload-run.ts`) that loads the engine, prepares the inputs, makes a first call (its result
 * is hashed, outside the timing), warms up with a few more calls and times a window of calls; the figure of a sample is the time per
 * call in that window, a warm one. No collection is forced between the calls: one threw away the optimised code and made the next call
 * up to ten times slower. The report gives, per tree, the median of the samples and their range, and the gain, the median before over
 * the median after. The two result hashes are compared: a workload whose result differs is marked, with the size of the difference read
 * from a sketch of the numbers; a difference that was decided (a last-bit change) carries its reason from the workload, any other
 * difference is marked as unexpected. A workload that throws in the older tree is reported as not measured (and timed in the newer
 * one), one that throws in the newer tree as failed.
 *
 * Flags:
 *   --before <root>, --after <root>   the two trees (required)
 *   --samples <n>                     measured pairs per workload (9)
 *   --group <names>                   comma-separated groups to run (the first round: tensor, autodiff, linalg, interpolation, fft,
 *                                     special, distances, random, learners, sessions, splines; the later rounds of the efficiency work:
 *                                     reductions, nn, models, signal, vision, logic, dynamics, measures)
 *   --only <ids>                      comma-separated workload ids, or id prefixes (`tensor/matmul`); a workload measured again with
 *                                     more samples replaces its entry (the table says how many samples it has)
 *   --json <file>                     the raw samples, merged across runs (docs/perf/before-after-2026-12.json); a run against the
 *                                     same two commits adds or replaces its workloads, any other starts a new file
 *   --md <file>                       the table written from the json (docs/perf/before-after-2026-12.md); the text between the
 *                                     notes markers of an existing file is kept
 *   --report                          only write the table from the json, measure nothing
 *   --check                           run every chosen workload once in each tree and print whether it runs and whether the result
 *                                     is the same (one cold call each, so the times mean little; for writing workloads)
 *   --list                            print the workloads
 *
 * Timings carry 20 to 30% noise on a shared machine: the figures are medians of alternating runs, and a gain whose interquartile
 * ranges overlap is marked as within the noise. The compile cache of node (`NODE_COMPILE_CACHE`, in the temporary directory) only
 * shortens the start of each process, the same for both trees. To add a workload, write it in a file of `workloads/` with only APIs that
 * both trees have (`--check` tells), and add the file to `workloads/index.ts`.
 */
import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { arch, cpus, loadavg, platform, release, tmpdir } from 'node:os'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { formatMicros, median } from '../ep-perf-stats.ts'
import { workloads } from './workloads/index.ts'

const here = dirname(fileURLToPath(import.meta.url))
const runner = resolve(here, 'workload-run.ts')
const NOTES_START = '<!-- notes:start -->'
const NOTES_END = '<!-- notes:end -->'

// ---------------------------------------------------------------------------------------------------------------- arguments

const argv = process.argv.slice(2)
const flag = (name: string): boolean => argv.includes(name)
const value = (name: string): string | undefined => {
  const i = argv.indexOf(name)
  return i >= 0 ? argv[i + 1] : undefined
}
const list = (name: string): string[] | undefined => value(name)?.split(',').filter(Boolean)

const samples = Number(value('--samples') ?? 9)
const groups = list('--group')
const only = list('--only')
const jsonPath = resolve(value('--json') ?? resolve(here, '../../docs/perf/before-after-2026-12.json'))
const mdPath = resolve(value('--md') ?? resolve(here, '../../docs/perf/before-after-2026-12.md'))

const chosen = workloads.filter(
  (w) =>
    (groups === undefined || groups.includes(w.group)) &&
    (only === undefined || only.some((o) => w.id === o || w.id.startsWith(o))),
)

if (flag('--list')) {
  for (const w of chosen) console.log(`${w.id.padEnd(34)} ${w.title}`)
  process.exit(0)
}

// ---------------------------------------------------------------------------------------------------------------- one sample

/** What a sample process reports. */
interface Sample {
  readonly ms?: number
  readonly reps?: number
  readonly hash?: string
  readonly count?: number
  readonly sketch?: readonly number[]
  readonly error?: string
}

/** The measurements of one workload in one tree. */
interface TreeResult {
  readonly ms: readonly number[]
  readonly hash?: string
  readonly stable: boolean
  readonly count?: number
  readonly sketch?: readonly number[]
  readonly error?: string
}

/** The measurements of one workload. */
interface Entry {
  readonly id: string
  readonly group: string
  readonly title: string
  readonly changes?: string
  readonly ranAt: string
  readonly load1: number
  readonly before: TreeResult
  readonly after: TreeResult
  /** The size of the difference between the two results (see {@link sketchDifference}), when the hashes differ; null when the structures differ. */
  readonly size?: number | null
}

/** The stored file: what was compared, and the entries by workload id. */
interface Store {
  meta: Meta
  entries: Record<string, Entry>
}

interface Tree {
  readonly root: string
  readonly commit: string
  readonly subject: string
  readonly engineCommit: string
  readonly dirty: boolean
}

interface Meta {
  date: string
  before: Tree
  after: Tree
  machine: string
  system: string
  samples: number
  loadStart: readonly number[]
  loadEnd: readonly number[]
}

const compileCache = resolve(tmpdir(), 'omai-perf-compile-cache')

function runSample(root: string, id: string): Sample {
  mkdirSync(compileCache, { recursive: true })
  const r = spawnSync(
    'nice',
    [
      '-n',
      '15',
      process.execPath,
      '--conditions=source',
      '--experimental-transform-types',
      '--no-warnings',
      runner,
      '--root',
      root,
      '--id',
      id,
    ],
    {
      encoding: 'utf8',
      maxBuffer: 1 << 26,
      timeout: 300_000,
      env: { ...process.env, NODE_COMPILE_CACHE: compileCache },
    },
  )
  const out = r.stdout ?? ''
  const at = out.lastIndexOf('@@RESULT ')
  if (at < 0) {
    const tail = (r.stderr ?? '').trim().split('\n').slice(-2).join(' ')
    return { error: `no result (exit ${r.status ?? r.signal}): ${tail.slice(0, 160)}` }
  }
  return JSON.parse(out.slice(at + 9)) as Sample
}

function treeResult(runs: readonly Sample[]): TreeResult {
  const failed = runs.find((s) => s.error !== undefined)
  if (failed !== undefined) return { ms: [], stable: true, error: failed.error as string }
  const good = runs.filter((s) => s.ms !== undefined)
  const first = good[0]
  return {
    ms: good.map((s) => s.ms as number),
    ...(first?.hash === undefined ? {} : { hash: first.hash }),
    stable: good.every((s) => s.hash === first?.hash),
    ...(first?.count === undefined ? {} : { count: first.count }),
    ...(first?.sketch === undefined ? {} : { sketch: first.sketch }),
  }
}

// ---------------------------------------------------------------------------------------------------------------- the trees

const git = (root: string, args: string[]): string => {
  try {
    return execFileSync('git', ['-C', root, ...args], { encoding: 'utf8' }).trim()
  } catch {
    return ''
  }
}

/** A commit subject cut at a word near `n` characters. */
function shorten(s: string, n: number): string {
  if (s.length <= n) return s
  const cut = s.lastIndexOf(' ', n)
  return `${s.slice(0, cut > 0 ? cut : n)} ...`
}

function describeTree(rootArg: string): Tree {
  const root = resolve(rootArg)
  return {
    root,
    commit: git(root, ['rev-parse', '--short=9', 'HEAD']),
    subject: shorten(git(root, ['log', '-1', '--format=%s']), 100),
    engineCommit: git(root, ['log', '-1', '--format=%h', '--', 'packages/engine/src']),
    dirty: git(root, ['status', '--porcelain', '--', 'packages/engine/src']) !== '',
  }
}

function machine(): { machine: string; system: string } {
  const sysctl = (key: string): string => {
    try {
      return execFileSync('sysctl', ['-n', key], { encoding: 'utf8' }).trim()
    } catch {
      return ''
    }
  }
  const brand = sysctl('machdep.cpu.brand_string') || cpus()[0]?.model || 'unknown cpu'
  const cores = sysctl('hw.ncpu') || String(cpus().length)
  const mem = Number(sysctl('hw.memsize')) || 0
  return {
    machine: `${brand}, ${cores} cores${mem > 0 ? `, ${Math.round(mem / 2 ** 30)} GB` : ''}`,
    system: `${platform()} ${release()} (${arch()}), node ${process.version}`,
  }
}

const loadNow = (): number[] => loadavg().map((x) => Math.round(x * 100) / 100)

// ---------------------------------------------------------------------------------------------------------------- statistics

function quantile(xs: readonly number[], q: number): number {
  const s = [...xs].sort((a, b) => a - b)
  const pos = (s.length - 1) * q
  const lo = Math.floor(pos)
  const hi = Math.ceil(pos)
  return (s[lo] as number) + ((s[hi] as number) - (s[lo] as number)) * (pos - lo)
}

interface Summary {
  readonly median: number
  readonly min: number
  readonly max: number
  readonly q1: number
  readonly q3: number
}

const summary = (xs: readonly number[]): Summary => ({
  median: median(xs),
  min: Math.min(...xs),
  max: Math.max(...xs),
  q1: quantile(xs, 0.25),
  q3: quantile(xs, 0.75),
})

/** The size of the difference between two sketches, relative to the largest entry; `null` when their structures differ. */
function sketchDifference(a: TreeResult, b: TreeResult): number | null {
  if (a.sketch === undefined || b.sketch === undefined || a.count !== b.count || a.sketch.length !== b.sketch.length)
    return null
  let top = 0
  let diff = 0
  for (let i = 0; i < a.sketch.length; i++) {
    const x = a.sketch[i] as number
    const y = b.sketch[i] as number
    if (Number.isNaN(x) && Number.isNaN(y)) continue
    if (Number.isNaN(x) || Number.isNaN(y)) return Number.POSITIVE_INFINITY
    if (Number.isFinite(x)) top = Math.max(top, Math.abs(x))
    diff = Math.max(diff, Math.abs(x - y))
  }
  return top > 0 ? diff / top : diff
}

/** A result without its sketch (the stored file keeps the size of the difference, not the numbers). */
function withoutSketch(r: TreeResult): TreeResult {
  const { sketch: _sketch, ...rest } = r
  return rest
}

// ---------------------------------------------------------------------------------------------------------------- measuring

function measure(): void {
  const before = describeTree(value('--before') ?? fail('--before <root> is required'))
  const after = describeTree(value('--after') ?? fail('--after <root> is required'))
  for (const t of [before, after]) {
    if (!existsSync(resolve(t.root, 'packages/engine/src/lib'))) fail(`${t.root} has no packages/engine/src/lib`)
  }
  const check = flag('--check')
  const { machine: cpu, system } = machine()
  const meta: Meta = {
    date: new Date().toISOString().slice(0, 10),
    before,
    after,
    machine: cpu,
    system,
    samples,
    loadStart: loadNow(),
    loadEnd: loadNow(),
  }
  let store: Store = { meta, entries: {} }
  if (!check && existsSync(jsonPath)) {
    const old = JSON.parse(readFileSync(jsonPath, 'utf8')) as Store
    if (
      old.meta.before.commit === before.commit &&
      old.meta.after.commit === after.commit &&
      old.meta.after.engineCommit === after.engineCommit
    ) {
      store = { meta: { ...old.meta, loadEnd: meta.loadEnd }, entries: old.entries }
    } else {
      console.error(
        `${jsonPath} holds a run of other trees (${old.meta.before.commit}..${old.meta.after.commit}); starting a new one`,
      )
    }
  }
  console.error(
    `before ${before.commit} (${before.root})\nafter  ${after.commit} (${after.root})\n${chosen.length} workloads, ${check ? 'check' : `${samples} samples`}, load ${loadNow().join(' ')}`,
  )

  for (const w of chosen) {
    const load1 = loadNow()[0] as number
    const runsBefore: Sample[] = []
    const runsAfter: Sample[] = []
    const rounds = check ? 1 : samples + 1
    let failedBefore: Sample | undefined
    for (let i = 0; i < rounds; i++) {
      // a workload the older tree cannot run is still timed in the newer one (its figure is reported, without a gain)
      const b = failedBefore ?? runSample(before.root, w.id)
      if (b.error !== undefined && failedBefore === undefined) {
        failedBefore = b
        runsBefore.push(b)
      }
      const a = runSample(after.root, w.id)
      if (b.error === undefined && (i > 0 || check)) runsBefore.push(b)
      if (i > 0 || check || a.error !== undefined) runsAfter.push(a)
      if (a.error !== undefined) break
    }
    const resultBefore = treeResult(runsBefore)
    const resultAfter = treeResult(runsAfter)
    const differs = resultBefore.hash !== resultAfter.hash
    const size =
      differs && resultBefore.hash !== undefined && resultAfter.hash !== undefined
        ? sketchDifference(resultBefore, resultAfter)
        : undefined
    const entry: Entry = {
      id: w.id,
      group: w.group,
      title: w.title,
      ...(w.changes === undefined ? {} : { changes: w.changes }),
      ranAt: new Date().toISOString(),
      load1,
      before: withoutSketch(resultBefore),
      after: withoutSketch(resultAfter),
      ...(size === undefined ? {} : { size }),
    }
    console.error(line(entry))
    if (!check) {
      store.entries[w.id] = entry
      store.meta.loadEnd = loadNow()
      mkdirSync(dirname(jsonPath), { recursive: true })
      writeFileSync(jsonPath, `${JSON.stringify(store)}\n`)
    }
  }
  if (!check) writeReport(store)
}

function fail(message: string): never {
  console.error(message)
  process.exit(2)
}

/** One progress line. */
function line(e: Entry): string {
  if (e.before.error !== undefined) return `${e.id.padEnd(32)} SKIPPED before: ${e.before.error}`
  if (e.after.error !== undefined) return `${e.id.padEnd(32)} FAILED after: ${e.after.error}`
  const b = summary(e.before.ms)
  const a = summary(e.after.ms)
  const same =
    e.before.hash === e.after.hash
      ? 'same'
      : `DIFFERS ${e.size === undefined || e.size === null ? 'structure' : e.size.toExponential(1)}`
  return `${e.id.padEnd(32)} ${formatMicros(b.median * 1000).padStart(9)} -> ${formatMicros(a.median * 1000).padStart(9)}  ${(b.median / a.median).toFixed(2)}x  ${same}`
}

// ---------------------------------------------------------------------------------------------------------------- the report

const fmtMs = (ms: number): string => formatMicros(ms * 1000)
const cell = (s: Summary): string => `${fmtMs(s.median)} (${fmtMs(s.min)} to ${fmtMs(s.max)})`
const fmtGain = (g: number): string => (g >= 10 ? g.toFixed(0) : g.toFixed(2))

/** The number of samples a run asked for; a workload measured with another number says so in the table. */
let nominalSamples = samples
const sci = (x: number): string => (x === 0 ? '0' : x.toExponential(0))

interface Row {
  readonly e: Entry
  readonly b: Summary
  readonly a: Summary
  readonly gain: number
  readonly noise: boolean
  readonly differs: boolean
  readonly size: number | null
}

function rowOf(e: Entry): Row | undefined {
  if (
    e.before.error !== undefined ||
    e.after.error !== undefined ||
    e.before.ms.length === 0 ||
    e.after.ms.length === 0
  )
    return undefined
  const b = summary(e.before.ms)
  const a = summary(e.after.ms)
  return {
    e,
    b,
    a,
    gain: b.median / a.median,
    noise: Math.max(b.q1, a.q1) <= Math.min(b.q3, a.q3),
    differs: e.before.hash !== e.after.hash,
    size: e.size === undefined ? null : e.size,
  }
}

function resultCell(r: Row): string {
  const unstable = !r.e.before.stable || !r.e.after.stable ? ' (not repeatable between runs of one tree)' : ''
  if (!r.differs) return `same${unstable}`
  const size = r.size === null ? 'the structure differs' : `largest difference ${sci(r.size)} of the largest entry`
  return r.e.changes === undefined
    ? `**DIFFERS**: ${size}${unstable}`
    : `differs, decided: ${r.e.changes}; ${size}${unstable}`
}

function gainCell(r: Row): string {
  const g = `${fmtGain(r.gain)}x`
  if (r.noise) return `${g} (within the noise)`
  return r.gain >= 1 ? `**${g}**` : `${g} slower`
}

function table(rows: readonly Row[]): string[] {
  const out = ['| Workload | Before | After | Gain | Result |', '| --- | --- | --- | --- | --- |']
  for (const r of rows) {
    const n = r.e.before.ms.length
    const more = n === nominalSamples ? '' : ` (${n} samples)`
    out.push(`| \`${r.e.id}\` ${r.e.title}${more} | ${cell(r.b)} | ${cell(r.a)} | ${gainCell(r)} | ${resultCell(r)} |`)
  }
  return out
}

function writeReport(store: Store): void {
  const { meta } = store
  nominalSamples = meta.samples
  const entries = workloads.map((w) => store.entries[w.id]).filter((e): e is Entry => e !== undefined)
  const rows = entries.map(rowOf).filter((r): r is Row => r !== undefined)
  const skipped = entries.filter((e) => e.before.error !== undefined)
  const failed = entries.filter((e) => e.before.error === undefined && e.after.error !== undefined)
  const loads = entries.map((e) => e.load1)
  const geo = Math.exp(rows.reduce((s, r) => s + Math.log(r.gain), 0) / Math.max(1, rows.length))
  const notes = existsSync(mdPath) ? readNotes(readFileSync(mdPath, 'utf8')) : undefined
  const treeLine = (label: string, t: Tree): string =>
    `- ${label}: \`${t.commit}\` (${t.subject}); the engine source last changed at \`${t.engineCommit}\`${t.dirty ? ', with uncommitted changes' : ''}`
  const md: string[] = [
    '# Before and after: the efficiency work of 2026-12',
    '',
    'The same workloads against two trees of the engine, one fresh node process per tree per sample, alternating before and after.',
    'Written by `scripts/perf/compare.ts` (the command and the method are at the top of that file); do not edit the tables by hand.',
    '',
    `- Date: ${meta.date}`,
    treeLine('Before', meta.before),
    treeLine('After', meta.after),
    `- Machine: ${meta.machine}; ${meta.system}`,
    `- Load average (1, 5 and 15 minutes) when the run started: ${meta.loadStart.join(', ')}; when it ended: ${meta.loadEnd.join(', ')}; the 1-minute figure when each workload started: ${loads.length === 0 ? 'n/a' : `${Math.min(...loads)} to ${Math.max(...loads)}`}`,
    `- Samples: ${meta.samples} measured pairs per workload after one discarded pair (a workload measured more often says so); a figure is the median of the samples, in brackets the smallest and largest; the gain is the median before over the median after.`,
    '- Timings carry about 20 to 30% noise on a shared machine (other agents and the owner were using it). A gain is marked as within the noise when the interquartile ranges of the two sets of samples overlap. Read gains below about 1.3x as no change.',
    '- A workload is a call of a few milliseconds to a few hundred; an inner repeat is named in its description (x 200). Only APIs present in both trees are used.',
    "- Result: the hash of the first call's result in each tree. Where it differs the size of the difference is read from a sketch of the output numbers; differences that were decided (last-bit changes) carry their reason, any other difference is marked.",
    '',
    `Measured ${rows.length} of ${workloads.length} workloads; geometric mean of the gains ${geo.toFixed(2)}x (all workloads count the same, so it says little about any one program).`,
    '',
  ]
  const top = [...rows]
    .sort((x, y) => y.gain - x.gain)
    .filter((r) => !r.noise)
    .slice(0, 12)
  md.push('## The biggest gains', '', ...table(top), '')
  const slower = rows.filter((r) => r.gain < 1.1)
  md.push(
    '## Slower or unchanged',
    '',
    'Workloads whose gain is below 1.1x. A gain below 1 that is not marked as within the noise would be a slowdown.',
    '',
  )
  md.push(...(slower.length === 0 ? ['No workload.'] : table(slower)), '')
  const changed = rows.filter((r) => r.differs)
  md.push('## Results that changed', '')
  md.push(...(changed.length === 0 ? ['No result changed.'] : table(changed)), '')
  if (skipped.length + failed.length > 0) {
    md.push('## Not measured', '')
    for (const e of skipped) {
      const after = e.after.ms.length === 0 ? '' : `; in the after tree it takes ${cell(summary(e.after.ms))}`
      md.push(`- \`${e.id}\` cannot run in the before tree (${e.before.error})${after}`)
    }
    for (const e of failed) md.push(`- \`${e.id}\` failed in the after tree: ${e.after.error}`)
    md.push('')
  }
  md.push('## Notes', '', NOTES_START, notes ?? '(none yet)', NOTES_END, '')
  const groupNames = [...new Set(workloads.map((w) => w.group))]
  for (const g of groupNames) {
    const gr = rows.filter((r) => r.e.group === g)
    if (gr.length === 0) continue
    md.push(`## ${g}`, '', ...table(gr), '')
  }
  mkdirSync(dirname(mdPath), { recursive: true })
  writeFileSync(mdPath, `${md.join('\n')}`)
  console.error(`wrote ${mdPath}`)
}

function readNotes(text: string): string | undefined {
  const a = text.indexOf(NOTES_START)
  const b = text.indexOf(NOTES_END)
  return a >= 0 && b > a ? text.slice(a + NOTES_START.length, b).trim() : undefined
}

if (flag('--report')) {
  if (!existsSync(jsonPath)) fail(`${jsonPath} does not exist`)
  writeReport(JSON.parse(readFileSync(jsonPath, 'utf8')) as Store)
} else {
  measure()
}
