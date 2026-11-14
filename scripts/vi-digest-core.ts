/**
 * The machinery of the VI digest (`scripts/vi-digest.ts`, `make vi-digest`, `make vi-digest-check`): the proof that a change to
 * variational inference moved, or did not move, what the suite measures. For every cell of the default grid (every target of
 * the suite against every setting read from the registry, at the suite's small fixed budgets and seeds) it keeps the verdict,
 * the status, the steps and the numbers behind the verdict (the worst mean error in reference standard deviations, the extremes
 * of the sd ratio, the ELBO gap to the reference log evidence, the drift of the ELBO), and it keeps the registry: the three
 * tables with what each entry declares, their knob spaces, the settings and the targets with their tolerances and declared
 * differences. `compareVi` says at which level two digests agree: bit-identical, exact (every verdict, count and word identical,
 * numbers equal to 12 significant digits) or within a stated tolerance. Nothing here reads a clock or a random source: a digest of
 * unchanged code is byte-identical to the last on one machine. The shared leaf helpers are in `digest-common.ts`.
 */

import {
  estimators,
  guides,
  inits,
  type ViCell,
  type ViFitters,
  type ViSetting,
  type ViTarget,
  viApplies,
  viCell,
  viSettings,
  viTargets,
} from '../packages/engine/src/lib/probprog/variational/index.ts'
import { canonical, chosen, type J, plain, round12, sha256, short, walk } from './digest-common.ts'

/** One item of the digest: one cell of the matrix. */
export interface ViItem {
  readonly kind: 'cell'
  /** Compared as text: the verdict, the status, the steps and the counts, and the reason where it is a sentence of the library's. */
  readonly exact: J
  /** Compared to a tolerance: the numbers behind the verdict. */
  readonly num: J
  /** The hash of the full-precision numbers and the exact part, so a changed last digit is seen. */
  readonly bits: string
}

/** The digest: the cells and the registry. */
export interface ViDigest {
  readonly format: 1
  readonly items: { readonly [key: string]: ViItem }
  /** The tables, the settings and the targets: what each declares, with the knob spaces. */
  readonly registry: J
}

/**
 * The targets of the fast subset of the digest (`--fast`): one cheap target of almost every difficulty, chosen from the seconds the
 * full grid spent on each (about a quarter of the 30 minutes of the 2,382 cells measured on a shared machine), and the targets
 * that carry something the others do not (the batch of the subsampled target, the data of the two external methods). Every setting
 * of the grid has cells on them, so a change to any entry of a table, to the driver or to a method kind moves a cell of the subset;
 * what it leaves out is the other targets of each difficulty (the same settings on harder or larger posteriors) and the
 * hierarchical and the other high-dimensional ones, which `make vi-digest-check` without `--fast` covers. A test holds that every
 * name is a target, every setting has a cell on them and every external kind and the batch are reached.
 */
export const fastTargetNames: readonly string[] = [
  'normal-normal-mean',
  'gaussian-2d-correlated',
  'neal-funnel-centred',
  'student-t-location',
  'two-modes-2d',
  'mixture-labels',
  'logistic-regression',
  'positive-scale',
  'logistic-thirty-features',
  'linear-regression-large-data',
  'gaussian-process-fixed-kernel',
  'bayesian-neural-network',
]

/**
 * The targets of the fast subset.
 *
 * @returns The targets of {@link fastTargetNames}, in the order of the suite.
 * @throws Error when a name is not a target of the suite.
 */
export function fastTargets(): readonly ViTarget[] {
  for (const name of fastTargetNames)
    if (!viTargets.some((t) => t.name === name)) throw new Error(`the fast subset names no target '${name}'`)
  return viTargets.filter((t) => fastTargetNames.includes(t.name))
}

/** The key of a cell: `cell/<target>/<setting>`. */
export const cellKey = (target: string, setting: string): string => `cell/${target}/${setting}`

/**
 * Whether a cell is chosen by `--only`: a name or prefix of the target, the setting, the family or the difficulty, or a prefix of
 * the key.
 */
export function cellChosen(only: readonly string[] | undefined, target: ViTarget, setting: ViSetting): boolean {
  if (only === undefined) return true
  const key = cellKey(target.name, setting.name)
  return only.some(
    (o) =>
      chosen([o], key) ||
      target.name.startsWith(o) ||
      setting.name.startsWith(o) ||
      setting.family === o ||
      target.difficulty === o,
  )
}

/** The text of a reason that is a sentence of the library's, and not a measurement formatted to two digits. */
const reasonOf = (c: ViCell): string | null =>
  c.verdict === 'wrong' || c.verdict === 'unconverged' || c.verdict === 'agrees' ? null : c.reason

/**
 * The item of one cell: the verdict and what is compared as text, the numbers, and the hash of both at full precision.
 *
 * @param c - The cell.
 * @returns The item (the seconds are left out: they are a measurement of the machine).
 */
export function cellItem(c: ViCell): ViItem {
  const exact: Record<string, J> = {
    verdict: c.verdict,
    status: c.status,
    steps: c.steps,
    quantities: c.quantities,
    worst: c.worst ?? null,
    reason: reasonOf(c),
    ...(c.surprise === true ? { surprise: true } : {}),
  }
  const num: Record<string, J> = {
    ...(c.meanError === undefined ? {} : { meanError: c.meanError }),
    ...(c.sdRatioMin === undefined ? {} : { sdRatioMin: c.sdRatioMin }),
    ...(c.sdRatioMax === undefined ? {} : { sdRatioMax: c.sdRatioMax }),
    ...(c.elboGap === undefined ? {} : { elboGap: c.elboGap }),
    ...(c.drift === undefined ? {} : { drift: c.drift }),
  }
  const plainNum = plain(num)
  return { kind: 'cell', exact: plain(exact), num: plainNum, bits: sha256(canonical({ exact, num })) }
}

const KEYS_DROPPED = new Set(['label', 'description', 'descriptions', 'unit'])

/** A space (or any value) as data with the descriptive text left out: the structure, bounds, choices and defaults a run depends on. */
function structural(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(structural)
  if (v !== null && typeof v === 'object')
    return Object.fromEntries(
      Object.entries(v as Record<string, unknown>)
        .filter(([k]) => !KEYS_DROPPED.has(k))
        .map(([k, x]) => [k, structural(x)]),
    )
  return v
}

/** What an entry of a table declares: its data, with the knob space, and the functions as the words they are (a bound that depends on a knob is evaluated at the knob's default). */
function entryJson(
  e: { readonly name: string; readonly knobs: unknown; readonly bound?: unknown } & Record<string, unknown>,
): J {
  const { knobs, bound, check, make, start, ...data } = e as Record<string, unknown>
  void check
  void make
  void start
  return plain({
    ...data,
    knobs: structural(knobs),
    ...(bound === undefined ? {} : { bound: typeof bound === 'function' ? 'function of the knobs' : bound }),
  })
}

/** The registry and the suite as data: the three tables, the settings of both grids, and the targets with their tolerances and declared differences. */
export function registryDigest(): J {
  const target = (t: ViTarget): J =>
    plain({
      name: t.name,
      difficulty: t.difficulty,
      dimension: t.dimension,
      tags: t.tags,
      quantities: t.quantities ?? null,
      tolerance: { tier: t.tolerance.tier, meanError: t.tolerance.meanError, sdRatio: t.tolerance.sdRatio },
      quantityTolerance: Object.fromEntries(
        Object.entries(t.quantityTolerance ?? {}).map(([q, x]) => [
          q,
          { tier: x.tier, meanError: x.meanError, sdRatio: x.sdRatio },
        ]),
      ),
      reference: t.reference,
      expect: t.expect.map((e) => ({ settings: e.settings, deviation: e.deviation })),
      budget: t.budget ?? 1,
      draws: t.draws ?? 2000,
      ...(t.subsample === undefined ? {} : { subsample: t.subsample }),
      ...(t.external === undefined ? {} : { external: t.external }),
    })
  return plain({
    estimators: estimators.entries.map((e) => entryJson(e as never)),
    guides: guides.entries.map((e) => entryJson(e as never)),
    inits: inits.entries.map((e) => entryJson(e as never)),
    settings: viSettings('default').map((s) => ({ name: s.name, family: s.family, steps: s.steps, run: s.run })),
    allSettings: viSettings('all').map((s) => s.name),
    targets: viTargets.map(target),
  })
}

/** Options of {@link computeViDigest}. */
export interface ViDigestOptions {
  /** Names or prefixes of targets, settings, families or difficulties; default every cell. */
  readonly only?: readonly string[]
  /** The grid (default `default`). */
  readonly grid?: 'default' | 'all'
  /** Told each cell as it finishes, with the seconds it took. */
  readonly progress?: (key: string, ms: number) => void
  /** The fitters of the external methods (a variational Gaussian process, Bayes by Backprop): `viFitters` of `scripts/vi-fitters.ts`. */
  readonly fitters?: ViFitters
}

/**
 * Compute the digest: the cells of the chosen targets and settings, serially in this process, and the registry.
 *
 * @param options - Which cells and a progress callback.
 * @returns The digest.
 */
export function computeViDigest(options: ViDigestOptions = {}): ViDigest {
  const settings = viSettings(options.grid ?? 'default')
  const items: Record<string, ViItem> = {}
  for (const target of viTargets)
    for (const setting of settings) {
      if (!viApplies(target, setting) || !cellChosen(options.only, target, setting)) continue
      const t0 = Date.now()
      items[cellKey(target.name, setting.name)] = cellItem(
        viCell(target, setting, options.fitters === undefined ? {} : { fitters: options.fitters }),
      )
      options.progress?.(cellKey(target.name, setting.name), Date.now() - t0)
    }
  const sorted = Object.fromEntries(
    Object.keys(items)
      .sort()
      .map((k) => [k, items[k] as ViItem]),
  )
  return { format: 1, items: sorted, registry: registryDigest() }
}

/** The digest as the committed file keeps it: numbers rounded to 12 significant digits (the `bits` hash keeps the full precision). */
export function compactVi(d: ViDigest): ViDigest {
  const rounded = (v: J): J => {
    if (typeof v === 'number') return round12(v)
    if (Array.isArray(v)) return v.map(rounded)
    if (v !== null && typeof v === 'object')
      return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, rounded(x as J)]))
    return v
  }
  return {
    format: 1,
    registry: d.registry,
    items: Object.fromEntries(
      Object.entries(d.items).map(([k, it]) => [
        k,
        { kind: it.kind, exact: it.exact, num: rounded(it.num), bits: it.bits },
      ]),
    ),
  }
}

/** The text of a digest as written (sorted keys, one cell per line, so a diff of the file reads by cell). */
export function viDigestText(d: ViDigest): string {
  const items = Object.entries(d.items).map(([k, it]) => `${JSON.stringify(k)}:${canonical(it)}`)
  return `{"format":1,\n"registry":${canonical(d.registry)},\n"items":{\n${items.join(',\n')}\n}}\n`
}

/** The tolerances of the tolerant comparison. */
export interface ViTolerances {
  /** Relative, on the mean error and the sd ratios. */
  readonly number: number
  /** Absolute floor under the relative tolerance (a value at zero). */
  readonly floor: number
  /** Absolute, on the ELBO gap and the drift (nats). */
  readonly elbo: number
}

/** The tolerances: 1e-6 relative on a fitted number (the optimiser's path may differ in its last digits between machines), 1e-4 nats on a bound. */
export const defaultViTolerances: ViTolerances = { number: 1e-6, floor: 1e-9, elbo: 1e-4 }

/** One thing that moved: the cell, the field's path, and the old and new values. */
export interface ViMove {
  readonly item: string
  readonly path: string
  readonly was: string
  readonly now: string
  /** `exact` fields differ in content; `number` ones differ by more than the tolerance; `rounded` ones within it; `bits` in the last digits only. */
  readonly level: 'exact' | 'number' | 'rounded' | 'bits'
  readonly by?: number
}

/** The level two digests agree at, from the strictest. */
export type ViLevel = 'bits' | 'exact' | 'tolerant' | 'none'

/**
 * Compare a fresh digest to a baseline, cell by cell and field by field.
 *
 * @param base - The committed baseline (rounded).
 * @param now - The fresh digest, compacted the same way.
 * @param tol - The tolerances.
 * @param only - The cells compared (by the same names `--only` takes); the registry is compared when there is none.
 * @param options - `registry`: compare the registry as well as the cells (default: when `only` is not given).
 * @returns Every move, the cells compared and the level reached: `bits` (everything identical, full precision), `exact` (everything
 *   but the last digits of numbers identical), `tolerant` (numbers within tolerance, every verdict identical) or `none`.
 */
export function compareVi(
  base: ViDigest,
  now: ViDigest,
  tol: ViTolerances = defaultViTolerances,
  only?: readonly string[],
  options: { readonly registry?: boolean } = {},
): { readonly level: ViLevel; readonly moves: ViMove[]; readonly compared: number } {
  const moves: ViMove[] = []
  const targets = new Map(viTargets.map((t) => [t.name, t]))
  const settings = new Map([...viSettings('all'), ...viSettings('default')].map((s) => [s.name, s]))
  const wanted = (key: string): boolean => {
    if (only === undefined) return true
    const [target, ...rest] = key.slice('cell/'.length).split('/')
    const t = targets.get(target ?? '')
    const s = settings.get(rest.join('/'))
    return t !== undefined && s !== undefined ? cellChosen(only, t, s) : only.some((o) => key.includes(o))
  }
  const keys = [...new Set([...Object.keys(base.items), ...Object.keys(now.items)])].filter(wanted).sort()
  for (const k of keys) {
    const a = base.items[k]
    const b = now.items[k]
    if (a === undefined || b === undefined) {
      moves.push({
        item: k,
        path: '(cell)',
        was: a === undefined ? 'absent' : 'present',
        now: b === undefined ? 'absent' : 'present',
        level: 'exact',
      })
      continue
    }
    walk(a.exact, b.exact, 'exact', (path, x, y) =>
      moves.push({ item: k, path, was: short(x), now: short(y), level: 'exact' }),
    )
    walk(a.num, b.num, 'num', (path, x, y) => {
      if (typeof x === 'number' && typeof y === 'number') {
        const diff = Math.abs(x - y)
        if (Number.isNaN(x) && Number.isNaN(y)) return
        const ok = /elboGap$|drift$/.test(path)
          ? diff <= tol.elbo
          : diff <= tol.number * Math.max(Math.abs(x), Math.abs(y)) + tol.floor
        moves.push({ item: k, path, was: short(x), now: short(y), level: ok ? 'rounded' : 'number', by: diff })
      } else moves.push({ item: k, path, was: short(x), now: short(y), level: 'exact' })
    })
    if (a.bits !== b.bits && !moves.some((m) => m.item === k))
      moves.push({ item: k, path: 'bits', was: a.bits.slice(0, 12), now: b.bits.slice(0, 12), level: 'bits' })
  }
  if (options.registry ?? only === undefined)
    walk(base.registry, now.registry, 'registry', (path, x, y) =>
      moves.push({ item: 'registry', path, was: short(x), now: short(y), level: 'exact' }),
    )
  const level: ViLevel = moves.some((m) => m.level === 'exact' || m.level === 'number')
    ? 'none'
    : moves.some((m) => m.level === 'rounded')
      ? 'tolerant'
      : moves.some((m) => m.level === 'bits')
        ? 'exact'
        : 'bits'
  return { level, moves, compared: keys.length }
}

/** What a digest keeps of a cell, as the report and the gap markers read it. */
interface CellParts {
  readonly exact: {
    readonly verdict: ViCell['verdict']
    readonly reason: string | null
    readonly steps: number
    readonly status: string
    readonly quantities: number
    readonly worst: string | null
    readonly surprise?: boolean
  }
  readonly num: {
    readonly meanError?: number
    readonly sdRatioMin?: number
    readonly sdRatioMax?: number
    readonly elboGap?: number
    readonly drift?: number
  }
}

/** The members of `{ [name]: Number(x) }` for a number the digest has (it writes a non-finite one as a word), none otherwise. */
const optional = (name: string, x: number | undefined): Record<string, number> =>
  x === undefined ? {} : { [name]: Number(x) }

/**
 * The cells of a digest as the matrix reports them (the fields the report and the gap markers read; no seconds, and no sentence
 * for a measured failure, which the digest keeps as numbers only): the status page is written from these, so it needs no matrix run.
 *
 * @param digest - The committed digest.
 * @returns The cells, in the digest's order.
 * @throws Error when the digest has a cell of a target or setting the suite does not have.
 */
export function digestCells(digest: ViDigest): readonly ViCell[] {
  const settings = new Map([...viSettings('all'), ...viSettings('default')].map((s) => [s.name, s]))
  const targets = new Map(viTargets.map((t) => [t.name, t]))
  return Object.entries(digest.items).map(([key, item]) => {
    const rest = key.slice('cell/'.length)
    const slash = rest.indexOf('/')
    const target = targets.get(rest.slice(0, slash))
    const setting = settings.get(rest.slice(slash + 1))
    if (target === undefined || setting === undefined)
      throw new Error(`the digest has a cell the suite does not: ${key}`)
    const { exact, num } = item as unknown as CellParts
    return {
      target: target.name,
      difficulty: target.difficulty,
      setting: setting.name,
      family: setting.family,
      ...(setting.guide === undefined ? {} : { guide: setting.guide }),
      ...(setting.estimator === undefined ? {} : { estimator: setting.estimator }),
      ...(setting.kind === undefined ? {} : { kind: setting.kind }),
      verdict: exact.verdict,
      reason: exact.reason ?? '',
      ...optional('meanError', num.meanError),
      ...optional('sdRatioMin', num.sdRatioMin),
      ...optional('sdRatioMax', num.sdRatioMax),
      ...(exact.worst === null ? {} : { worst: exact.worst }),
      quantities: exact.quantities,
      ...optional('elboGap', num.elboGap),
      ...optional('drift', num.drift),
      steps: exact.steps,
      status: exact.status,
      seconds: 0,
      ...(exact.surprise === true ? { surprise: true } : {}),
    }
  })
}
