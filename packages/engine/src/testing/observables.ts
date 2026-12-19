// The observability suite of a domain: one test per case of its table, the completeness check against the agent index, the
// day-one exemptions that may only shrink, and the modes that write the exemptions file. Node only; not published.
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { beforeAll, describe, expect, it } from 'vitest'
import {
  completenessProblems,
  inspectObservables,
  type MetadataCounts,
  type ObservableBaseExemption,
  type ObservableCase,
  type ObservableExemption,
  type ObservableExemptions,
  type ObservableInspection,
  ruleOf,
} from '../lib/trace/index.ts'

/** A domain's observability suite: its table, what it exports, what it leaves out, and its exemptions. */
export interface ObservableSuite {
  /** The domain's folder name under `src/lib` (`optim`), which is the `domain` of its entries in the agent index. */
  readonly domain: string
  /** The domain's barrel as a namespace: every case and every `notCovered` entry must name one of its exports. */
  readonly exports: Readonly<Record<string, unknown>>
  readonly cases: readonly ObservableCase[]
  /** Indexed exports with no case, and the reason for each. */
  readonly notCovered: Readonly<Record<string, string>>
  readonly exemptions: ObservableExemptions
  /** The exemptions file, for the write modes: `new URL('./observables-optim-exemptions.ts', import.meta.url)`. */
  readonly exemptionsFile: URL
}

// What the entries of `index.json` hold, as far as the suite reads them.
interface IndexEntry {
  readonly kind: string
  readonly name: string
  readonly level: string
  readonly domain: string
}

/** The `@index algorithm` and `@index estimator` names of a domain, from the generated agent index. */
export function indexedMethods(domain: string): readonly string[] {
  const file = new URL('../../index/index.json', import.meta.url)
  const index = JSON.parse(readFileSync(file, 'utf8')) as { readonly entries: readonly IndexEntry[] }
  const names = index.entries
    .filter((e) => e.domain === domain && e.level === 'symbol' && (e.kind === 'algorithm' || e.kind === 'estimator'))
    .map((e) => e.name)
  return [...new Set(names)].sort()
}

// Why a case is exempt on day one, by rule and part; a part without an entry falls back to its rule.
const DAY_ONE: Readonly<Record<string, string>> = {
  'R1.never-emitted': 'day one: declared and never emitted (O-F06)',
  'R1.undeclared': 'day one: emitted and undeclared (O-F12)',
  'R1.schema': 'day one: the tape differs from the declaration, or there is none',
  'R10.duplicate': 'day one: a path has two events at one step (N-F01)',
  'R10.labels':
    'day one: a series recorded once per step is labelled with the steps of the objective moved by a constant (N-F01)',
  'R2.description': 'day one: a path has no description (O-F09)',
  'R2.direction': 'day one: an objective or stationarity scalar has no direction (O-F09)',
  'R2.shape': 'day one: a tensor has no declared shape (O-F09)',
  'R3.objective': 'day one: no metric carries the quantity objective (O-F02)',
  'R3.stop': 'day one: no metric carries the quantity stationarity or change (O-F02)',
  'R4.end': 'day one: the run leaves no end event on the tape (O-F04, O-F05)',
  'R4.reason': 'day one: a run that did not converge ends with no reason (O-F01)',
  R5: 'day one: observe runs with no tracer (O-F13)',
  R6: 'day one: a dear derived path is computed that nobody asked for (O-F13)',
  'R7.budget': 'day one: a run that ran out of its budget ends with no reason (O-F01)',
  'R7.failure': 'day one: the failure fixture does not end diverged or failed with a reason (O-F08)',
  'R8.method': 'day one: a plain estimator with no method and no session (O-F04)',
  'R8.described': 'day one: a derived or frame path has no description (O-F09)',
  'R8.probe': 'day one: a cheap probe does not answer',
  R11: 'day one: two runs on the same seed record different tapes',
  R12: 'day one: a state sought at a past step differs from a fresh run stopped there',
  R13: 'day one: a fork on the same options does not continue like the run',
  R14: 'day one: a fork on another seed continues like the run, though the steps are random',
}

const why = (rule: string): string => DAY_ONE[rule] ?? DAY_ONE[rule.split('.')[0] ?? rule] ?? 'day one'

const quote = (s: string): string => `'${s.replaceAll("'", "\\'")}'`

// A list as biome prints it: on one line when it fits in 120 columns after the indent, else one item per line.
function list(indent: string, head: string, items: readonly string[]): string[] {
  const flat = `${indent}${head}[${items.join(', ')}],`
  if (flat.length <= 120) return [flat]
  return [`${indent}${head}[`, ...items.map((item) => `${indent}  ${item},`), `${indent}],`]
}

/**
 * The source of an exemptions file, formatted the way biome prints it so that a regenerated file is a clean diff.
 *
 * @param domain - The domain's folder name.
 * @param exemptions - The exemptions and floors.
 * @returns The file's text.
 */
export function exemptionsSource(domain: string, exemptions: ObservableExemptions): string {
  const out: string[] = [
    '/**',
    ` * The exemptions of the observability test of ${domain}: the cases that fail a rule today, by rule and part, and the floors of the`,
    ' * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is',
    ' * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).',
    ' */',
    '',
    "import type { ObservableExemptions } from '../lib/trace/index.ts'",
    '',
    '/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */',
    'export const exemptions: ObservableExemptions = {',
  ]
  // An empty list is printed on one line, as biome prints it.
  out.push(exemptions.rules.length === 0 ? '  rules: [],' : '  rules: [')
  for (const group of exemptions.rules) {
    out.push('    {', `      rule: ${quote(group.rule)},`, `      why: ${quote(group.why)},`)
    out.push(...list('      ', 'cases: ', group.cases.map(quote)), '    },')
  }
  if (exemptions.rules.length > 0) out.push('  ],')
  if ((exemptions.bases ?? []).length > 0) {
    out.push('  bases: [')
    for (const group of exemptions.bases ?? [])
      out.push(
        '    {',
        `      rule: ${quote(group.rule)},`,
        `      base: ${quote(group.base)},`,
        `      why: ${quote(group.why)},`,
        '    },',
      )
    out.push('  ],')
  }
  out.push('  floors: [')
  for (const [id, ...counts] of exemptions.floors) out.push(`    [${quote(id)}, ${counts.join(', ')}],`)
  out.push('  ],', '}', '')
  return out.join('\n')
}

const countsOf = (m: MetadataCounts | undefined): readonly [number, number, number, number] =>
  m === undefined ? [0, 0, 0, 0] : [m.directions, m.units, m.shapes, m.payloads]

// The exemptions after a run: `day-one` exempts every problem found; `shrink` keeps what still fails and raises the floors.
function rewritten(
  mode: 'day-one' | 'shrink',
  cases: readonly ObservableCase[],
  inspected: ReadonlyMap<string, ObservableInspection>,
  before: ObservableExemptions,
): ObservableExemptions {
  const failing = new Map<string, string[]>()
  for (const c of cases)
    for (const rule of new Set((inspected.get(c.id)?.problems ?? []).map(ruleOf))) {
      failing.set(rule, [...(failing.get(rule) ?? []), c.id])
    }
  const baseOf = new Map(cases.map((c) => [c.id, c.base]))
  // A base with two or more cases failing a rule is exempt as one entry, and its cases are not listed under the rule.
  const collapsed = (ids: readonly string[]): string[] =>
    [...new Set(ids.map((id) => baseOf.get(id)))].filter(
      (base): base is string => base !== undefined && ids.filter((id) => baseOf.get(id) === base).length > 1,
    )
  const bases: ObservableBaseExemption[] =
    mode === 'day-one'
      ? [...failing.entries()]
          .sort(([a], [b]) => a.localeCompare(b))
          .flatMap(([rule, ids]) => collapsed(ids).map((base) => ({ rule, base, why: why(rule) })))
      : (before.bases ?? []).filter((g) => (failing.get(g.rule) ?? []).some((id) => baseOf.get(id) === g.base))
  const covered = (rule: string, id: string): boolean => bases.some((g) => g.rule === rule && g.base === baseOf.get(id))
  const rules: ObservableExemption[] =
    mode === 'day-one'
      ? [...failing.entries()]
          .sort(([a], [b]) => a.localeCompare(b))
          .map(([rule, ids]) => ({ rule, why: why(rule), cases: ids.filter((id) => !covered(rule, id)) }))
          .filter((g) => g.cases.length > 0)
      : before.rules
          .map((g) => ({ ...g, cases: g.cases.filter((id) => failing.get(g.rule)?.includes(id) === true) }))
          .filter((g) => g.cases.length > 0)
  const floors = cases.map((c) => [c.id, ...countsOf(inspected.get(c.id)?.metadata)] as const)
  return bases.length > 0 ? { rules, bases, floors } : { rules, floors }
}

/**
 * Register the tests of a domain's observability table: one per case (it conforms, or each of its problems is exempt, and
 * nothing exempt now passes), the completeness check against the agent index and the check that the exemptions name real
 * cases. With `OMAI_OBSERVABLES=day-one` the run writes the exemptions file with every problem found and the floors; with
 * `OMAI_OBSERVABLES=shrink` it writes it again with only what still fails and the floors raised; the checks then run
 * against what was written.
 *
 * @param suite - The domain's table and exemptions.
 */
export function observableSuite(suite: ObservableSuite): void {
  const { domain, cases, notCovered } = suite
  describe(`observables of ${domain}`, () => {
    let active = suite.exemptions
    const inspected = new Map<string, ObservableInspection>()
    beforeAll(() => {
      const floorOf = (id: string): MetadataCounts | undefined => {
        const floor = active.floors.find(([f]) => f === id)
        return floor === undefined
          ? undefined
          : { directions: floor[1], units: floor[2], shapes: floor[3], payloads: floor[4] }
      }
      for (const c of cases) inspected.set(c.id, inspectObservables(c, floorOf(c.id)))
      const mode = process.env['OMAI_OBSERVABLES']
      if (mode === 'day-one' || mode === 'shrink') {
        const crashed = cases.filter((c) => inspected.get(c.id)?.problems.some((p) => ruleOf(p).startsWith('R0')))
        if (crashed.length > 0)
          throw new Error(`fix these cases first, they do not run: ${crashed.map((c) => c.id).join(', ')}`)
        active = rewritten(mode, cases, inspected, suite.exemptions)
        writeFileSync(fileURLToPath(suite.exemptionsFile), exemptionsSource(domain, active))
      }
      // Every case of the domain runs here once; the CI runners are several times slower than a laptop.
    }, 180_000)

    for (const c of cases) {
      it(c.id, () => {
        const found = inspected.get(c.id) as ObservableInspection
        const exempt = new Set(active.rules.filter((g) => g.cases.includes(c.id)).map((g) => g.rule))
        // A base's exemption covers its cases that fail the rule; one of them passing is no news (the base test below
        // says when none fails any more).
        const byBase = new Set((active.bases ?? []).filter((g) => g.base === c.base).map((g) => g.rule))
        const failing = new Set(found.problems.map(ruleOf))
        const unexpected = found.problems.filter((p) => !exempt.has(ruleOf(p)) && !byBase.has(ruleOf(p)))
        const stale = [...exempt].filter((rule) => !failing.has(rule))
        const floor = active.floors.find(([id]) => id === c.id)
        const now = countsOf(found.metadata)
        const raised = floor !== undefined && now.some((n, i) => n > (floor[i + 1] as number))
        expect({
          unexpected,
          'now passes (remove the exemption)': stale,
          'metadata gained (raise the floor: OMAI_OBSERVABLES=shrink)': raised ? now : [],
          'no floor (OMAI_OBSERVABLES=shrink)': floor === undefined ? [c.id] : [],
        }).toEqual({
          unexpected: [],
          'now passes (remove the exemption)': [],
          'metadata gained (raise the floor: OMAI_OBSERVABLES=shrink)': [],
          'no floor (OMAI_OBSERVABLES=shrink)': [],
        })
      })
    }

    it('every indexed algorithm and estimator has a case or a reason, and every case names a real export (R9)', () => {
      expect(completenessProblems(indexedMethods(domain), cases, notCovered, suite.exports)).toEqual([])
    })

    it('the exemptions name cases and rules that exist', () => {
      const ids = new Set(cases.map((c) => c.id))
      const rules = new Set(['R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'R10', 'R11', 'R12', 'R13', 'R14'])
      const bases = new Set(cases.flatMap((c) => (c.base === undefined ? [] : [c.base])))
      const problems = [
        ...(active.bases ?? []).flatMap((g) => [
          ...(rules.has(g.rule.split('.')[0] ?? '') ? [] : [`unknown rule ${g.rule}`]),
          ...(bases.has(g.base) ? [] : [`${g.rule} exempts the base ${g.base}, which no case is built on`]),
        ]),
        ...active.rules.flatMap((g) => [
          ...(rules.has(g.rule.split('.')[0] ?? '') ? [] : [`unknown rule ${g.rule}`]),
          ...g.cases.filter((id) => !ids.has(id)).map((id) => `${g.rule} exempts ${id}, which is not a case`),
        ]),
        ...active.floors.filter(([id]) => !ids.has(id)).map(([id]) => `a floor for ${id}, which is not a case`),
      ]
      expect(problems).toEqual([])
    })

    it('every exemption of a base still explains a case of it that fails the rule', () => {
      const stale = (active.bases ?? []).filter(
        (g) =>
          !cases.some(
            (c) => c.base === g.base && (inspected.get(c.id)?.problems ?? []).some((p) => ruleOf(p) === g.rule),
          ),
      )
      expect(stale.map((g) => `${g.rule} of ${g.base} (remove the exemption)`)).toEqual([])
    })
  })
}
