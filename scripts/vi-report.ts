/**
 * The VI status report: what the variational suite measures, from the code, so the page cannot go stale. It writes
 * `docs/probprog/vi-status.md`: the registry (the estimators, guides and initialisations and what each declares), the targets by
 * difficulty, the settings, the matrix of the default grid (the verdict of every cell, as tables by difficulty and setting family)
 * and the gaps with the cells each claims (`viGapsRefusing`). The registry, the targets and the settings are read from the code;
 * the matrix is read from the committed digest `docs/probprog/vi-digest.json`, which `make vi-digest-check` keeps equal to what the
 * code measures, so the report takes seconds; `--live` runs the whole matrix instead (several minutes, niced) and so measures
 * what the digest only records.
 *
 *   make vi-report                 write docs/probprog/vi-status.md
 *   make vi-report-check           fail (exit 1) when the status file is out of date, or a wrong or diverged cell is claimed by no gap
 *   make vi-report ARGS="--live"   measure the matrix again instead of reading the digest
 *   make vi-report ARGS="--digest .cache/vi-digest/digest.json"   read the matrix from another digest (a fresh `make vi-digest`, not yet accepted)
 *
 * The report holds counts and tables only, no clocks and no random source, so two runs of the same code give the same text.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { optimisers, schedules } from '../packages/engine/src/lib/optim/index.ts'
import {
  estimators,
  guides,
  inits,
  methods,
  unclaimedFailures,
  type ViCell,
  type ViFamily,
  type ViVerdict,
  viApplies,
  viDifficulties,
  viGapsRefusing,
  viMatrix,
  viSettings,
  viTargets,
  viVerdicts,
} from '../packages/engine/src/lib/probprog/variational/index.ts'
import { digestCells, type ViDigest } from './vi-digest-core.ts'
import { viFitters } from './vi-fitters.ts'

const ROOT = join(import.meta.dirname, '..')
const STATUS = join(ROOT, 'docs/probprog/vi-status.md')
const DIGEST = join(ROOT, 'docs/probprog/vi-digest.json')
const live = process.argv.includes('--live')
const digestOption = process.argv.indexOf('--digest')
const digestPath = digestOption >= 0 ? join(ROOT, process.argv[digestOption + 1] ?? '') : DIGEST

/** A markdown table from a header and rows. */
function table(header: readonly string[], rows: readonly (readonly (string | number)[])[]): string {
  const line = (cells: readonly (string | number)[]): string =>
    `| ${cells.map((c) => String(c).replaceAll('|', '\\|')).join(' | ')} |`
  return [line(header), line(header.map(() => '---')), ...rows.map(line)].join('\n')
}

const CODE: Readonly<Record<ViVerdict, string>> = {
  agrees: 'a',
  'differs as declared': 'd',
  refused: 'r',
  diverged: 'x',
  unconverged: 'u',
  wrong: 'w',
}

/** The counts of a set of cells as `3a 1d 2w` (a agrees, d differs as declared, r refused, x diverged, u unconverged, w wrong). */
function counts(cells: readonly ViCell[]): string {
  if (cells.length === 0) return '-'
  return viVerdicts
    .map((v) => [v, cells.filter((c) => c.verdict === v).length] as const)
    .filter(([, n]) => n > 0)
    .map(([v, n]) => `${n}${CODE[v]}`)
    .join(' ')
}

const count = <T>(xs: readonly T[], f: (x: T) => boolean): number => xs.filter(f).length

function registrySection(): string {
  const kinds = Object.keys(methods.variationalKinds)
  return [
    `The registry (\`probprog/variational/registry\`) holds **${estimators.entries.length}** estimators of the bound, **${guides.entries.length}** guide families and **${inits.entries.length}** initialisations; the methods read them. The optimiser table has ${optimisers.names.length} optimisers and the schedule table ${schedules.names.length} schedules; ${kinds.length} method kinds are variational (\`variationalKinds\`).`,
    '',
    table(
      ['table', 'entry', 'bound', 'discrete', 'reparameterised', 'note'],
      [
        ...estimators.entries.map((e) => [
          'estimator',
          e.name,
          typeof e.bound === 'function' ? 'depends on the knobs' : e.bound,
          e.discrete,
          e.reparameterised ? 'needs' : '-',
          e.note === undefined ? '' : (e.note.split('.')[0] ?? ''),
        ]),
        ...guides.entries.map((g) => [
          'guide',
          g.name,
          g.bound,
          g.discrete,
          g.reparameterised ? 'yes' : 'no',
          g.note === undefined ? '' : (g.note.split('.')[0] ?? ''),
        ]),
        ...inits.entries.map((i) => [
          'init',
          i.name,
          '-',
          '-',
          '-',
          i.note === undefined ? '' : (i.note.split('.')[0] ?? ''),
        ]),
      ],
    ),
  ].join('\n')
}

function targetSection(): string {
  const byDifficulty = viDifficulties.map((d) => {
    const ts = viTargets.filter((t) => t.difficulty === d)
    return [d, ts.length, ts.map((t) => `\`${t.name}\``).join(', ')]
  })
  const kinds = (k: string): number => count(viTargets, (t) => t.reference.kind === k)
  return [
    `**${viTargets.length}** targets in ${viDifficulties.length} difficulties. References: ${kinds('exact')} exact closed forms, ${kinds('quadrature')} quadratures, ${kinds('analytic')} analytic marginals, ${kinds('reference')} stored runs of a sampler. None is a variational fit.`,
    '',
    table(['difficulty', 'targets', 'names'], byDifficulty),
    '',
    table(
      ['target', 'difficulty', 'dim', 'reference', 'tolerance', 'declared differences'],
      viTargets.map((t) => [
        `\`${t.name}\``,
        t.difficulty,
        t.dimension,
        t.reference.kind,
        t.tolerance.tier,
        t.expect.length === 0 ? '-' : t.expect.length,
      ]),
    ),
  ].join('\n')
}

function settingSection(): string {
  const settings = viSettings('default')
  const all = viSettings('all')
  const family = (f: ViFamily): number => count(settings, (s) => s.family === f)
  const families = [...new Set(settings.map((s) => s.family))]
  return [
    `The default grid has **${settings.length}** settings and the \`all\` grid **${all.length}** (every pair of an automatic guide and an estimator, and the method kinds). Both are read from the registry by rules (\`viSettings\`), never listed by hand. By family: ${families.map((f) => `${f} ${family(f)}`).join(', ')}.`,
    '',
    table(
      ['setting', 'family', 'steps', 'what'],
      settings.map((s) => [`\`${s.name}\``, s.family, s.steps, s.summary]),
    ),
  ].join('\n')
}

function matrixSection(cells: readonly ViCell[]): string {
  const families = [...new Set(viSettings('default').map((s) => s.family))]
  const total = (v: ViVerdict): number => count(cells, (c) => c.verdict === v)
  // The cells the suite has now: a digest taken before a setting or a target was added lacks its cells, and the page says so.
  const expected = viTargets.reduce((n, t) => n + count(viSettings('default'), (s) => viApplies(t, s)), 0)
  const have = new Set(cells.map((c) => `${c.target}/${c.setting}`))
  const missing = viTargets
    .flatMap((t) =>
      viSettings('default')
        .filter((s) => viApplies(t, s))
        .map((s) => `${t.name}/${s.name}`),
    )
    .filter((k) => !have.has(k)).length
  const lines: string[] = [
    `**${cells.length}** cells (${new Set(cells.map((c) => c.target)).size} targets by ${new Set(cells.map((c) => c.setting)).size} settings), budgets small and fixed, seeds fixed. ${viVerdicts.map((v) => `${total(v)} ${v}`).join(', ')}. ${count(cells, (c) => c.surprise === true)} cells agree with the reference although a declared difference covers their setting.${missing === 0 ? '' : ` The suite now has ${expected} cells in the default grid: the digest this page is read from lacks ${missing} of them (a setting or a target added after it was accepted), which \`make vi-digest-check\` lists as new.`}`,
    '',
    'Each entry is the count of cells with a verdict: `a` agrees, `d` differs as declared, `r` refused, `x` diverged, `u` unconverged, `w` wrong.',
    '',
    '### By difficulty and setting family',
    '',
    table(
      ['difficulty', ...families, 'all'],
      viDifficulties.map((d) => {
        const row = cells.filter((c) => c.difficulty === d)
        return [d, ...families.map((f) => counts(row.filter((c) => c.family === f))), counts(row)]
      }),
    ),
    '',
    '### By setting',
    '',
    table(
      ['setting', 'family', 'agrees', 'differs as declared', 'refused', 'diverged', 'unconverged', 'wrong'],
      viSettings('default').map((s) => {
        const row = cells.filter((c) => c.setting === s.name)
        return [`\`${s.name}\``, s.family, ...viVerdicts.map((v) => count(row, (c) => c.verdict === v))]
      }),
    ),
  ]
  for (const d of viDifficulties) {
    const targets = viTargets.filter((t) => t.difficulty === d)
    lines.push(
      '',
      `### ${d}`,
      '',
      table(
        ['target', ...families, 'all'],
        targets.map((t) => {
          const row = cells.filter((c) => c.target === t.name)
          return [`\`${t.name}\``, ...families.map((f) => counts(row.filter((c) => c.family === f))), counts(row)]
        }),
      ),
    )
  }
  return lines.join('\n')
}

function gapSection(cells: readonly ViCell[]): string {
  const gaps = viGapsRefusing(cells)
  const orphans = unclaimedFailures(cells)
  const failing = count(cells, (c) => c.verdict === 'wrong' || c.verdict === 'diverged')
  const unconverged = count(cells, (c) => c.verdict === 'unconverged')
  const status = (s: string): number => count(gaps, (g) => g.status === s)
  const audit = gaps.filter((g) => g.audit !== undefined)
  const auditStatus = (s: string): number => count(audit, (g) => g.status === s)
  return [
    `Of the ${audit.length} gaps of the audit ${auditStatus('closed')} are closed, ${auditStatus('partly')} partly, ${auditStatus('investigating')} being investigated, ${auditStatus('queued')} queued and ${auditStatus('open')} open; with the ${gaps.length - audit.length} found since, ${status('closed')} of ${gaps.length} are closed, ${status('partly')} partly, ${status('investigating')} being investigated, ${status('queued')} queued and ${status('open')} open.`,
    '',
    `${failing} cells are \`wrong\` or \`diverged\`; ${orphans.length === 0 ? 'every one is claimed by at least one gap' : `**not claimed by any gap:** ${orphans.join(', ')}`}. ${unconverged} more are \`unconverged\` (the run says it did not settle), and a gap claims them where it applies. A gap claims the cells its markers match (\`vi-gaps.ts\`); a cell may be claimed by more than one.`,
    '',
    table(
      ['gap', 'audit', 'kind', 'status', 'size', 'cells'],
      gaps.map((g) => [
        `${g.id}: ${g.title}`,
        g.audit ?? '-',
        g.kind,
        g.status,
        g.size,
        g.claims.length === 0 ? '-' : g.claims.length,
      ]),
    ),
    '',
    '### The cells each gap claims',
    '',
    ...gaps
      .filter((g) => g.claims.length > 0)
      .flatMap((g) => [
        `**${g.id}** (${g.claims.length}): ${g.claims.slice(0, 12).join('; ')}${g.claims.length > 12 ? `; and ${g.claims.length - 12} more` : ''}`,
        '',
      ]),
  ].join('\n')
}

function report(): { readonly text: string; readonly orphans: readonly string[] } {
  const cells = live
    ? viMatrix({ fitters: viFitters })
    : digestCells(JSON.parse(readFileSync(digestPath, 'utf8')) as ViDigest)
  const text = [
    '# VI status',
    '',
    'Generated by `make vi-report` from the code (`scripts/vi-report.ts`): the registry of estimators, guides and initialisations, the targets of the',
    'suite, the settings read from the registry, the matrix of the default grid and the gaps with the cells each claims. Do not edit by hand;',
    '`make vi-report-check` fails when this file is out of date. The plan is in [`svi.md`](svi.md), the audit it starts from in [`svi-audit.md`](svi-audit.md),',
    'the numbers a change must not move in [`vi-digest.json`](vi-digest.json) (`make vi-digest-check`).',
    '',
    '## Registry',
    '',
    registrySection(),
    '',
    '## Targets',
    '',
    targetSection(),
    '',
    '## Settings',
    '',
    settingSection(),
    '',
    '## The matrix',
    '',
    matrixSection(cells),
    '',
    '## Gaps',
    '',
    gapSection(cells),
    '',
  ].join('\n')
  return { text, orphans: unclaimedFailures(cells) }
}

const { text, orphans } = report()
if (process.argv.includes('--check')) {
  const current = existsSync(STATUS) ? readFileSync(STATUS, 'utf8') : ''
  const stale = current !== text
  for (const o of orphans) process.stdout.write(`vi-report-check: no gap claims the failing cell ${o}\n`)
  if (stale) process.stdout.write('vi-report-check: docs/probprog/vi-status.md is out of date (run `make vi-report`)\n')
  if (stale || orphans.length > 0) process.exit(1)
  process.stdout.write(
    'vi-report-check: docs/probprog/vi-status.md is current and every wrong or diverged cell is claimed by a gap\n',
  )
} else {
  writeFileSync(STATUS, text)
  for (const o of orphans) process.stdout.write(`vi-report: no gap claims the failing cell ${o}\n`)
  process.stdout.write(`vi-report: wrote ${STATUS}\n`)
  if (orphans.length > 0) process.exit(1)
}
