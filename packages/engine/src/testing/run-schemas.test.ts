// The schemas a run writes, for every case of the observability tables: the `channels` of each run event on the tape of
// the case's first steps, and the contract of its session. A digest per case is kept in `run-schemas.digest.json`, so a
// change to how a method declares what it reports (a channel table, a schema, a contract) cannot move the header of
// its tape unseen. OMAI_RUN_SCHEMAS=write rewrites the digests; OMAI_RUN_SCHEMAS_DUMP=<dir> writes the full JSON of each
// domain there, for a diff. Node only; not published.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { key as makeKey } from '../lib/random/index.ts'
import {
  type Algorithm,
  type Config,
  type Method,
  type ObservableCase,
  observablePolicy,
  type Run,
  recorder,
  runAlgorithm,
  session,
  type TraceEvent,
} from '../lib/trace/index.ts'

const here = fileURLToPath(new URL('.', import.meta.url))
const digestFile = new URL('./run-schemas.digest.json', import.meta.url)
const mode = process.env['OMAI_RUN_SCHEMAS']
const dump = process.env['OMAI_RUN_SCHEMAS_DUMP']
// A comma-separated list of domains to run alone, while working on them.
const only = process.env['OMAI_RUN_SCHEMAS_ONLY']?.split(',')

const domains = readdirSync(here)
  .filter((f) => f.startsWith('observables-') && f.endsWith('-cases.ts'))
  .map((f) => f.slice('observables-'.length, -'-cases.ts'.length))
  .filter((d) => only === undefined || only.includes(d))
  .sort()

interface Session {
  run(): Run
  readonly contract: Readonly<Record<string, unknown>>
}

// The data of a value, without its functions.
const plain = (value: unknown): string =>
  JSON.stringify(value, (_k, v: unknown) => (typeof v === 'function' ? undefined : v))

// The run events of a case's first steps, with every channel on, and the contract of its session if it has one.
function written(c: ObservableCase): { readonly runs: readonly string[]; readonly contract?: string } {
  const steps = Math.min(c.steps, 3)
  const subject = c.subject
  const runsOf = (events: readonly TraceEvent[]): string[] =>
    events.flatMap((e) => (e.type === 'run' ? [`${e.name}: ${plain(e.channels ?? null)}`] : []))
  switch (subject.type) {
    case 'algorithm': {
      const rec = recorder()
      runAlgorithm(subject.make() as Algorithm<unknown>, {
        maxSteps: steps,
        seed: 0,
        tracer: rec,
        policy: observablePolicy,
      })
      return { runs: runsOf(rec.run().events) }
    }
    case 'method': {
      const method = subject.make() as Method<unknown, Config, string>
      const options = {
        ...(subject.config === undefined ? {} : { config: subject.config }),
        logs: 'all' as const,
        mode: 'eager' as const,
        steps,
        seed: 0,
        past: false,
      }
      const s = session(method, options) as unknown as Session
      return { runs: runsOf(s.run().events), contract: plain(s.contract) }
    }
    case 'estimator': {
      const estimator = subject.make()
      const options = { logs: 'all' as const, mode: 'eager' as const, steps, past: false, key: makeKey(0) }
      const s = estimator.session?.(subject.data, options) as unknown as
        | (Session & { readonly method: Method<unknown, Config, string> })
        | undefined
      if (s !== undefined && s.method.oneCall !== true)
        return { runs: runsOf(s.run().events), contract: plain(s.contract) }
      // A fit of one call: the runs are those of the fit's own tape, which its session's one step holds.
      const fitted = estimator.fit(subject.data, { logs: 'all', inner: observablePolicy, key: makeKey(0) })
      return { runs: runsOf((fitted as { readonly run?: Run }).run?.events ?? []) }
    }
    case 'call': {
      const rec = recorder()
      subject.call(rec, observablePolicy)
      return { runs: runsOf(rec.run().events) }
    }
  }
}

// FNV-1a over the text, 52 bits, as hex: enough to tell two schemas apart.
function digest(text: string): string {
  let h = 0xcbf29ce484222325n
  for (let i = 0; i < text.length; i++) {
    h ^= BigInt(text.charCodeAt(i))
    h = (h * 0x100000001b3n) & 0xffffffffffffffffn
  }
  return h.toString(16).padStart(16, '0')
}

const kept = (): Record<string, Record<string, string>> => {
  try {
    return JSON.parse(readFileSync(digestFile, 'utf8')) as Record<string, Record<string, string>>
  } catch {
    return {}
  }
}

const found: Record<string, Record<string, string>> = {}

describe('the schemas a run writes', () => {
  const before = kept()
  for (const domain of domains)
    it(domain, async () => {
      const module = (await import(`./observables-${domain}-cases.ts`)) as { readonly cases: readonly ObservableCase[] }
      const full: Record<string, unknown> = {}
      const digests: Record<string, string> = {}
      for (const c of module.cases) {
        let entry: { readonly runs: readonly string[]; readonly contract?: string } | { readonly threw: string }
        try {
          entry = written(c)
        } catch (e) {
          entry = { threw: e instanceof Error ? e.message : String(e) }
        }
        full[c.id] = entry
        digests[c.id] = digest(JSON.stringify('runs' in entry ? entry.runs : entry))
      }
      found[domain] = digests
      if (dump !== undefined) {
        mkdirSync(dump, { recursive: true })
        writeFileSync(`${dump}/${domain}.json`, `${JSON.stringify(full, null, 1)}\n`)
      }
      if (mode === 'write') return
      expect(digests).toEqual(before[domain] ?? {})
    }, 600_000)
  it.runIf(mode === 'write')('writes the digests', () => {
    // Domains not run this time keep their digests.
    const all = { ...before, ...found }
    const sorted = Object.fromEntries(
      Object.keys(all)
        .sort()
        .map((d) => [d, all[d]]),
    )
    writeFileSync(digestFile, `${JSON.stringify(sorted, null, 2)}\n`)
  })
})
