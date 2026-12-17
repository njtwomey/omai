/**
 * The conformance of a method with typed channels (`lib/trace/observable-method.ts`), one row per method bound to a
 * small model: the channels are the paths the method declares, nothing beside the defaults is recorded until it is
 * switched on, and everything switched on is given back with its type without changing the run.
 */

import { describe, expect, it } from 'vitest'
import { key } from '../lib/random/index.ts'
import type { SpaceValue } from '../lib/space/index.ts'
import {
  type Config,
  type Method,
  matchesPath,
  type ObservableMethod,
  type Run,
  resolve,
  type Session,
  type Subscription,
  session,
} from '../lib/trace/index.ts'

/** One method to check. */
export interface MethodRow {
  readonly name: string
  /** The method, bound to its model. */
  readonly make: () => unknown
  readonly config?: Readonly<Record<string, SpaceValue>>
  /** The most steps a run takes (default 2000, and a run usually ends before). */
  readonly steps?: number
  /** Channels this configuration never writes, beyond those marked `when`. */
  readonly never?: readonly string[]
}

type Made = ObservableMethod<Method<unknown, Config, string>, Record<string, unknown>>

/** The paths a run holds values on, the run's own and no nested one's. */
function written(run: Run): readonly string[] {
  const root = run.events.find((e) => e.type === 'run')?.runId
  const names = new Set<string>()
  for (const e of run.events) {
    if (e.type !== 'metric' && e.type !== 'tensor' && e.type !== 'message') continue
    if (e.runId === root) names.add(e.type === 'message' ? e.kind : e.name)
  }
  return [...names].sort()
}

/** What the defaults of a session subscribe to. */
function subscribed(s: Session<unknown, Config, string>): readonly string[] {
  const { defaults } = s.method
  const kept: Subscription | undefined = typeof defaults === 'function' ? defaults(s.contract) : defaults
  if (kept === undefined || kept === 'off') return []
  return resolve(s.contract, kept).logs.map((l) => l.path)
}

/**
 * Hold every row to the channels it lists.
 *
 * @param rows - One per method.
 */
export function describeMethodChannels(rows: readonly MethodRow[]): void {
  describe.each(rows.map((row) => [row.name, row] as const))('the channels of %s', (_name, row) => {
    const open = (method: Made): Session<unknown, Config, string> =>
      session(method, {
        ...(row.config === undefined ? {} : { config: row.config as Config }),
        steps: row.steps ?? 2000,
        seed: 3,
        mode: 'eager',
      })
    const method = row.make() as Made
    const catalogue = Object.values(method.channels.fit)
    const names = catalogue.map((c) => c.name)

    it('are the paths the method declares', () => {
      const { contract } = session(method, {
        ...(row.config === undefined ? {} : { config: row.config as Config }),
        seed: 3,
        mode: 'live',
      })
      const declared = Object.entries(contract)
        .filter(([, source]) => source.kind === 'scalar' || source.kind === 'tensor' || source.kind === 'message')
        .map(([path]) => path)
      expect(declared.filter((path) => !names.includes(path))).toEqual([])
      const always = catalogue.filter((c) => c.when === undefined).map((c) => c.name)
      expect(always.filter((name) => !declared.includes(name))).toEqual([])
      expect(Object.keys(method.channels.predict)).toEqual([])
    })

    it('record nothing beside the defaults until switched on', () => {
      const plain = open(method)
      const none = open(method.withObservables({ fit: {} }) as unknown as Made)
      const kept = subscribed(plain)
      expect(written(plain.run()).filter((path) => !kept.includes(path))).toEqual([])
      expect(written(none.run())).toEqual(written(plain.run()))
      expect(() => method.withObservables({ fit: { 'no/such': true } as never })).toThrow(/no channel/)
    })

    it('are all given back when switched on, and leave the run as it was', () => {
      const plain = open(method)
      const on = method.withObservables({ fit: 'all' }) as unknown as Made
      const s = open(on)
      expect([s.status, s.t]).toEqual([plain.status, plain.t])
      // As the algorithm saves it: a state may hold closures, which compare by reference.
      const saved = (state: unknown): unknown => method.make(plain.config, key(3)).serialise?.(state) ?? state
      expect(saved(s.state)).toEqual(saved(plain.state))
      const observed = (on.observed as (run: Run) => Readonly<Record<string, unknown>>)(s.run())
      const paths = written(s.run())
      // A channel with a name ending in `*` stands for every path under it.
      const onTape = (name: string): boolean => paths.some((path) => matchesPath(name, path))
      const missing = catalogue.filter(
        (c) => c.when === undefined && !onTape(c.name) && !(row.never ?? []).includes(c.name),
      )
      expect(missing.map((c) => c.name)).toEqual([])
      // Reading checks every value against the declared type.
      for (const name of names.filter(onTape)) expect(observed[name], name).toBeDefined()
      const listed = (path: string): boolean => names.some((name) => matchesPath(name, path))
      expect(paths.filter((p) => !listed(p) && !subscribed(plain).includes(p))).toEqual([])
    })
  })
}
