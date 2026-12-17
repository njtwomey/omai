/**
 * The checks every plain algorithm with a channel table is held to, one row per algorithm. Its run writes exactly the
 * names of the table, in both directions, and its schema declares the same ones. Every channel reads back with its type.
 * With nothing chosen nothing is recorded or observed, and a caller's tape holds what it held without the table. A row
 * whose algorithm writes some names only on other inputs or configurations gives those runs too: the names are then held
 * to all the runs together. A name its run event does not list is given by the row, and no other.
 */

import { describe, expect, it } from 'vitest'
import { OmaiError } from '../lib/base/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  observedRun,
  policies,
  type Recorder,
  type Run,
  recorder,
  runAlgorithm,
  stateToJson,
} from '../lib/trace/index.ts'

/**
 * An algorithm that reports once at its end (`conclude`), as a session runs it: `runAlgorithm` alone does not call that,
 * so here the step that ends the run does.
 */
const concluded = <S, K extends string>(make: () => Algorithm<S, K>): (() => Algorithm<S, K>) => {
  return () => {
    const algorithm = make()
    const { conclude, done } = algorithm
    if (conclude === undefined || done === undefined) return algorithm
    return {
      ...algorithm,
      step: (state, ctx) => {
        const next = algorithm.step(state, ctx)
        if (done(next, ctx.t + 1) !== undefined) conclude(next, ctx)
        return next
      },
    }
  }
}

/** One algorithm to check. */
export interface AlgorithmChannelsRow {
  readonly name: string
  readonly make: () => Algorithm<unknown>
  readonly table: ChannelTable<Record<string, unknown>>
  readonly names: readonly string[]
  /** The most steps a run takes; the runs must write every channel within them. */
  readonly maxSteps: number
  /** The algorithm on other inputs, which write the names the first run does not. */
  readonly also: readonly (() => Algorithm<unknown>)[]
  /** Names it writes that its run event does not list: they are declared by the contract of its method alone. */
  readonly unlisted: readonly string[]
}

/**
 * A row. The compiler holds the table to the names the algorithm declares.
 *
 * @param make - A fresh algorithm on a small input on which it writes its channels.
 * @param table - Its channels.
 * @param maxSteps - The step budget.
 * @param also - The algorithm on other inputs, for the channels the first does not write.
 * @param unlisted - The names its run event does not list.
 * @returns The row.
 */
export function algorithmRow<S, V>(
  make: () => Algorithm<S, keyof V & string>,
  table: ChannelTable<V>,
  maxSteps: number,
  also: readonly (() => Algorithm<unknown, keyof V & string>)[] = [],
  unlisted: readonly string[] = [],
): AlgorithmChannelsRow {
  return {
    name: make().name,
    make: concluded(make) as unknown as () => Algorithm<unknown>,
    table: table as unknown as ChannelTable<Record<string, unknown>>,
    names: Object.keys(table).sort(),
    maxSteps,
    also: also.map(concluded) as unknown as readonly (() => Algorithm<unknown>)[],
    unlisted,
  }
}

/** The names a run holds values under, its own and no nested run's. */
function written(run: Run): string[] {
  const root = run.events.find((e) => e.type === 'run')?.runId
  const names = run.events.flatMap((e) => {
    if ((e.type !== 'metric' && e.type !== 'tensor' && e.type !== 'message') || e.runId !== root) return []
    return [e.type === 'message' ? e.kind : e.name]
  })
  return [...new Set(names)].sort()
}

/**
 * A value with its class instances as plain objects and its functions by no identity: two runs make their own closures.
 */
const fields = (x: unknown): unknown => {
  if (typeof x === 'function') return 'a function'
  if (x === null || typeof x !== 'object' || ArrayBuffer.isView(x)) return x
  if (Array.isArray(x)) return x.map(fields)
  if (x instanceof Map || x instanceof Set) return [...x].map(fields)
  return Object.fromEntries(Object.entries(x).map(([k, v]) => [k, fields(v)]))
}

/**
 * A state as data, for comparing two runs: as the algorithm saves it when it does (a queue is not plain data). A state
 * that holds class instances and is saved by nothing is compared field by field.
 */
const saved = (algorithm: Algorithm<unknown>, state: unknown): unknown => {
  if (algorithm.serialise !== undefined) return algorithm.serialise(state)
  try {
    return stateToJson(state)
  } catch (error) {
    if (error instanceof OmaiError) return fields(state)
    throw error
  }
}

/**
 * Hold every row to the channels its table lists.
 *
 * @param rows - One per algorithm.
 */
export function describeAlgorithmChannels(rows: readonly AlgorithmChannelsRow[]): void {
  describe.each(rows.map((row) => [row.name, row] as const))('the channels of %s', (_name, row) => {
    const { table, names, maxSteps, make, also, unlisted } = row
    /** A written path as the table names it: a name ending in `*` stands for every path under it. */
    const named = (path: string): string =>
      names.find((n) => n.endsWith('*') && path.startsWith(n.slice(0, -1))) ?? path
    /** The tape of a run without the table. */
    const bare = (policy = policies.debug, of = make): Recorder => {
      const tape = recorder()
      runAlgorithm(of(), { maxSteps, tracer: tape, policy })
      return tape
    }

    it('are what a run writes, no more and no fewer, and what its schema declares', () => {
      const paths = [make, ...also].flatMap((of) => written(bare(policies.debug, of).run())).map(named)
      expect({
        'never written': names.filter((n) => !paths.includes(n)),
        'written and not in the table': [...new Set(paths.filter((p) => !names.includes(p)))],
      }).toEqual({ 'never written': [], 'written and not in the table': [] })
      const declared = [make, ...also].flatMap((of) => {
        const { schema } = of()
        return [schema?.metrics, schema?.tensors, schema?.messages].flatMap((part) => Object.keys(part ?? {}))
      })
      expect([...new Set([...declared, ...unlisted].map(named))].sort()).toEqual(names)
      expect(unlisted.filter((n) => declared.includes(n))).toEqual([])
    })

    it('are all given back with their types', () => {
      for (const of of [make, ...also]) {
        const out = observedRun(of(), table, 'all', { maxSteps })
        const observed = out.observed as Readonly<Record<string, { readonly values: unknown } | undefined>>
        expect(Object.keys(observed).sort()).toEqual(names)
        // Reading checks every value against the declared type.
        for (const name of names)
          expect(
            table[name as keyof typeof table]?.written === 'once' ? observed[name] : observed[name]?.values,
            name,
          ).toBeDefined()
      }
    })

    it('leave a run with nothing chosen as it was, with nothing observed', () => {
      let looked = 0
      const algorithm = make()
      const watched: Algorithm<unknown> = {
        ...algorithm,
        step: (state, ctx) => {
          if (names.some((n) => ctx.wants(n))) looked++
          return algorithm.step(state, ctx)
        },
        ...(algorithm.observe === undefined
          ? {}
          : {
              observe: (state: unknown, t: number) => {
                looked++
                return algorithm.observe?.(state, t) ?? {}
              },
            }),
      }
      const out = observedRun(watched, table, {}, { maxSteps })
      const plain = runAlgorithm(make(), { maxSteps })
      expect([looked, out.observed, out.steps, out.status]).toEqual([0, {}, plain.steps, plain.status])
      expect(saved(algorithm, out.state)).toEqual(saved(algorithm, plain.state))
    })

    it("leave a caller's tape as it was, and add only what was chosen", () => {
      // Nothing chosen: the same tape.
      const none = recorder()
      observedRun(make(), table, {}, { maxSteps, tracer: none, policy: policies.debug })
      expect(none.events).toEqual(bare().events)
      // Everything chosen under the caller's own policy: the same tape again, and the channels are read from the run.
      const chosen = recorder()
      observedRun(make(), table, 'all', { maxSteps, tracer: chosen, policy: policies.debug })
      expect(chosen.events).toEqual(bare().events)
      // No policy: today's tape (the metrics), with the chosen channels beside it.
      const beside = recorder()
      observedRun(make(), table, 'all', { maxSteps, tracer: beside })
      const today = bare(policies.minimal)
      expect(written(beside.run())).toEqual(written(bare().run()))
      // The runs, their ends and every metric, those of nested runs included.
      const kept = (tape: Recorder) => tape.events.filter((e) => ['run', 'end', 'metric'].includes(e.type))
      expect(kept(beside)).toEqual(kept(today))
    })
  })
}
