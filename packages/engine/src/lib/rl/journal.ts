/**
 * Append-only histories for the immutable states of a run. A training or rollout state lists every episode so far
 * (returns, lengths, starts, evaluations); copying those lists at every episode makes a run of many short episodes cost
 * time quadratic in the episode count. A {@link Journal} is one growable buffer shared by all the states of a run: a
 * state holds the journal and how many entries are its own, so appending to the newest state writes in place and the
 * older states, which only read their own prefix, are unchanged. Appending to an older state copies its prefix first.
 * The plain arrays a state exposes are made from its prefix when they are read, once per state. Any algorithm whose state
 * keeps a growing list (bandit pulls, episode returns) builds it here, so that its states stay immutable and a fork of a
 * session never shares a list with its parent.
 */

/** Counts of the work the journals did, for tests of the cost of a run. */
export interface JournalStats {
  /** Entries copied when a state older than the newest was extended (zero for a run that only moves forward). */
  forked: number
  /** Entries copied out to make the plain arrays a state exposes. */
  materialised: number
}

const stats: JournalStats = { forked: 0, materialised: 0 }

/**
 * The work done by journals so far, a live record: take a copy before a run and subtract.
 *
 * @returns The counters.
 * @example
 * ```ts
 * import { journalStats } from 'omai-engine/rl'
 * typeof journalStats().forked // => 'number'
 * ```
 */
export function journalStats(): Readonly<JournalStats> {
  return stats
}

/**
 * A growable buffer shared by the states of a run; each state reads only the prefix it owns.
 *
 * @example
 * ```ts
 * import { Journal } from 'omai-engine/rl'
 * const j = new Journal<number>([1, 2])
 * const longer = j.append(2, 3)
 * const branch = longer.append(1, 9)
 * ;[longer.prefix(3), branch.prefix(2), j === longer] // => [[1, 2, 3], [1, 9], true]
 * ```
 */
export class Journal<T> {
  readonly #values: T[]

  constructor(values: readonly T[] = []) {
    this.#values = [...values]
  }

  /** Entries held, whoever owns them. */
  get size(): number {
    return this.#values.length
  }

  /**
   * The journal that holds the first `count` entries followed by `x`: this one, written in place, when `count` is
   * all it holds, and otherwise a copy of the prefix.
   */
  append(count: number, x: T): Journal<T> {
    if (count === this.#values.length) {
      this.#values.push(x)
      return this
    }
    stats.forked += count
    const forked = new Journal(this.#values.slice(0, count))
    forked.#values.push(x)
    return forked
  }

  /** A fresh array of the first `count` entries. */
  prefix(count: number): T[] {
    stats.materialised += count
    return this.#values.slice(0, count)
  }

  /** The last of the first `count` entries, read in place: nothing is copied, so nothing is counted. */
  last(count: number): T | undefined {
    return this.#values[count - 1]
  }

  /** The last `n` of the first `count` entries, without touching the others. */
  tail(count: number, n: number): T[] {
    const from = Math.max(0, count - n)
    stats.materialised += count - from
    return this.#values.slice(from, count)
  }
}

/** One state's view of a journal: the journal and how many of its entries the state owns. */
export interface Head<T> {
  readonly journal: Journal<T>
  readonly count: number
}

/**
 * A head of nothing.
 *
 * @returns An empty head over a new journal.
 * @example
 * ```ts
 * import { emptyHead } from 'omai-engine/rl'
 * emptyHead<number>().count // => 0
 * ```
 */
export function emptyHead<T>(): Head<T> {
  return { journal: new Journal<T>(), count: 0 }
}

/**
 * The head after one more entry.
 *
 * @param head - The head to extend (left as it was).
 * @param x - The entry.
 * @returns The head that owns one more entry.
 * @example
 * ```ts
 * import { emptyHead, pushHead } from 'omai-engine/rl'
 * const one = pushHead(emptyHead<number>(), 4)
 * const two = pushHead(one, 5)
 * ;[one.count, two.journal.prefix(two.count)] // => [1, [4, 5]]
 * ```
 */
export function pushHead<T>(head: Head<T>, x: T): Head<T> {
  return { journal: head.journal.append(head.count, x), count: head.count + 1 }
}

const HEADS = Symbol('heads')

type Heads = Readonly<Record<string, Head<unknown>>>

/**
 * Build a state from its plain fields and its histories: each history is read as a plain array under its name, made
 * from the journal the first time it is read.
 *
 * @param fields - The state's other fields.
 * @param heads - The histories, by name.
 * @returns The state.
 * @example
 * ```ts
 * import { emptyHead, pushHead, withHeads } from 'omai-engine/rl'
 * const s = withHeads<{ t: number; seen: number[] }>({ t: 1 }, { seen: pushHead(emptyHead<number>(), 7) })
 * s.seen // => [7]
 * ```
 */
export function withHeads<S extends object>(fields: object, heads: Heads): S {
  const out = { ...fields }
  for (const [name, head] of Object.entries(heads)) {
    let made: unknown[] | undefined
    Object.defineProperty(out, name, {
      enumerable: true,
      get: () => {
        made ??= head.journal.prefix(head.count)
        return made
      },
    })
  }
  Object.defineProperty(out, HEADS, { value: heads, enumerable: false })
  return out as S
}

/**
 * The head of a state's history: the one it was built with, or, for a state that came from elsewhere (read back from
 * a checkpoint, or copied with a spread), one made from its plain array.
 *
 * @param state - The state.
 * @param name - The history's name.
 * @returns Its head.
 * @example
 * ```ts
 * import { headOf } from 'omai-engine/rl'
 * headOf<number>({ seen: [1, 2] }, 'seen').count // => 2
 * ```
 */
export function headOf<T>(state: object, name: string): Head<T> {
  const heads = (state as { [HEADS]?: Heads })[HEADS]
  const head = heads?.[name]
  if (head !== undefined) return head as Head<T>
  const plain = (state as Record<string, readonly T[]>)[name] ?? []
  return { journal: new Journal(plain), count: plain.length }
}

/**
 * `diverged` when the return of the episode under way, or of the last one finished, is not a number. An infinite return
 * is a reward the task gave (a forbidden move as -Infinity), not a lost run.
 *
 * @param state - A state with an episode return and a `returns` history.
 * @returns `diverged` or undefined.
 * @example
 * ```ts
 * import { divergedReturn } from 'omai-engine/rl'
 * divergedReturn({ episodeReturn: Number.NaN, returns: [] }) // => 'diverged'
 * ```
 */
export function divergedReturn(state: { readonly episodeReturn: number }): 'diverged' | undefined {
  const { journal, count } = headOf<number>(state, 'returns')
  return Number.isNaN(state.episodeReturn) || Number.isNaN(journal.last(count) ?? 0) ? 'diverged' : undefined
}
