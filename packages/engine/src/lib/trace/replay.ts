/**
 * Moving runs across boundaries and back: `exportRun` and `parseRun` serialise and validate runs as JSON, `replay`
 * feeds a recorded run's events to handlers in order to rebuild a live view, and `mergeRuns` concatenates runs such as
 * several seeds of one experiment.
 */

import { decodeNumber, encodeNumber, OmaiError } from '../base/index.ts'
import { type Run, RunSchema, type TraceEvent } from './events.ts'

// JSON has no NaN or infinity and writes null for them, so a saved run holds a tag in their place. It is its own tag:
// payloads and states written by `toJson` hold `$number` tags that are theirs, and stay as they are.
const TAG = '$nonfinite'

/**
 * A `JSON.stringify` replacer that keeps NaN and the infinities, which JSON writes as `null`: each becomes the tag
 * {@link readNonFinite} and {@link parseRun} read back. For a document that holds runs, such as a tape file;
 * {@link exportRun} applies it to a run.
 *
 * @param _key - The key, which does not matter.
 * @param value - The value under it.
 * @returns The tag for a number that is not finite, else the value.
 * @example
 * ```ts
 * import { nonFiniteReplacer } from 'omai-engine/trace'
 * JSON.stringify({ loss: Number.NaN }, nonFiniteReplacer) // => '{"loss":{"$nonfinite":"nan"}}'
 * ```
 */
export function nonFiniteReplacer(_key: string, value: unknown): unknown {
  return typeof value === 'number' && !Number.isFinite(value) ? { [TAG]: encodeNumber(value) } : value
}

/** The number a tag stands for, or the value as it is. */
function numberOf(value: unknown): unknown {
  if (typeof value !== 'object' || value === null || !Object.hasOwn(value, TAG)) return value
  const token = (value as { readonly [TAG]: unknown })[TAG]
  return typeof token === 'string' && Object.keys(value).length === 1 ? decodeNumber(token) : value
}

/**
 * A parsed JSON value with every tag of {@link nonFiniteReplacer} read back as the number it stands for. What holds no
 * tag is returned as it is, so the value given is not written into.
 *
 * @param value - A parsed value.
 * @returns The value with its numbers.
 * @example
 * ```ts
 * import { readNonFinite } from 'omai-engine/trace'
 * readNonFinite([{ $nonfinite: '-inf' }, 2]) // => [-Infinity, 2]
 * ```
 */
export function readNonFinite(value: unknown): unknown {
  if (typeof value !== 'object' || value === null) return value
  const read = numberOf(value)
  if (read !== value) return read
  const entries = Object.entries(value)
  let same = true
  const out = entries.map(([key, item]): [string, unknown] => {
    const next = readNonFinite(item)
    same &&= Object.is(next, item)
    return [key, next]
  })
  if (same) return value
  return Array.isArray(value) ? out.map(([, item]) => item) : Object.fromEntries(out)
}

/**
 * Serialise a run to JSON text for files, workers or the network. A NaN or an infinity, which JSON would write as
 * `null`, is written as `{ "$nonfinite": "nan" }` (`"inf"`, `"-inf"`), and {@link parseRun} reads it back.
 *
 * @param run - The run.
 * @returns JSON text.
 * @index function Serialise a run to JSON text for files, workers or the network.
 * @example
 * ```ts
 * import { exportRun } from 'omai-engine/trace'
 * exportRun({ schema: 'omai.run/1', events: [] }) // => '{"schema":"omai.run/1","events":[]}'
 * ```
 */
export function exportRun(run: Run): string {
  return JSON.stringify(run, nonFiniteReplacer)
}

/**
 * Parse and validate a run from JSON text or an unknown value.
 *
 * @param input - JSON text or a parsed value.
 * @returns The validated run.
 * @throws OmaiError with code `schema` when the input is not a valid run.
 * @index function Parse and validate a run from JSON text or an unknown value.
 * @example
 * ```ts
 * import { parseRun } from 'omai-engine/trace'
 * parseRun('{"schema":"omai.run/1","events":[]}').events.length // => 0
 * ```
 */
export function parseRun(input: unknown): Run {
  const value =
    typeof input === 'string'
      ? (JSON.parse(input, input.includes(TAG) ? (_key, item) => numberOf(item) : undefined) as unknown)
      : readNonFinite(input)
  const parsed = RunSchema.safeParse(value)
  if (!parsed.success) throw new OmaiError('schema', `invalid run: ${parsed.error.message}`)
  return parsed.data
}

/** Per-type callbacks for {@link replay}. */
export type ReplayHandlers = {
  readonly [T in TraceEvent['type']]?: (event: Extract<TraceEvent, { type: T }>) => void
}

/**
 * Feed a recorded run's events, in order, to handlers (to rebuild a live view step by step).
 *
 * @param run - The run.
 * @param handlers - A callback per event type.
 * @returns Nothing.
 * @index function Feed a recorded run's events, in order, to handlers.
 * @example
 * ```ts
 * import { replay } from 'omai-engine/trace'
 * let n = 0
 * replay({ schema: 'omai.run/1', events: [{ type: 'metric', runId: 'r', step: 0, name: 'x', value: 1 }] }, {
 *   metric: () => { n++ },
 * })
 * n // => 1
 * ```
 */
export function replay(run: Run, handlers: ReplayHandlers): void {
  for (const event of run.events) {
    const handler = handlers[event.type] as ((e: TraceEvent) => void) | undefined
    handler?.(event)
  }
}

/**
 * Concatenate runs (for example several seeds of one experiment) into one trace.
 *
 * @param runs - The runs.
 * @returns One run holding all events in order.
 * @index function Concatenate runs (for example several seeds of one experiment) into one trace.
 * @example
 * ```ts
 * import { mergeRuns } from 'omai-engine/trace'
 * mergeRuns([{ schema: 'omai.run/1', events: [] }]).events.length // => 0
 * ```
 */
export function mergeRuns(runs: readonly Run[]): Run {
  return { schema: 'omai.run/1', events: runs.flatMap((r) => r.events) }
}

/**
 * Whether a value is a valid {@link Run}; the example runner uses this for `// => trace`.
 *
 * @param value - Any value.
 * @returns `true` for valid runs.
 * @example
 * ```ts
 * import { isRun } from 'omai-engine/trace'
 * isRun({ schema: 'omai.run/1', events: [] }) // => true
 * ```
 */
export function isRun(value: unknown): value is Run {
  return RunSchema.safeParse(value).success
}
