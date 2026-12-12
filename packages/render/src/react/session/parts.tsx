/**
 * Small parts the specialised panels share: a text button in the style of the player's buttons, a value that settles
 * after a pause (so a drag re-probes once it stops), and a static live session wrapped around a finished session (the
 * inner session's panels and the tests draw layouts over it).
 */

import type { Session } from 'omai-engine/trace'
import { type ReactNode, useEffect, useState } from 'react'
import { cx, iconButtonClass } from '../controls/classes.ts'
import { type LiveSession, STILL_HANDLE } from './useSession.ts'

/**
 * A labelled text button, outlined like the player's buttons.
 *
 * @param props - The label, the action and whether it is pressed.
 * @returns The button.
 */
export function ToolButton(props: {
  readonly label: ReactNode
  readonly title: string
  readonly onClick: () => void
  readonly pressed?: boolean
  readonly disabled?: boolean
}): ReactNode {
  return (
    <button
      type="button"
      title={props.title}
      aria-label={props.title}
      aria-pressed={props.pressed}
      disabled={props.disabled}
      onClick={props.onClick}
      className={cx(
        iconButtonClass,
        'w-auto min-w-8 rounded-md px-2 text-xs',
        props.pressed === true && 'bg-(--wb-surface) font-semibold text-(--wb-accent)',
      )}
    >
      {props.label}
    </button>
  )
}

/**
 * A value that follows `value` after it has stood still for `ms` milliseconds, so a heavy computation that depends on
 * a slider runs when the slider is let go rather than at every step of the drag. Some changes should not wait (a point
 * added to the set being dragged): `immediateWhen` says which pass at once.
 *
 * @param value - The value.
 * @param ms - The pause (default 200).
 * @param options - `immediateWhen(settled, next)`: true for a change that is taken straight away.
 * @returns The settled value.
 * @index function React hook: a value once it has stopped changing, for heavy work.
 * @example
 * ```ts
 * import { useSettled } from 'omai-render/react'
 * // In a component: const n = useSettled(values.n)
 * // Points that are dragged settle; a point added or removed shows at once:
 * // const at = useSettled(points, 150, { immediateWhen: (held, next) => held.length !== next.length })
 * typeof useSettled // => 'function'
 * ```
 */
export function useSettled<T>(
  value: T,
  ms = 200,
  options: { readonly immediateWhen?: (settled: T, next: T) => boolean } = {},
): T {
  const [settled, setSettled] = useState(value)
  const now = value !== settled && options.immediateWhen?.(settled, value) === true
  useEffect(() => {
    if (now) {
      setSettled(() => value)
      return
    }
    const handle = setTimeout(() => setSettled(() => value), ms)
    return () => clearTimeout(handle)
  }, [value, ms, now])
  return now ? value : settled
}

/**
 * A finished session as a live one that never changes: the handle the panels read, with nothing to compute.
 *
 * @param session - The session.
 * @returns The live session.
 */
// biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
export function staticLive(session: Session<any, any>): LiveSession<any, any> {
  return {
    session,
    madeWith: { config: session.config, seed: session.seed },
    version: 0,
    head: session.t,
    done: session.status !== undefined,
    computing: false,
    compute: () => undefined,
    halt: () => undefined,
    advance: () => undefined,
    lastMs: 0,
    stale: false,
    held: false,
    ...STILL_HANDLE,
    apply: () => session,
  }
}
