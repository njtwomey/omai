/**
 * The step cursor: the one viewed step every panel of a session shares. Panels of a step read it; panels of the tape
 * move it on click. It is a context, so a custom panel inside `SessionPanels` needs no wiring to take part. The step is
 * a link store's `step` when the page gives one (`useStepLink`), so session panels, figure specs, scenes and views on
 * the same store show one step under one player.
 */

import { createContext, type ReactNode, useCallback, useContext, useMemo } from 'react'
import type { LinkStore } from '../../figure/linking.ts'
import { useLinkState } from '../interaction/useLinkState.ts'

/** The viewed step, the head of the run, the setter (`null` follows the head) and the page's link store, if any. */
export interface StepCursor {
  readonly viewed: number
  readonly head: number
  readonly scrub: (t: number | null) => void
  /** The store the page's figures share, when the page gives one: figures inside read and write its step. */
  readonly link?: LinkStore
}

const CursorContext = createContext<StepCursor | undefined>(undefined)

/**
 * Provides the step cursor to the panels inside.
 *
 * @param props - The cursor and the panels.
 * @returns The provider.
 */
export function StepCursorProvider(props: { readonly value: StepCursor; readonly children: ReactNode }): ReactNode {
  return <CursorContext.Provider value={props.value}>{props.children}</CursorContext.Provider>
}

/**
 * The enclosing step cursor, or `undefined` outside `SessionPanels`.
 *
 * @returns The cursor.
 * @index function React hook: the viewed step inside a panel: `useStepCursor()`
 */
export function useStepCursor(): StepCursor | undefined {
  return useContext(CursorContext)
}

/**
 * A link store's step as the scrubbed step of a session page: `at` is the store's `step` (`null` when it has none: the
 * head is followed) and `onScrub` writes it. Spread it into `SessionPanels` and `SessionPlayer` (with `link`), and
 * every `SpecChart`, `SceneView` and view player on the same store plays with the session.
 *
 * @param link - The page's store.
 * @returns The scrubbed step and its setter.
 * @index function React hook: a link store's step as a session page's scrubbed step: `useStepLink(link)`
 */
export function useStepLink(link: LinkStore): {
  readonly at: number | null
  readonly onScrub: (t: number | null) => void
  readonly link: LinkStore
} {
  const state = useLinkState(link)
  const onScrub = useCallback(
    (t: number | null): void =>
      link.set((s) => {
        if (t !== null) return { ...s, step: t }
        if (s.step === undefined) return s
        const { step: _, ...rest } = s
        return rest
      }),
    [link],
  )
  const at = state.step ?? null
  return useMemo(() => ({ at, onScrub, link }), [at, onScrub, link])
}
