/**
 * The row that starts a fit a page runs on demand: a Train button (Stop while it runs, when the page can stop it), a
 * progress bar and a line of status. It holds no state: the page owns the job and says where it is.
 */

import type { CSSProperties, ReactElement, ReactNode } from 'react'
import { cx, iconButtonClass } from './controls/classes.ts'
import { useTokens } from './theme.tsx'

/** Props of {@link TrainControls}. */
export interface TrainControlsProps {
  readonly onTrain: () => void
  /** The button's text (default `'Train'`, or `'Retrain'` once `trained`). */
  readonly label?: ReactNode
  /**
   * Whether a run has finished. With it the button reads Retrain after a run and is drawn filled with the accent while
   * there is none, or while the run shown is `stale`. Without it the button keeps its outline.
   */
  readonly trained?: boolean
  /** The settings have changed since the run shown: the button is drawn filled with the accent. */
  readonly stale?: boolean
  /** Buttons or controls between the button and the bar (presets). */
  readonly actions?: ReactNode
  /** Whether the fit is under way; the button is then disabled unless `onStop` is given. */
  readonly running?: boolean
  /** Stop the fit: with it the button reads Stop while running. */
  readonly onStop?: () => void
  /** The share done, from 0 to 1; the bar is shown when given. */
  readonly progress?: number
  /** A line beside the button: the step, the loss, why it stopped. */
  readonly status?: ReactNode
  readonly disabled?: boolean
  readonly className?: string
  readonly style?: CSSProperties
}

/**
 * A Train button with its progress and status.
 *
 * @param props - The callbacks and where the fit is.
 * @returns The row.
 * @index function React component: a Train button with progress bar and status line.
 * @example
 * ```tsx
 * import { TrainControls } from 'omai-render/react'
 * const row = <TrainControls onTrain={() => {}} progress={0.5} status="step 50 of 100" />
 * ```
 */
export function TrainControls(props: TrainControlsProps): ReactElement {
  const t = useTokens()
  const stoppable = props.running === true && props.onStop !== undefined
  const done = props.progress === undefined ? undefined : Math.min(1, Math.max(0, props.progress || 0))
  const wanted = !stoppable && (props.trained === false || props.stale === true)
  return (
    <div
      className={props.className}
      style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10, ...props.style }}
    >
      <button
        type="button"
        className={cx(
          iconButtonClass,
          'w-auto min-w-16 rounded-md px-3 text-xs font-semibold',
          wanted && 'border-(--wb-accent) bg-(--wb-accent) text-(--wb-bg) hover:bg-(--wb-accent) hover:opacity-90',
        )}
        data-primary={wanted || undefined}
        disabled={props.disabled === true || (props.running === true && !stoppable)}
        onClick={stoppable ? props.onStop : props.onTrain}
      >
        {stoppable ? 'Stop' : (props.label ?? (props.trained === true ? 'Retrain' : 'Train'))}
      </button>
      {props.actions}
      {done === undefined ? null : <progress value={done} max={1} style={{ width: 140, accentColor: t.accent }} />}
      {props.status === undefined ? null : (
        <span role="status" style={{ font: `11px ${t.font}`, color: `var(--wb-muted, ${t.muted})` }}>
          {props.status}
        </span>
      )}
    </div>
  )
}
