/**
 * A compact number input in one row: type a value, slide it along a rail on the field's edge, step it with buttons or
 * arrow keys, or pick one of 11 values between its bounds from a dropdown, as in aifn-engine's number field.
 */

import { type PointerEvent, type ReactNode, useCallback, useId, useRef, useState } from 'react'
import { plainText } from '../../maths/inline.ts'
import { useMathMacros } from '../_math-settings.ts'
import { MathText } from '../MathText.tsx'
import {
  type ControlSize,
  type ControlWidth,
  controlSizes,
  controlWidth,
  cx,
  fieldWidthClass,
  iconButtonClassFor,
  inputBoxClassFor,
  labelClassFor,
  menuItemClass,
  text12Class,
  textXsClass,
} from './classes.ts'
import { useControlWidth } from './defaultWidth.ts'
import { ChevronDownIcon, ChevronLeftIcon, ChevronRightIcon } from './icons.tsx'
import {
  formatFieldValue,
  fromFraction,
  hasRange,
  type NumberSpec,
  numberLadder,
  stepNumber,
  toFraction,
} from './number.ts'
import { Popover } from './Popover.tsx'
import { useNumberDraft } from './useNumberDraft.ts'

/** Props of {@link NumberField}. */
export interface NumberFieldProps extends NumberSpec {
  readonly label: ReactNode
  readonly value: number
  readonly onChange: (value: number) => void
  /**
   * How the committed value is shown (default {@link formatFieldValue}): in the input while it is not being edited
   * (also again after blur), in the slider's readout (`aria-valuetext`) and in the dropdown's entries. It is never
   * applied to what is being typed: while the field is focused it holds the draft exactly as typed, so the caret is
   * never moved by a reformat. (The messages of a refused draft, "must be ≥ 0", still use the default format.)
   */
  readonly format?: (value: number) => string
  /**
   * Reads what is typed (default: a decimal number), so a value shown as words by `format` ("none", "strong") can be
   * typed back. Return `null` for text that is not a value. It is applied as the reader types, to validate the draft
   * (the field turns red and a message shows while the draft is unreadable or breaks a bound), and again when the draft
   * is committed (Enter or blur); the draft itself stays as typed. Bounds and `integer` still apply to what it returns.
   */
  readonly parse?: (text: string) => number | null
  /**
   * The text the field holds when it gains focus, and after Enter or an arrow key commits (default the value as a
   * plain number; pass `format` to start from the words). On blur the field goes back to `format`.
   */
  readonly draftText?: (value: number) => string
  /** A unit shown beside the label. */
  readonly unit?: string
  /** The dropdown's values (default: 11 between the bounds); `false` hides it. */
  readonly ladder?: readonly number[] | false
  /** Whether to show the slider along the field's bottom edge (default: when both bounds are finite). */
  readonly slider?: boolean
  /** The size: `sm` (28px high), `md` (32px, the default) or `lg` (40px); sets height, text and padding. */
  readonly size?: ControlSize
  /**
   * The width: pixels, a CSS length, `'fill'` (the container's width) or `'auto'` (the content's). Not given: the
   * container's width between a minimum and a maximum.
   */
  readonly width?: ControlWidth
  /** Cut the label to one line with an ellipsis (default: it wraps). */
  readonly truncate?: boolean
  readonly disabled?: boolean
  readonly className?: string
}

/**
 * A typed number in one tight row, `‹ [ value ⌄ ] ›`: type a value, slide it along the rail on the field's bottom
 * edge, step it with the buttons or the arrow keys, or pick one of 11 values between its bounds from the dropdown.
 * Integer and log-scaled numbers step, slide and ladder on their own scale. Typing is validated rather than clamped: a
 * draft that breaks a rule turns the field red with a short message and is not applied.
 *
 * @param props - The value, its rules and its label.
 * @returns The field.
 * @index function React component: a typed, stepped, slidable number: `<NumberField label="k" value={k} onChange={setK} min={1} />`
 */
export function NumberField(props: NumberFieldProps): ReactNode {
  const { label, value, onChange, unit, disabled = false, className, size = 'md', truncate = false } = props
  const macros = useMathMacros()
  const frame = controlWidth(useControlWidth(props.width), fieldWidthClass)
  const sized = controlSizes[size]
  const spec: NumberSpec = {
    ...(props.min === undefined ? {} : { min: props.min }),
    ...(props.max === undefined ? {} : { max: props.max }),
    ...(props.integer === undefined ? {} : { integer: props.integer }),
    ...(props.log === undefined ? {} : { log: props.log }),
    ...(props.step === undefined ? {} : { step: props.step }),
  }
  const format = props.format ?? ((v: number) => formatFieldValue(spec, v))
  const ladder = props.ladder === false ? [] : (props.ladder ?? numberLadder(spec))
  const showSlider = props.slider ?? hasRange(spec)
  const id = useId()
  const errorId = useId()
  const commit = (v: number): void => {
    if (v !== value && Number.isFinite(v)) onChange(v)
  }
  const draft = useNumberDraft({
    value,
    spec,
    onCommit: commit,
    format,
    ...(props.parse === undefined ? {} : { parse: props.parse }),
    ...(props.draftText === undefined ? {} : { draftText: props.draftText }),
  })
  const down = stepNumber(spec, value, -1)
  const up = stepNumber(spec, value, 1)
  const error = draft.error

  return (
    <div
      className={cx('flex flex-col gap-1.5', frame.className, className)}
      {...(frame.style === undefined ? {} : { style: frame.style })}
    >
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={id} className={labelClassFor(size, truncate)}>
          <MathText>{label}</MathText>
        </label>
        {unit === undefined ? null : <span className={cx(textXsClass, 'text-(--wb-muted)')}>{unit}</span>}
      </div>
      <div className="flex w-full">
        <button
          type="button"
          className={cx(iconButtonClassFor(size), 'rounded-l-md')}
          aria-label="Decrease"
          disabled={disabled || down === null}
          onClick={(e) => {
            const next = stepNumber(spec, value, -1, e.shiftKey)
            if (next !== null) commit(next)
          }}
        >
          <ChevronLeftIcon />
        </button>
        <div
          className={cx(
            inputBoxClassFor(size),
            '-mx-px',
            disabled && 'opacity-50',
            error !== null && 'z-10 border-(--wb-danger) focus-within:border-(--wb-danger)',
          )}
        >
          <input
            id={id}
            disabled={disabled}
            aria-describedby={error === null ? undefined : errorId}
            className={cx(
              'h-full w-0 min-w-0 flex-1 bg-transparent pl-[calc(0.5rem*var(--omai-control-scale,1))] text-right font-mono tabular-nums outline-none',
              sized.text,
              ladder.length > 0
                ? 'pr-[calc(0.125rem*var(--omai-control-scale,1))]'
                : 'pr-[calc(0.5rem*var(--omai-control-scale,1))]',
            )}
            {...draft.props}
          />
          {ladder.length > 0 ? (
            <LadderMenu values={ladder} value={value} format={format} disabled={disabled} onPick={commit} />
          ) : null}
          {showSlider && hasRange(spec) ? (
            <Rail
              fraction={toFraction(spec, value)}
              disabled={disabled}
              label={typeof label === 'string' ? plainText(label, macros) : 'value'}
              valueText={format(value)}
              onFraction={(t) => commit(fromFraction(spec, t))}
              onStep={(dir, big) => {
                const next = stepNumber(spec, value, dir, big)
                if (next !== null) commit(next)
              }}
            />
          ) : null}
        </div>
        <button
          type="button"
          className={cx(iconButtonClassFor(size), 'rounded-r-md')}
          aria-label="Increase"
          disabled={disabled || up === null}
          onClick={(e) => {
            const next = stepNumber(spec, value, 1, e.shiftKey)
            if (next !== null) commit(next)
          }}
        >
          <ChevronRightIcon />
        </button>
      </div>
      {error === null ? null : (
        <p id={errorId} role="alert" className={cx(text12Class, 'leading-none text-(--wb-danger)')}>
          {error}
        </p>
      )}
    </div>
  )
}

/** The dropdown of ladder values inside the field, the nearest to the current value marked. */
function LadderMenu(props: {
  readonly values: readonly number[]
  readonly value: number
  readonly format: (value: number) => string
  readonly disabled: boolean
  readonly onPick: (value: number) => void
}): ReactNode {
  const { values, value, format, disabled, onPick } = props
  const [open, setOpen] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  const close = useCallback(() => setOpen(false), [])
  let nearest = 0
  values.forEach((v, i) => {
    if (Math.abs(v - value) < Math.abs((values[nearest] as number) - value)) nearest = i
  })
  return (
    <div className="flex h-full">
      <button
        ref={trigger}
        type="button"
        disabled={disabled}
        aria-label="Pick a value"
        aria-haspopup="listbox"
        aria-expanded={open}
        className="flex h-full shrink-0 items-center pr-1.5 pl-0.5 text-(--wb-muted) outline-none hover:text-(--wb-fg) focus-visible:text-(--wb-fg)"
        onClick={() => setOpen((o) => !o)}
      >
        <ChevronDownIcon size={14} />
      </button>
      <Popover anchor={trigger} open={open} onClose={close} align="end" role="listbox" label="values">
        {values.map((v, i) => (
          <button
            key={v}
            type="button"
            role="option"
            aria-selected={i === nearest}
            data-selected={i === nearest}
            className={cx(menuItemClass, 'justify-end font-mono tabular-nums')}
            onClick={() => {
              onPick(v)
              setOpen(false)
            }}
          >
            {format(v)}
          </button>
        ))}
      </Popover>
    </div>
  )
}

/** The slider on the field's bottom edge: press anywhere on it to jump there, drag to follow, arrow keys to step. */
function Rail(props: {
  readonly fraction: number
  readonly disabled: boolean
  readonly label: string
  readonly valueText: string
  readonly onFraction: (t: number) => void
  readonly onStep: (dir: 1 | -1, big: boolean) => void
}): ReactNode {
  const { fraction, disabled, label, valueText, onFraction, onStep } = props
  const rail = useRef<HTMLDivElement>(null)
  const at = (e: PointerEvent): number => {
    const r = rail.current?.getBoundingClientRect()
    return r === undefined || r.width === 0 ? 0 : (e.clientX - r.left) / r.width
  }
  return (
    <div
      ref={rail}
      role="slider"
      tabIndex={disabled ? -1 : 0}
      aria-label={`${label} slider`}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(fraction * 100)}
      aria-valuetext={valueText}
      aria-disabled={disabled}
      className={cx(
        'group absolute inset-x-0 -bottom-[5px] z-10 h-[calc(10px*var(--omai-control-scale,1))] touch-none outline-none select-none',
        disabled ? 'pointer-events-none' : 'cursor-pointer',
      )}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId)
        onFraction(at(e))
      }}
      onPointerMove={(e) => {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) onFraction(at(e))
      }}
      onKeyDown={(e) => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowUp') onStep(1, e.shiftKey)
        else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') onStep(-1, e.shiftKey)
        else if (e.key === 'Home') onFraction(0)
        else if (e.key === 'End') onFraction(1)
        else return
        e.preventDefault()
      }}
    >
      <div className="absolute inset-x-0 top-1/2 h-0.5 -translate-y-1/2">
        <div className="h-full bg-(--wb-accent)" style={{ width: `${fraction * 100}%` }} />
      </div>
      <div
        className="absolute top-1/2 size-[calc(0.625rem*var(--omai-control-scale,1))] -translate-x-1/2 -translate-y-1/2 rounded-full border border-(--wb-accent) bg-(--wb-bg) transition-shadow motion-reduce:transition-none group-hover:ring-3 group-hover:ring-(--wb-accent)/30 group-focus-visible:ring-3 group-focus-visible:ring-(--wb-accent)/50"
        style={{ left: `${fraction * 100}%` }}
      />
    </div>
  )
}
