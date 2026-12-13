/**
 * A vertical or horizontal reference line the reader drags across a figure (a threshold, a cut-off, a level), bound
 * two-way to a control's value, snapping to a step and nudged with the keyboard.
 */

import { type KeyboardEvent, type ReactNode, useState } from 'react'
import { mathSpans, plainText } from '../../maths/inline.ts'
import { Handle, type HandleFill, type HandleShape, handleFillOf } from './Handle.tsx'
import { useOverlay } from './InteractionOverlay.tsx'
import { FOCUS_COLOUR, useFocusRing } from './useFocusRing.ts'

/** The shapes of a line's handle: a `bar` across the line (the default), a `square`, a `circle` or a `diamond`. */
export type LineHandleShape = HandleShape

/** Props of {@link DraggableLine}. */
export interface DraggableLineProps {
  /** `x`: a vertical line at x = value, dragged left and right; `y`: a horizontal line at y = value, dragged up and down. */
  readonly axis: 'x' | 'y'
  readonly value: number
  /** Called with the new value while dragging (bind it to the same state as the line's control). */
  readonly onChange: (value: number) => void
  /** The range of the other axis the line spans, in data units (default the plotting box when the projection knows it, else the whole overlay). */
  readonly span?: readonly [number, number]
  readonly min?: number
  readonly max?: number
  /** Round values to this step (also the arrow keys' step unless `keyStep` is given; Shift moves ten steps). */
  readonly step?: number
  /**
   * The arrow keys' step, apart from the drag snap `step` (Shift moves ten steps): drag on a coarse grid and nudge
   * finely. A nudge by `keyStep` is not rounded to `step` (it still stays inside `min` and `max`). Without it the
   * arrows use `step`, or a hundredth of the range, or 0.1.
   */
  readonly keyStep?: number
  /** Shown by the handle (a vertical line's label flips to the left of the line when it would run off the overlay). */
  readonly label?: string
  /** A CSS colour or `var(--wb-…)` token (default the foreground). */
  readonly colour?: string
  /**
   * The handle on the line's end. `shape`: a `bar` across the line (the default, 10 by 20), a `square`, a `circle` or
   * a `diamond`; `size`: the side of the square, the diameter of the circle, the width and height of the diamond (a
   * bar is `size` wide and twice that long; default 10); `fill`: `hollow` (the page colour, the default) or `solid`
   * (the line's colour).
   */
  readonly handle?: {
    readonly shape?: LineHandleShape
    readonly size?: number
    readonly fill?: 'hollow' | 'solid'
  }
  /** The handle's shape, in place of `handle.shape` when both are given (default `bar`). */
  readonly handleShape?: LineHandleShape
  /** The handle's size in pixels, in place of `handle.size` when both are given (default 10; see `handle`). */
  readonly handleSize?: number
  /**
   * What the handle is filled with: `bg` (the page colour, the default; the same as `handle.fill: 'hollow'`), `solid`
   * (the line's colour; the same as `handle.fill: 'solid'`) or any CSS colour. It wins over `handle.fill` when both are given.
   */
  readonly handleFill?: HandleFill
}

/**
 * A reference line on a figure that the reader drags, inside an `InteractionOverlay`: a threshold, a cut-off, a level.
 * Bind `value` and `onChange` to the same state as a control (a `NumberField`), and the line and the control move
 * together whichever one is used. It is focusable, and the arrow keys nudge it by `keyStep` (Shift: ten times), which
 * is `step` unless given. A focused line shows a ring in the accent colour (`var(--wb-accent)`) when focus came from
 * the keyboard, not from a pointer press. `handleFill` fills the handle (`solid`, `bg` or any CSS colour).
 *
 * @param props - The axis, value, change handler and bounds.
 * @returns The line, its handle and its hit area.
 * @index function React component: a threshold line dragged across a figure: `<DraggableLine axis="x" value={t} onChange={setT} />`
 * @example
 * ```tsx
 * <InteractionOverlay projection={projection} width={w} height={h}>
 *   <DraggableLine axis="x" value={threshold} onChange={setThreshold} span={[0, 40]} min={-3} max={5} step={0.05} />
 * </InteractionOverlay>
 * ```
 */
export function DraggableLine(props: DraggableLineProps): ReactNode {
  const { axis, value, onChange, span, min = Number.NEGATIVE_INFINITY, max = Number.POSITIVE_INFINITY } = props
  const { projection, width, height, dataOf } = useOverlay()
  const [dragging, setDragging] = useState(false)
  const ring = useFocusRing<'line'>()
  const colour = props.colour ?? 'var(--wb-fg)'
  const vertical = axis === 'x'
  const snap = (v: number, step = props.step): number => {
    const stepped = step === undefined || step <= 0 ? v : Math.round(v / step) * step
    return Math.min(max, Math.max(min, Number(stepped.toPrecision(12))))
  }
  // The line's ends in pixels: across the spanned range of the other axis, or the whole overlay.
  const at = (other: number): readonly [number, number] =>
    projection.toPixel(vertical ? [value, other] : [other, value]) as readonly [number, number]
  let a: readonly [number, number]
  let b: readonly [number, number]
  if (span === undefined) {
    // The plotting box when the projection knows it (so the line stops at the axes, not through the labels), else the whole overlay.
    const box = projection.rect
    const [x0, y0, x1, y1] = box ? [box.x, box.y, box.x + box.width, box.y + box.height] : [0, 0, width, height]
    // Only the line's own coordinate is projected; the other just has to be on its axis (0 has no pixel on a log axis),
    // so it is read from the middle of the box.
    const inside = box ? projection.toData([(x0 + x1) / 2, (y0 + y1) / 2])[vertical ? 1 : 0] : 0
    const p = at(Number.isFinite(inside) ? inside : 0)
    a = vertical ? [p[0], y0] : [x0, p[1]]
    b = vertical ? [p[0], y1] : [x1, p[1]]
  } else {
    a = at(span[0])
    b = at(span[1])
  }
  if (![...a, ...b].every(Number.isFinite)) return null
  const end: readonly [number, number] = vertical ? (a[1] < b[1] ? a : b) : a[0] > b[0] ? a : b
  const shape = props.handleShape ?? props.handle?.shape ?? 'bar'
  const size = props.handleSize ?? props.handle?.size ?? 10
  // A vertical line's handle stays inside the plotting box: centred on the box's top edge, half of it would cover the
  // chart's title. (A bar stands twice as tall as its size.)
  const half = shape === 'bar' ? size : size / 2
  const box = projection.rect
  const top: readonly [number, number] = vertical && box ? [end[0], Math.max(end[1], box.y + half)] : end
  const move = (e: { readonly clientX: number; readonly clientY: number }): void => {
    const d = dataOf(e)
    const v = vertical ? d[0] : d[1]
    if (Number.isFinite(v)) onChange(snap(v))
  }
  const nudge = (e: KeyboardEvent<SVGGElement>): void => {
    const s =
      (props.keyStep ?? props.step ?? (Number.isFinite(max - min) ? (max - min) / 100 : 0.1)) * (e.shiftKey ? 10 : 1)
    const keys = vertical ? { ArrowLeft: -1, ArrowRight: 1 } : { ArrowDown: -1, ArrowUp: 1 }
    const dir = (keys as Record<string, number>)[e.key]
    if (dir === undefined) return
    e.preventDefault()
    ring.reveal('line')
    // A `keyStep` of its own is not rounded to the drag snap.
    onChange(snap(value + dir * s, props.keyStep === undefined ? props.step : 0))
  }
  // A vertical line's label sits to the right of its handle, and flips to the left when it would run off the overlay.
  const name = props.label === undefined ? undefined : plainText(props.label)
  const labelWidth = [...(name ?? '')].length * 6.6 + 8
  const flip = vertical && top[0] + labelWidth > width
  return (
    <g
      role="slider"
      tabIndex={0}
      aria-label={name ?? (vertical ? 'vertical line' : 'horizontal line')}
      aria-valuenow={value}
      aria-valuemin={Number.isFinite(min) ? min : undefined}
      aria-valuemax={Number.isFinite(max) ? max : undefined}
      aria-orientation={vertical ? 'horizontal' : 'vertical'}
      onKeyDown={nudge}
      {...ring.bind('line')}
      style={{ cursor: vertical ? 'ew-resize' : 'ns-resize', outline: 'none' }}
      onPointerDown={(e) => {
        ring.press()
        e.currentTarget.setPointerCapture(e.pointerId)
        setDragging(true)
        move(e)
      }}
      onPointerMove={(e) => {
        if (dragging) move(e)
      }}
      onPointerUp={() => {
        setDragging(false)
        ring.release()
      }}
      onPointerCancel={() => {
        setDragging(false)
        ring.release()
      }}
    >
      {/* A wide transparent hit area, so the line is easy to grab. */}
      <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="transparent" strokeWidth={14} />
      {ring.focused === 'line' && (
        <line
          x1={a[0]}
          y1={a[1]}
          x2={b[0]}
          y2={b[1]}
          stroke={FOCUS_COLOUR}
          strokeWidth={5}
          strokeOpacity={0.55}
          pointerEvents="none"
          data-focus-ring="true"
        />
      )}
      <line
        x1={a[0]}
        y1={a[1]}
        x2={b[0]}
        y2={b[1]}
        stroke={colour}
        strokeWidth={dragging ? 2.5 : 1.5}
        strokeDasharray={dragging ? undefined : '5 4'}
      />
      <g transform={`translate(${top[0]}, ${top[1]})`}>
        <Handle
          shape={shape}
          size={size}
          vertical={vertical}
          fill={handleFillOf(props.handleFill ?? (props.handle?.fill === 'solid' ? 'solid' : 'bg'), colour)}
          stroke={colour}
          ring={ring.focused === 'line'}
        />
        {props.label !== undefined && (
          <text
            x={vertical ? (flip ? -8 : 8) : -14}
            y={vertical ? 24 : -8}
            fontSize={11}
            fill={colour}
            textAnchor={vertical && !flip ? 'start' : 'end'}
            style={{ pointerEvents: 'none', userSelect: 'none' }}
          >
            {mathSpans(props.label, 11).map((span, i) => (
              <tspan
                // The spans are positional and carry no identity of their own.
                // biome-ignore lint/suspicious/noArrayIndexKey: a fixed list made from one string
                key={i}
                fontSize={span.size}
                dy={span.dy}
                {...(span.italic ? { fontStyle: 'italic' } : {})}
                {...(span.bold ? { fontWeight: 'bold' } : {})}
              >
                {span.text}
              </tspan>
            ))}
          </text>
        )}
      </g>
    </g>
  )
}
