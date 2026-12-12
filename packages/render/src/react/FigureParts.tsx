/**
 * The small rows a figure frame holds beside its figure: `Controls`, a wrapping row for the inputs that drive the
 * figure, and `Readouts`, the label and value pairs the figure reports. Both are plain styled elements over the
 * `--wb-*` tokens, used by the `controls` and `readouts` slots of `FigureFrame` and equally on their own.
 */

import type { CSSProperties, ReactElement, ReactNode } from 'react'
import type { ControlWidth } from './controls/classes.ts'
import { ControlWidthContext, DEFAULT_CONTROL_WIDTH } from './controls/defaultWidth.ts'
import { useTokens } from './theme.tsx'

/** One readout: a label and the value it shows. */
export interface ReadoutItem {
  readonly label: ReactNode
  readonly value: ReactNode
  /** A colour dot before the label, to tie the readout to a series of the figure (a CSS colour). */
  readonly colour?: string
  /** A title under which this readout is shown, beside the others that share it. */
  readonly group?: string
}

/** Props of {@link Readouts}. */
export interface ReadoutsProps {
  /** The label and value pairs, in order. */
  readonly items: readonly ReadoutItem[]
  readonly className?: string
  readonly style?: CSSProperties
}

/**
 * Label and value pairs as a description list (`<dl>`): each label in the muted colour above its value in the
 * monospace face with tabular numerals, so figures that change as a slider moves do not jitter. The pairs wrap onto
 * further rows when the container is narrow. Nothing is drawn for an empty list.
 *
 * @param props - The pairs.
 * @returns The list, or `null` when there are no items.
 * @index function React component: label and value pairs as a dl: `<Readouts items={...} />`
 * @example
 * ```tsx
 * import { Readouts } from 'omai-render/react'
 * const r = <Readouts items={[{ label: 'epoch', value: 12 }, { label: 'loss', value: '0.314' }]} />
 * ```
 */
export function Readouts(props: ReadoutsProps): ReactElement | null {
  const t = useTokens()
  if (props.items.length === 0) return null
  const muted = `var(--wb-muted, ${t.muted})`
  const list = (items: readonly ReadoutItem[], className?: string, style?: CSSProperties): ReactElement => (
    <dl
      className={className}
      style={{
        display: 'flex',
        flexWrap: 'wrap',
        gap: '6px 24px',
        margin: 0,
        fontVariantNumeric: 'tabular-nums',
        ...style,
      }}
    >
      {items.map((item, i) => (
        // The pairs are positional and carry no identity of their own.
        // biome-ignore lint/suspicious/noArrayIndexKey: a fixed ordered list of pairs
        <div key={i} style={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
          <dt style={{ font: `11px ${t.font}`, color: muted }}>
            {item.colour === undefined ? null : (
              <span
                aria-hidden="true"
                style={{
                  display: 'inline-block',
                  width: 8,
                  height: 8,
                  marginRight: 5,
                  borderRadius: '50%',
                  background: item.colour,
                }}
              />
            )}
            {item.label}
          </dt>
          <dd
            style={{
              margin: 0,
              font: `600 13px ${t.monoFont}`,
              color: `var(--wb-fg, ${t.fg})`,
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            {item.value}
          </dd>
        </div>
      ))}
    </dl>
  )
  if (props.items.every((item) => item.group === undefined)) return list(props.items, props.className, props.style)
  const groups = [...new Set(props.items.map((item) => item.group))]
  return (
    <div className={props.className} style={{ display: 'flex', flexWrap: 'wrap', gap: '10px 36px', ...props.style }}>
      {groups.map((group) => (
        <div key={group ?? ''}>
          {group === undefined ? null : (
            <div style={{ font: `600 11px ${t.font}`, color: muted, marginBottom: 3 }}>{group}</div>
          )}
          {list(props.items.filter((item) => item.group === group))}
        </div>
      ))}
    </div>
  )
}

/** Props of {@link Controls}. */
export interface ControlsProps {
  /** The controls: `NumberField`, `Toggle`, `Select`, `Choice` or any element. */
  readonly children?: ReactNode
  /** Names the group for assistive technology (`role="group"`); without it the row is a plain container. */
  readonly label?: string
  /**
   * The width the number fields, selects and choices below take unless they have their own `width`: pixels, a CSS
   * length, `'fill'` or `'auto'` (default 176 pixels times `--omai-control-scale`, so a row of fields and toggles looks even and follows the
   * scale; a number given here is literal pixels at any scale). A toggle keeps its natural width.
   */
  readonly controlWidth?: ControlWidth
  readonly className?: string
  readonly style?: CSSProperties
}

/**
 * A row for a figure's controls: a wrapping flex row with a consistent gap (12px across, 12px between rows), the
 * controls aligned along their bottom so a field and a toggle share a baseline-ish line. The number fields, selects and choices in
 * it are 176 pixels wide (times the control scale) unless `controlWidth` or their own `width` says otherwise.
 *
 * @param props - The controls and an optional group name.
 * @returns The row.
 * @index function React component: a wrapping row of controls: `<Controls><NumberField .../><Toggle .../></Controls>`
 * @example
 * ```tsx
 * import { Controls, NumberField, Toggle } from 'omai-render/react'
 * const row = (
 *   <Controls label="Model">
 *     <NumberField label="k" value={3} onChange={() => {}} min={1} width={176} />
 *     <Toggle label="log scale" value={false} onChange={() => {}} />
 *   </Controls>
 * )
 * ```
 */
export function Controls(props: ControlsProps): ReactElement {
  return (
    <div
      {...(props.label === undefined ? {} : { role: 'group', 'aria-label': props.label })}
      className={props.className}
      style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'flex-end', gap: 12, ...props.style }}
    >
      <ControlWidthContext.Provider
        value={props.controlWidth === undefined ? DEFAULT_CONTROL_WIDTH : props.controlWidth}
      >
        {props.children}
      </ControlWidthContext.Provider>
    </div>
  )
}
