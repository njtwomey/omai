/**
 * The page a figure is drawn on: an SVG document with a white background, and panels that hold a chart (an ECharts
 * option from `omai-render`) or a scene under a heading. The text uses a generic font stack, so a figure reads the same
 * on GitHub as in a browser; everything is plain SVG (no foreign objects).
 */

import { isScene } from 'omai-engine/scene'
import { figure, type Figure as RenderFigure } from 'omai-render/figure'
import { chartToSvg, sceneToSvg } from 'omai-render/svg'
import { createContext, type ReactElement, type ReactNode, useContext } from 'react'
import { inkOf, type Mode, paperOf } from './colours.ts'

/** The colour mode the panels of a figure draw in (set by `Figure`). */
const ModeContext = createContext<Mode>('light')

const FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

/** A chart option (what `stillOf` and the chart builders return) or a scene. */
export type Still = unknown

/** A short decimal hash of a text (FNV-1a, 32 bits). */
function hashOf(text: string): string {
  let h = 0x811c9dc5
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193)
  return (h >>> 0).toString()
}

/**
 * A chart option or scene as SVG text, on white. `chartToSvg` names the clip paths and classes of every chart `zr0-...`,
 * so two panels on one page (a figure, or the site's page of an example) would share the id `zr0-c0` and every panel
 * would be clipped to the first panel's plotting box. Each chart's names take a hash of its own text instead: the same
 * drawing gets the same names, two drawings different ones.
 */
export function svgOf(still: Still, width: number, height: number, mode: Mode = 'light'): string {
  if (isScene(still)) {
    // A scene larger than its panel is shrunk to fit it (one wider or taller would run over the next panel).
    const scale = Math.min(1, width / still.width, height / still.height)
    return sceneToSvg(still, { mode, width: still.width * scale, height: still.height * scale })
  }
  const option = { ...(still as Parameters<typeof chartToSvg>[0]), backgroundColor: paperOf(mode) }
  const svg = chartToSvg(option, { width, height, mode })
  const own = `zr${hashOf(svg)}-`
  return svg.replace(/\bzr0-/g, own)
}

/**
 * The figure a chart is built for when it goes into a panel of `width` by `height`: built at the panel's own size,
 * it keeps its type size and fills the panel (a chart built for another size is scaled to fit, smaller).
 */
export function panelFigure(width: number, height: number, mode: Mode = 'light'): RenderFigure {
  return figure({ width, height, mode })
}

/** The page: `width` by `height` pixels, in the colour of the mode (white in light); its panels draw in the same mode. */
export function Figure(props: {
  width: number
  height: number
  title: string
  children: ReactNode
  mode?: Mode
}): ReactElement {
  const { width, height, mode = 'light' } = props
  return (
    <ModeContext.Provider value={mode}>
      <svg xmlns="http://www.w3.org/2000/svg" width={width} height={height} viewBox={`0 0 ${width} ${height}`}>
        <title>{props.title}</title>
        <rect width="100%" height="100%" fill={paperOf(mode)} />
        {props.children}
      </svg>
    </ModeContext.Provider>
  )
}

/** A chart or scene at a position, under an optional heading, in the mode of the figure it is on. */
export function Panel(props: {
  still: Still
  x?: number
  width: number
  height: number
  title?: string
}): ReactElement {
  const { x = 0, width, height, title } = props
  const mode = useContext(ModeContext)
  const top = title === undefined ? 0 : 26
  return (
    <>
      {title === undefined ? null : (
        <text
          x={x + width / 2}
          y={19}
          textAnchor="middle"
          fontFamily={FONT}
          fontSize={13}
          fontWeight={600}
          fill={inkOf(mode)}
        >
          {title}
        </text>
      )}
      <svg
        x={x}
        y={top}
        width={width}
        height={height}
        overflow="visible"
        // biome-ignore lint/security/noDangerouslySetInnerHtml: the chart is SVG text from our own renderer
        dangerouslySetInnerHTML={{ __html: svgOf(props.still, width, height, mode) }}
      />
    </>
  )
}

/** Panels side by side, `width` each, with headings. */
export function Row(props: {
  panels: readonly { title?: string; still: Still }[]
  width: number
  height: number
  alt: string
  mode?: Mode
}): ReactElement {
  const { panels, width, height } = props
  const heading = panels.some((p) => p.title !== undefined) ? 26 : 0
  return (
    <Figure
      width={width * panels.length}
      height={height + heading}
      title={props.alt}
      {...(props.mode === undefined ? {} : { mode: props.mode })}
    >
      {panels.map((p, i) => (
        <Panel
          key={p.title ?? i}
          x={i * width}
          width={width}
          height={height}
          {...(p.title === undefined ? {} : { title: p.title })}
          still={p.still}
        />
      ))}
    </Figure>
  )
}
