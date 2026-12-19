/**
 * The React component for an ECharts option: `Chart` draws it themed for the colour mode, resizes with its container,
 * disposes on unmount, forwards events, connects chart groups and answers colour-bar selections.
 */

import type { SeriesOption } from 'echarts'
import type { EChartsCoreOption, ECharts as EChartsInstance } from 'echarts/core'
import type { Pixels } from 'omai-engine/scene'
import { type CSSProperties, type ReactElement, useEffect, useRef, useState } from 'react'
import { reencodeImages } from '../charts/matrices.ts'
import { colourSelection, type ImageEncoder } from '../charts/selection.ts'
import { typesetOption } from '../charts/typeset.ts'
import type { Figure } from '../figure/figure.ts'
import { type MathMacros, plainText } from '../maths/inline.ts'
import { pngDataUrl } from '../svg/png.ts'
import { echartsTheme, themeName } from '../theme/echarts.ts'
import type { ColourMode } from '../theme/tokens.ts'
import { useMathMacros } from './_math-settings.ts'
import { loadEcharts } from './echarts.ts'
import { useFrameSize } from './FigureFrame.tsx'
import { usePixelRatio } from './pixel-ratio.tsx'
import { type OmaiState, STATE_ATTRIBUTE } from './settled.ts'
import { useChartTheme } from './theme.tsx'

// The ECharts themes made from a host's overridden tokens, registered once each (the standard two are registered with the core).
const registeredThemes = new Set<string>()
function registerOverriddenTheme(
  echarts: ReturnType<typeof loadEcharts>,
  theme: ReturnType<typeof useChartTheme>,
): void {
  if (theme.name === themeName(theme.mode) || registeredThemes.has(theme.name)) return
  registeredThemes.add(theme.name)
  echarts.registerTheme(theme.name, echartsTheme(theme.mode, theme.tokens))
}

/** An ECharts event handler: the event's parameters and the chart instance. */
export type ChartEventHandler = (params: unknown, chart: EChartsInstance) => void

// An image as a canvas (drawn at once, where a data URL would be decoded first and flicker: while dragging a colour bar
// handle, and at every step of a chart that updates live). One canvas per pixels object, so a replayed option reuses it.
const canvases = new WeakMap<Pixels, unknown>()
function canvasImage(pixels: Pixels): unknown {
  if (typeof document === 'undefined') return pngDataUrl(pixels)
  const known = canvases.get(pixels)
  if (known !== undefined) return known
  const canvas = document.createElement('canvas')
  canvas.width = pixels.width
  canvas.height = pixels.height
  const ctx = canvas.getContext('2d')
  if (ctx === null) return pngDataUrl(pixels)
  ctx.putImageData(new ImageData(new Uint8ClampedArray(pixels.rgba), pixels.width, pixels.height), 0, 0)
  canvases.set(pixels, canvas)
  return canvas
}

// The option as it is drawn: its TeX set as rich text, and for the canvas renderer its image series painted from
// canvases (see reencodeImages).
function forRenderer(written: EChartsCoreOption, renderer: 'canvas' | 'svg', macros: MathMacros): EChartsCoreOption {
  const option = typesetOption(written, { macros })
  const series = (option as { series?: unknown }).series
  if (renderer !== 'canvas' || !Array.isArray(series)) return option
  return { ...option, series: reencodeImages(series as SeriesOption[], canvasImage) } as EChartsCoreOption
}

interface AriaParts {
  readonly aria?: { readonly label?: { readonly description?: unknown } }
  readonly title?: unknown
}

// A text for a screen reader: the option's own description (`ariaOf` in the views), else the text of its title.
function textOf(option: EChartsCoreOption): string | undefined {
  const { aria, title } = option as AriaParts
  const description = aria?.label?.description
  if (typeof description === 'string' && description !== '') return description
  const texts = (Array.isArray(title) ? title : [title]).map((t) => (t as { text?: unknown } | undefined)?.text)
  return texts.find((t): t is string => typeof t === 'string' && t !== '')
}

// The option with the reader's own text as its description (ECharts writes the description to the chart's element).
function labelled(option: EChartsCoreOption, label: string | undefined, macros: MathMacros): EChartsCoreOption {
  if (label === undefined) return option
  const { aria } = option as AriaParts
  return {
    ...option,
    aria: { enabled: true, ...aria, label: { ...aria?.label, description: plainText(label, macros) } },
  } as EChartsCoreOption
}

/** Props of {@link Chart}. */
export interface ChartProps {
  /** The option, from a `omai-render/charts` builder or written by hand. */
  readonly option: EChartsCoreOption
  /** A figure giving the chart's fixed width and height (the builders' default figure is 640 by 400). */
  readonly figure?: Figure
  /** Width in pixels or a CSS length (default the figure's width, else 100%). */
  readonly width?: number | string
  /** Height in pixels (default the figure's height, else 400). */
  readonly height?: number
  /** Colour mode (default the {@link useColourMode} mode). */
  readonly mode?: ColourMode
  /** Canvas (default) or SVG rendering. */
  readonly renderer?: 'canvas' | 'svg'
  /**
   * The magnification the chart is shown at: its canvas is made at `devicePixelRatio x ratio`, so it stays sharp when the
   * host scales it up (above 1) and spares memory when it scales it down. Wins over the ambient value; without it the
   * chart takes an expanded {@link FigureFrame}'s scale times the {@link PixelRatioProvider} ratio, and when none is set
   * the instance is made at the browser's own ratio. The instance is made again when it changes. Nothing is clamped.
   * SVG charts (`renderer="svg"`) are vectors and ignore it.
   */
  readonly ratio?: number
  /** Event handlers by ECharts event name (`click`, `mouseover`, `datazoom`, ...). */
  readonly onEvents?: Readonly<Record<string, ChartEventHandler>>
  /** Called with the instance after it is created (for `dispatchAction`, export and the like). */
  readonly onInit?: (chart: EChartsInstance) => void
  /**
   * What a screen reader says of the chart (default: the option's own description, else its title, else "Chart"). The
   * container is an image with this label; ECharts is told the same text, so it does not replace it with a generated one.
   */
  readonly label?: string
  /** Charts with the same group are connected: hover, tooltips and zoom are shared (`echarts.connect`). */
  readonly group?: string
  /**
   * Called with the chart's `data-omai-state` each time it changes: `preparing` when its instance is made (and again
   * if the instance is remade for another theme or renderer), `ready` after the first frame is drawn.
   */
  readonly onState?: (state: OmaiState) => void
  /** Merge new options into the old one instead of replacing it (default false: replace). */
  readonly merge?: boolean
  readonly className?: string
  readonly style?: CSSProperties
}

/**
 * An ECharts option as a live chart: themed for the colour mode, resized with its container, disposed on unmount, with
 * event handlers and connected groups. The area has a fixed size (from `figure`, or `width` and `height`), so content
 * never resizes it.
 *
 * Inside a {@link FigureFrame} it takes the frame's size by default, and the modal's size when the frame is expanded.
 *
 * The canvas is drawn at the pixel ratio `props.ratio` if given, else the expanded frame's scale (the modal magnifies
 * its content by a CSS transform) times the {@link PixelRatioProvider} ratio (each 1 when absent), all times the
 * browser's `devicePixelRatio`. With none of the three set no ratio is passed to ECharts. Not clamped; the host clamps.
 *
 * Its container carries `data-omai-state` for an exporter: `preparing` until ECharts has drawn the first frame (its
 * first `finished` event, after any entrance animation), then `ready`; it goes back to `preparing` only when the
 * instance is remade for another theme or renderer, and a later option does not change it. It is never `failed` (an
 * option ECharts cannot draw throws in the render). `waitForSettled` waits for it.
 *
 * @param props - The option, size, mode, renderer, events and group.
 * @returns The chart's container.
 * @index function React component: draw an ECharts option, themed and resized: `<Chart option={option} />`
 */
export function Chart(props: ChartProps): ReactElement {
  const { option, figure, renderer = 'canvas', onEvents, onInit, group, merge = false, label } = props
  const theme = useChartTheme(props.mode)
  const frame = useFrameSize()
  const ambient = usePixelRatio()
  // An explicit ratio wins; else the expanded frame's magnification (of content already drawn at the host's ratio) composes
  // with the host's own; with neither, ECharts keeps the browser's.
  const ratio =
    props.ratio ??
    (frame?.scale === undefined && ambient === undefined ? undefined : (frame?.scale ?? 1) * (ambient ?? 1))
  const ref = useRef<HTMLDivElement | null>(null)
  const [chart, setChart] = useState<EChartsInstance | null>(null)
  const [state, setState] = useState<OmaiState>('preparing')
  const onStateRef = useRef(props.onState)
  onStateRef.current = props.onState
  useEffect(() => {
    onStateRef.current?.(state)
  }, [state])
  const optionRef = useRef(option)
  optionRef.current = option
  const labelRef = useRef(label)
  labelRef.current = label
  // The TeX macros in force (a `MathProvider`'s over the shared ones) for the `$…$` of the option's text.
  const macros = useMathMacros()
  const macrosRef = useRef(macros)
  macrosRef.current = macros
  const onInitRef = useRef(onInit)
  onInitRef.current = onInit

  // Create the instance for a renderer and theme; recreate when either changes.
  useEffect(() => {
    const el = ref.current
    if (el === null) return
    const echarts = loadEcharts()
    registerOverriddenTheme(echarts, theme)
    // Magnified (a prop, a host's provider, an expanded frame): render at a pixel ratio to match, so the canvas stays sharp.
    const instance = echarts.init(el, theme.name, {
      renderer,
      ...(ratio === undefined ? {} : { devicePixelRatio: (globalThis.devicePixelRatio || 1) * ratio }),
    })
    // The first frame drawn is the first `finished` (a later one is no news): the figure is ready for an exporter.
    setState('preparing')
    const finished = (): void => {
      instance.off('finished', finished)
      setState('ready')
    }
    instance.on('finished', finished)
    const first = labelled(optionRef.current, labelRef.current, macrosRef.current)
    instance.setOption(forRenderer(first, renderer, macrosRef.current), { notMerge: true })
    onInitRef.current?.(instance)
    setChart(instance)
    const observer = typeof ResizeObserver === 'undefined' ? undefined : new ResizeObserver(() => instance.resize())
    observer?.observe(el)
    return () => {
      instance.off('finished', finished)
      observer?.disconnect()
      setChart(null)
      instance.dispose()
    }
  }, [theme, renderer, ratio])

  useEffect(() => {
    const next = labelled(option, label, macros)
    chart?.setOption(forRenderer(next, renderer, macros), { notMerge: !merge, lazyUpdate: true })
  }, [chart, option, merge, renderer, label, macros])

  // Colour bar selections: layers ECharts cannot recolour (images, baked cells) are repainted with the values outside
  // the selection dimmed, at most once per animation frame while a handle is dragged.
  useEffect(() => {
    if (chart === null) return
    const encode: ImageEncoder = renderer === 'svg' ? pngDataUrl : canvasImage
    let pending: unknown
    let frame: number | undefined
    const flush = (): void => {
      frame = undefined
      const update = colourSelection(optionRef.current, pending, encode)
      if (update !== undefined && !chart.isDisposed()) chart.setOption(update)
    }
    const onSelect = (params: unknown): void => {
      pending = params
      if (frame === undefined) frame = requestAnimationFrame(flush)
    }
    chart.on('datarangeselected', onSelect)
    return () => {
      // React runs the cleanup that disposes the instance first: calling it afterwards makes ECharts warn.
      if (!chart.isDisposed()) chart.off('datarangeselected', onSelect)
      if (frame !== undefined) cancelAnimationFrame(frame)
    }
  }, [chart, renderer])

  useEffect(() => {
    if (chart === null || onEvents === undefined) return
    const bound = Object.entries(onEvents).map(([name, handler]) => {
      const fn = (params: unknown): void => handler(params, chart)
      chart.on(name, fn)
      return [name, fn] as const
    })
    return () => {
      if (!chart.isDisposed()) for (const [name, fn] of bound) chart.off(name, fn)
    }
  }, [chart, onEvents])

  useEffect(() => {
    if (chart === null || group === undefined) return
    chart.group = group
    loadEcharts().connect(group)
    // ECharts connects the charts whose `group` matches: a chart whose group is removed or changed leaves the old one.
    return () => {
      if (!chart.isDisposed()) chart.group = ''
    }
  }, [chart, group])

  // Inside an expanded FigureFrame the modal's size wins; otherwise explicit sizes, then the figure, then the frame.
  const width = frame?.expanded === true ? frame.width : (props.width ?? figure?.width ?? frame?.width ?? '100%')
  const height = frame?.expanded === true ? frame.height : (props.height ?? figure?.height ?? frame?.height ?? 400)
  return (
    <div
      ref={ref}
      role="img"
      aria-label={plainText(label ?? textOf(option) ?? 'Chart', macros)}
      className={props.className}
      style={{ width, height, maxWidth: '100%', ...props.style }}
      data-omai-chart=""
      {...{ [STATE_ATTRIBUTE]: state }}
    />
  )
}
