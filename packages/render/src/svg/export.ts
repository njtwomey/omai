/**
 * Whole-figure export: ECharts options drawn to SVG text by ECharts' server-side renderer, charts and HTML parts
 * (labels, typeset maths) composed into one SVG document, SVG rasterised to a canvas, a PNG or RGBA pixels in the
 * browser, and export sizes for the page and for 1920 by 1080 slides.
 */

import type { EChartsCoreOption } from 'echarts/core'
import { OmaiError } from 'omai-engine/base'
import type { Pixels } from 'omai-engine/scene'
import { textWidth } from '../charts/_header.ts'
import { echartsCore } from '../charts/echarts-core.ts'
import { typesetSvg } from '../charts/typeset.ts'
import type { Figure } from '../figure/figure.ts'
import type { MathMacros } from '../maths/inline.ts'
import { type BuiltSize, builtMode, builtSize } from '../theme/_built.ts'
import { themeName } from '../theme/echarts.ts'
import { type ColourMode, tokens } from '../theme/tokens.ts'
import { escapeXml } from './svg.ts'

/**
 * An ECharts option drawn to SVG text by ECharts' server-side renderer: the same chart as on the page, in Node or the
 * browser, for export, slides and blog posts. The chart is drawn in the mode it was built in (a builder of
 * `omai-render` notes it: its colours were resolved in that mode, so the theme and the background follow them); an
 * option written by hand is drawn in `size.mode`, by default the site's dark theme. With `background: true` the
 * background is painted in the mode's background colour (a chart to stand alone; a page that sets charts on its own
 * background leaves it off). A chart whose boxes a builder pinned in pixels (`cartesian`, `subplots`, a figure spec) is
 * drawn at the size it was laid out for and scaled to fit the box, centred (its axes, ticks and labels stay inside the
 * picture); the background, when painted, fills the whole box.
 *
 * @param option - The option.
 * @param size - Width and height in pixels, the colour mode for an option of no known mode (default dark), whether to
 *   paint the background (default false), and extra TeX macros for the option's text (over the shared registry).
 * @returns The SVG text.
 * @index function A chart to SVG text: `chartToSvg(option, { width, height })`.
 * @example
 * ```ts
 * import { lineChart } from 'omai-render/charts'
 * import { chartToSvg } from 'omai-render/svg'
 * chartToSvg(lineChart([{ y: [1, 2] }]), { width: 320, height: 200 }).startsWith('<svg') // => true
 * ```
 */
export function chartToSvg(
  option: EChartsCoreOption,
  size: {
    readonly width: number
    readonly height: number
    readonly mode?: ColourMode
    readonly background?: boolean
    readonly macros?: MathMacros
  },
): string {
  const mode = builtMode(option) ?? size.mode ?? 'dark'
  const built = builtSize(option)
  const at = built ?? size
  const echarts = echartsCore()
  measureWithoutCanvas(echarts)
  const chart = echarts.init(null, themeName(mode), {
    renderer: 'svg',
    ssr: true,
    width: at.width,
    height: at.height,
  })
  try {
    const svg = stableNames(
      typesetSvg(
        option,
        (set) => {
          chart.setOption({
            ...set,
            animation: false,
            ...(size.background === true ? { backgroundColor: tokens(mode).bg } : {}),
          })
          return chart.renderToSVGString()
        },
        size.macros === undefined ? {} : { macros: size.macros },
      ),
    )
    if (built === undefined || (built.width === size.width && built.height === size.height)) return svg
    return fitted(svg, built, size, size.background === true ? tokens(mode).bg : undefined)
  } finally {
    chart.dispose()
  }
}

// ECharts measures text with a canvas. With none (Node, or a test page with no canvas), zrender falls back to the
// widths of a narrow sans-serif, about a tenth short of the theme's Inter: a legend placed by them ran its entries into
// one another ("population (replicator)" measured 107 px against the 117 px it takes). Without a canvas, text is
// measured as the figure's own layout measures it (`textWidth`, which places the header and wraps the legend); with
// one, the canvas measures it. Set once, before ECharts caches a width.
let measuring = false
function measureWithoutCanvas(echarts: ReturnType<typeof echartsCore>): void {
  if (measuring) return
  measuring = true
  if (typeof document !== 'undefined' && document.createElement('canvas').getContext('2d') !== null) return
  echarts.setPlatformAPI({
    measureText: (text: string, font?: string) => {
      const size = Number(/(\d+(?:\.\d+)?)px/.exec(font ?? '')?.[1] ?? 12)
      if (/mono/.test(font ?? '')) return { width: 0.6 * size * text.length }
      // A CJK character is an em wide, as in zrender's own fallback: zrender takes the width of one ('国') for the
      // height of a line, and so for where it puts text against its anchor.
      const chars = [...text]
      const cjk = (c: string): boolean => (c.codePointAt(0) ?? 0) >= 0x2e80
      return { width: textWidth(chars.filter((c) => !cjk(c)).join(''), size) + chars.filter(cjk).length * size }
    },
  })
}

// A drawing made at its built size shown in a box of another: the root keeps the box's width and height, and its view
// box is the drawing grown on one side to the box's aspect and centred, so the drawing is scaled by one factor and
// nothing is cut. A background, when painted, covers the whole view box (ECharts' own covers only the drawing).
function fitted(svg: string, built: BuiltSize, box: BuiltSize, background: string | undefined): string {
  const s = Math.min(box.width / built.width, box.height / built.height)
  const round = (v: number): number => Math.round(v * 1000) / 1000
  const vw = round(box.width / s)
  const vh = round(box.height / s)
  const x0 = round((built.width - vw) / 2)
  const y0 = round((built.height - vh) / 2)
  return svg.replace(/^<svg\b[^>]*>/, (root) => {
    const tag = root
      .replace(/ width="[^"]*"/, ` width="${box.width}"`)
      .replace(/ height="[^"]*"/, ` height="${box.height}"`)
      .replace(/ viewBox="[^"]*"/, ` viewBox="${x0} ${y0} ${vw} ${vh}"`)
    const back =
      background === undefined
        ? ''
        : `<rect x="${x0}" y="${y0}" width="${vw}" height="${vh}" fill="${escapeXml(background)}"></rect>`
    return `${tag}${back}`
  })
}

// ECharts' renderer names the classes and clip paths of an SVG with counters that run on from one chart to the next
// (`zr0-cls-0` in the first, `zr1-cls-5` in the second), so the same option drew to different text each time. Renamed
// in the order they first appear, the names depend on the drawing alone, and a name and its uses stay paired.
function stableNames(svg: string): string {
  const names = new Map<string, string>()
  const counts = new Map<string, number>()
  return svg.replace(/\bzr\d+-([a-z]+)(-?)(\d+)\b/g, (name: string, kind: string, dash: string) => {
    const known = names.get(name)
    if (known !== undefined) return known
    const n = counts.get(kind) ?? 0
    counts.set(kind, n + 1)
    const next = `zr0-${kind}${dash}${n}`
    names.set(name, next)
    return next
  })
}

/** One part of a composed figure: SVG text (a chart) or HTML (a label, typeset maths) placed in a box. */
export interface FigurePart {
  readonly x: number
  readonly y: number
  readonly width: number
  readonly height: number
  readonly svg?: string
  readonly html?: string
}

/**
 * Compose parts into one SVG document of a given size: SVG parts are nested at their positions, HTML parts go into
 * foreign objects (centred in their boxes). The whole figure, not one panel, is what exports.
 *
 * @param width - The figure's width.
 * @param height - The figure's height.
 * @param parts - The parts.
 * @param options - Background colour.
 * @returns The SVG text.
 * @index function Charts and labels in one SVG document: `composeSvg(width, height, parts)`.
 * @example
 * ```ts
 * import { composeSvg } from 'omai-render/svg'
 * composeSvg(100, 50, [{ x: 0, y: 0, width: 50, height: 50, html: '<b>a</b>' }], { background: '#fff' }).includes('foreignObject') // => true
 * ```
 */
export function composeSvg(
  width: number,
  height: number,
  parts: readonly FigurePart[],
  options: { readonly background?: string } = {},
): string {
  const body = parts
    .map((p) => {
      if (p.svg !== undefined) {
        // Nest the part's own <svg> at its position, dropping any XML declaration.
        const inner = p.svg.replace(/^<\?xml[^>]*>\s*/, '')
        return `<svg x="${p.x}" y="${p.y}" width="${p.width}" height="${p.height}" overflow="visible">${inner}</svg>`
      }
      if (p.html !== undefined)
        return `<foreignObject x="${p.x}" y="${p.y}" width="${p.width}" height="${p.height}"><div xmlns="http://www.w3.org/1999/xhtml" style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;text-align:center">${p.html}</div></foreignObject>`
      return ''
    })
    .join('')
  const back =
    options.background === undefined ? '' : `<rect width="100%" height="100%" fill="${escapeXml(options.background)}"/>`
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">${back}${body}</svg>`
}

/**
 * SVG text as a `data:image/svg+xml` URL.
 *
 * @param svg - The SVG text.
 * @returns The data URL.
 * @example
 * ```ts
 * import { svgDataUrl } from 'omai-render/svg'
 * svgDataUrl('<svg/>') // => 'data:image/svg+xml;charset=utf-8,%3Csvg%2F%3E'
 * ```
 */
export function svgDataUrl(svg: string): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`
}

/**
 * Draw SVG text onto a new canvas in the browser (through an image), at a pixel ratio, on a background.
 *
 * @param svg - The SVG text.
 * @param width - Width in CSS pixels.
 * @param height - Height in CSS pixels.
 * @param options - Pixel ratio (default 2) and background colour.
 * @returns A promise of the canvas.
 * @throws OmaiError with code `not-implemented` outside a browser, and `value` when the SVG does not load.
 * @index function Draw SVG text on a canvas in the browser.
 */
export function svgToCanvas(
  svg: string,
  width: number,
  height: number,
  options: { readonly scale?: number; readonly background?: string } = {},
): Promise<HTMLCanvasElement> {
  if (typeof document === 'undefined' || typeof Image === 'undefined')
    return Promise.reject(new OmaiError('not-implemented', 'svgToCanvas: needs a browser (canvas and Image)'))
  const scale = options.scale ?? 2
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => {
      const canvas = document.createElement('canvas')
      canvas.width = Math.max(1, Math.round(width * scale))
      canvas.height = Math.max(1, Math.round(height * scale))
      const ctx = canvas.getContext('2d')
      if (ctx === null) {
        reject(new OmaiError('not-implemented', 'svgToCanvas: no 2-D canvas'))
        return
      }
      if (options.background !== undefined) {
        ctx.fillStyle = options.background
        ctx.fillRect(0, 0, canvas.width, canvas.height)
      }
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
      resolve(canvas)
    }
    img.onerror = () => reject(new OmaiError('value', 'svgToCanvas: the SVG did not load as an image'))
    img.src = svgDataUrl(svg)
  })
}

/**
 * Rasterise SVG text to a PNG data URL in the browser (through an image and a canvas), at a pixel ratio for sharp
 * slides.
 *
 * @param svg - The SVG text.
 * @param width - Width in CSS pixels.
 * @param height - Height in CSS pixels.
 * @param options - Pixel ratio (default 2) and background colour.
 * @returns A promise of the PNG data URL.
 * @throws OmaiError with code `not-implemented` outside a browser.
 * @index function SVG text to a PNG data URL in a browser: `svgToPng(svg, width, height)`.
 */
export async function svgToPng(
  svg: string,
  width: number,
  height: number,
  options: { readonly scale?: number; readonly background?: string } = {},
): Promise<string> {
  const canvas = await svgToCanvas(svg, width, height, options)
  return canvas.toDataURL('image/png')
}

/**
 * Rasterise SVG text to RGBA pixels in the browser (for animation frames, GIF and video export).
 *
 * @param svg - The SVG text.
 * @param width - Width in CSS pixels.
 * @param height - Height in CSS pixels.
 * @param options - Pixel ratio (default 1) and background colour.
 * @returns A promise of the pixels.
 * @throws OmaiError with code `not-implemented` outside a browser; a `SecurityError` where the browser taints
 * canvases drawn from SVG with foreign objects.
 *
 * @index function SVG text to RGBA pixels in a browser: `svgToPixels(svg, width, height)`.
 */
export async function svgToPixels(
  svg: string,
  width: number,
  height: number,
  options: { readonly scale?: number; readonly background?: string } = {},
): Promise<Pixels> {
  const canvas = await svgToCanvas(svg, width, height, { scale: 1, ...options })
  const ctx = canvas.getContext('2d') as CanvasRenderingContext2D
  const data = ctx.getImageData(0, 0, canvas.width, canvas.height)
  return { width: canvas.width, height: canvas.height, rgba: data.data }
}

/**
 * Export sizes for a figure per destination: its own size for the page, and for slides the full width of a 1920 by
 * 1080 slide at the figure's aspect (capped at the slide's height).
 *
 * @param fig - The figure.
 * @param target - `page` (default), `blog` (1440 wide) or `slide`.
 * @returns The width, height and the pixel ratio to render at from the figure's size.
 * @index function Export size of a figure for a page, blog or slide: `exportSize(fig, 'slide')`.
 * @example
 * ```ts
 * import { exportSize } from 'omai-render/svg'
 * import { figure } from 'omai-render/figure'
 * exportSize(figure(), 'slide') // => { width: 1728, height: 1080, scale: 2.7 }
 * ```
 */
export function exportSize(
  fig: Figure,
  target: 'page' | 'blog' | 'slide' = 'page',
): { readonly width: number; readonly height: number; readonly scale: number } {
  if (target === 'page') return { width: fig.width, height: fig.height, scale: 1 }
  const maxW = target === 'slide' ? 1920 : 1440
  const maxH = target === 'slide' ? 1080 : Number.POSITIVE_INFINITY
  const width = Math.min(maxW, maxH * fig.aspect)
  return {
    width: Math.round(width),
    height: Math.round(width / fig.aspect),
    scale: Math.round((width / fig.width) * 1000) / 1000,
  }
}
