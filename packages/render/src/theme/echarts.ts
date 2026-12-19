/**
 * The ECharts themes of the light and dark colour modes: tab10 series colours, token-coloured text, axes, legends,
 * tooltips, visual maps and data zoom, with animation off so figures that update every frame do not tween, plus
 * `baseOption`, the base of every chart option.
 */

import { categoricalPalette } from './palettes.ts'
import { type ColourMode, type Tokens, tokens } from './tokens.ts'

/**
 * The name under which a mode's theme is registered with ECharts (`echarts.registerTheme(themeName(mode),
 * echartsTheme(mode))`, done once by `omai-render/react`'s `Chart`).
 *
 * @param mode - The colour mode.
 * @param variant - A name for a theme made from overridden tokens (`omai-dark-<variant>`); none for the standard one.
 * @returns `omai-light` or `omai-dark`.
 * @example
 * ```ts
 * import { themeName } from 'omai-render/theme'
 * themeName('dark') // => 'omai-dark'
 * themeName('light', 'a1') // => 'omai-light-a1'
 * ```
 */
export function themeName(mode: ColourMode, variant?: string): string {
  return variant === undefined ? `omai-${mode}` : `omai-${mode}-${variant}`
}

/**
 * The style of a cartesian axis in a theme: lines, labels, split lines and the axis pointer, without ticks.
 *
 * @param mode - The colour mode.
 * @param fontSize - The base font size in pixels (default 11).
 * @param t - The tokens to draw from (default the mode's own; a host's overridden ones otherwise).
 * @returns An ECharts axis style fragment.
 * @example
 * ```ts
 * import { axisStyle } from 'omai-render/theme'
 * axisStyle('light').splitLine.lineStyle.color // => '#e5e5e5'
 * ```
 */
export function axisStyle(
  mode: ColourMode,
  fontSize = 11,
  t: Tokens = tokens(mode),
): {
  readonly axisLine: { readonly show: boolean; readonly lineStyle: { readonly color: string } }
  readonly axisTick: { readonly show: boolean }
  readonly axisLabel: {
    readonly color: string
    readonly fontSize: number
    readonly fontFamily: string
    readonly hideOverlap: boolean
  }
  readonly splitLine: { readonly show: boolean; readonly lineStyle: { readonly color: string; readonly width: number } }
  readonly nameTextStyle: { readonly color: string; readonly fontSize: number; readonly fontFamily: string }
  readonly nameLocation: 'middle'
  readonly nameGap: number
  readonly axisPointer: {
    readonly lineStyle: { readonly color: string; readonly width: number; readonly type: 'dashed' }
    readonly label: {
      readonly backgroundColor: string
      readonly color: string
      readonly fontSize: number
      readonly fontFamily: string
    }
  }
} {
  return {
    axisLine: { show: true, lineStyle: { color: t.axis } },
    axisTick: { show: false },
    axisLabel: { color: t.muted, fontSize: fontSize - 1, fontFamily: t.font, hideOverlap: true },
    splitLine: { show: true, lineStyle: { color: t.grid, width: 1 } },
    nameTextStyle: { color: t.fgSecondary, fontSize, fontFamily: t.font },
    nameLocation: 'middle',
    nameGap: Math.round(fontSize * 2.5),
    axisPointer: {
      lineStyle: { color: t.muted, width: 1, type: 'dashed' },
      label: { backgroundColor: t.fgSecondary, color: t.bg, fontSize: fontSize - 1, fontFamily: t.font },
    },
  }
}

/**
 * The ECharts theme of a colour mode: tab10 series colours, token-coloured text, axes, legends, tooltips, visual maps
 * and data zoom, and no animation (figures that update every frame must not tween).
 *
 * @param mode - The colour mode.
 * @param t - The tokens to draw from (default the mode's own; `ThemeProvider`'s overridden ones in a themed host).
 * @returns A theme object for `echarts.registerTheme`.
 * @index function ECharts theme of a light or dark mode.
 * @example
 * ```ts
 * import { echartsTheme } from 'omai-render/theme'
 * echartsTheme('light').color[0] // => '#1f77b4'
 * ```
 */
export function echartsTheme(
  mode: ColourMode,
  t: Tokens = tokens(mode),
): {
  readonly color: readonly string[]
  readonly backgroundColor: string
  readonly [key: string]: unknown
} {
  const axis = axisStyle(mode, 11, t)
  // The series colours are tab10 unless a host has restyled the `tab0` to `tab9` tokens.
  const tabs = [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7, t.tab8, t.tab9]
  const base = tokens(mode)
  const restyled = tabs.some((c, i) => c !== base[`tab${i}` as 'tab0'])
  const cycle = categoricalPalette(mode)
  // Series labels are plain token-coloured text. A label with no colour of its own gets ECharts' automatic contrast
  // colour and a stroke to match (dark text with a white outline), which made the values on bars look embossed in dark
  // mode; a label that sets a colour of its own keeps it.
  const label = { color: t.fg, textBorderWidth: 0, textShadowBlur: 0 }
  const labelled = { label, emphasis: { label } }
  return {
    color: restyled ? tabs : cycle,
    backgroundColor: 'transparent',
    textStyle: { fontFamily: t.font, color: t.fg, fontSize: 11 },
    title: { textStyle: { color: t.fg, fontWeight: 600, fontSize: 13 }, subtextStyle: { color: t.muted } },
    legend: { textStyle: { color: t.fgSecondary }, inactiveColor: t.grid, pageTextStyle: { color: t.muted } },
    tooltip: tooltipStyle(mode, t),
    categoryAxis: { ...axis, splitLine: { show: false, lineStyle: axis.splitLine.lineStyle } },
    valueAxis: axis,
    logAxis: axis,
    timeAxis: axis,
    line: { symbol: 'none', lineStyle: { width: 2 }, ...labelled },
    scatter: { symbolSize: 7, ...labelled },
    bar: labelled,
    pie: labelled,
    heatmap: { label: { textBorderWidth: 0, textShadowBlur: 0 } },
    funnel: labelled,
    sankey: labelled,
    boxplot: labelled,
    candlestick: labelled,
    graph: labelled,
    tree: labelled,
    visualMap: { textStyle: { color: t.muted } },
    dataZoom: {
      textStyle: { color: t.muted },
      borderColor: t.grid,
      fillerColor: mode === 'dark' ? 'rgba(47,129,247,0.15)' : 'rgba(9,105,218,0.12)',
      handleStyle: { color: t.surface, borderColor: t.muted },
    },
    markLine: { lineStyle: { color: t.muted }, label: { color: t.fgSecondary, textBorderWidth: 0 } },
    markPoint: { label: { textBorderWidth: 0 } },
    // ECharts describes a chart to a screen reader from its title, series and axes (a view's `ariaOf` text wins).
    aria: { enabled: true },
    animation: false,
  }
}

function tooltipStyle(mode: ColourMode, t: Tokens): Record<string, unknown> {
  return {
    confine: true,
    backgroundColor: t.tooltip,
    borderColor: mode === 'dark' ? 'rgba(240,246,252,0.12)' : 'rgba(31,35,40,0.12)',
    textStyle: { color: t.fg, fontSize: 11, fontFamily: t.font },
    extraCssText: 'border-radius: 6px; box-shadow: 0 4px 14px rgba(0,0,0,0.10);',
  }
}

/**
 * The base of every chart option: transparent background, tab10, token-coloured text, tooltip and legend styling, and
 * no animation. Builders in `omai-render/charts` start from it, so options look right even without the registered
 * theme (in Node, slides and SVG export).
 *
 * @param mode - The colour mode.
 * @param fontSize - The base font size in pixels (default 11).
 * @returns An ECharts option fragment.
 * @example
 * ```ts
 * import { baseOption } from 'omai-render/theme'
 * baseOption('dark').animation // => false
 * ```
 */
export function baseOption(
  mode: ColourMode,
  fontSize = 11,
): {
  readonly backgroundColor: string
  readonly color: readonly string[]
  readonly animation: false
  readonly textStyle: Readonly<Record<string, unknown>>
  readonly tooltip: Readonly<Record<string, unknown>>
  readonly legend: Readonly<Record<string, unknown>>
} {
  const t = tokens(mode)
  return {
    backgroundColor: 'transparent',
    color: categoricalPalette(mode),
    animation: false,
    textStyle: { fontFamily: t.font, color: t.fg, fontSize },
    tooltip: tooltipStyle(mode, t),
    legend: {
      show: false,
      top: 0,
      right: 0,
      type: 'plain',
      icon: 'roundRect',
      itemWidth: 12,
      itemHeight: 3,
      itemGap: 10,
      textStyle: { color: t.fgSecondary, fontSize, fontFamily: t.font },
    },
  }
}
