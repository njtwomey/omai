import { palettes } from 'omai-engine/scene'
import { describe, expect, it } from 'vitest'
import { bars, cartesian } from '../charts/index.ts'
import { figure } from '../figure/index.ts'
import { chartToSvg } from '../svg/export.ts'
import { axisStyle, baseOption, echartsTheme, themeName } from './echarts.ts'
import {
  formatDuration,
  formatNumber,
  formatPercent,
  formatPower,
  formatTime,
  logTicks,
  niceNumber,
  niceStep,
  niceTicks,
  stepDecimals,
} from './format.ts'
import {
  categoricalColour,
  categoricalPalette,
  colourBlindCheck,
  colourDistance,
  colourScale,
  contrastRatio,
  divergingRamp,
  interpolateColours,
  mixColours,
  parseColour,
  relativeLuminance,
  sampleRamp,
  scaleFraction,
  sequentialRamp,
  simulateColourVision,
  tab10,
  toHex,
} from './palettes.ts'
import {
  cssText,
  cssVariables,
  isThemeToken,
  mappedVariables,
  paintRgba,
  resolvePaint,
  resolveTokenOverride,
  tokens,
  tokensWith,
  tokenVariables,
  tokenVariant,
} from './tokens.ts'

describe('tokens', () => {
  it('agree with the engine palettes for every scene token', () => {
    for (const mode of ['light', 'dark'] as const)
      for (const [k, v] of Object.entries(palettes[mode])) expect(tokens(mode)[k as 'fg']).toBe(v)
  })
  it('resolve paints and css variables', () => {
    expect(resolvePaint('accent', 'dark')).toBe(palettes.dark.accent)
    expect(resolvePaint('none')).toBe('none')
    expect(cssVariables('dark')['--wb-fg-secondary']).toBe(tokens('dark').fgSecondary)
    expect(cssText('dark')).toContain('--wb-tab9: #17becf;')
    expect(cssText('light')).toContain('--wb-tab9: #14a2b1;')
    expect(isThemeToken('grid')).toBe(true)
    expect(isThemeToken('toString')).toBe(false)
    expect(paintRgba('none')).toBeUndefined()
  })
  it('keep text readable on the background', () => {
    for (const mode of ['light', 'dark'] as const) {
      const t = tokens(mode)
      expect(contrastRatio(t.fg, t.bg)).toBeGreaterThan(10)
      expect(contrastRatio(t.muted, t.bg)).toBeGreaterThan(3)
    }
  })
})

describe('palettes', () => {
  it('reach 3:1 against the background in both modes, and stay as far apart under colour blindness', () => {
    for (const mode of ['light', 'dark'] as const)
      for (const c of categoricalPalette(mode)) expect(contrastRatio(c, tokens(mode).bg)).toBeGreaterThanOrEqual(3)
    const light = colourBlindCheck(categoricalPalette('light'))
    const dark = colourBlindCheck(categoricalPalette('dark'))
    const least = (r: typeof light): number => Math.min(r.normal, r.protanopia, r.deuteranopia, r.tritanopia)
    expect(least(light)).toBeGreaterThanOrEqual(least(dark) - 1e-9)
    expect(light.tritanopia).toBeGreaterThanOrEqual(10)
    expect(categoricalColour(1, 'light')).toBe('#e7730d')
    expect(categoricalColour(1)).toBe('#ff7f0e')
  })
  it('cycle tab10', () => {
    expect(tab10).toHaveLength(10)
    expect(categoricalColour(10)).toBe(tab10[0])
    expect(categoricalColour(-1)).toBe(tab10[9])
  })
  it('parse, print and mix colours', () => {
    expect(parseColour('#abc')).toEqual([170, 187, 204, 1])
    expect(toHex(parseColour('rgba(1, 2, 3, 0.5)'))).toBe('#01020380')
    expect(mixColours('#ff0000', '#0000ff', 0)).toBe('#ff0000')
    expect(() => parseColour('none')).toThrow()
  })
  it('interpolate ramps and scales', () => {
    expect(interpolateColours(['#000000', '#ffffff'], Number.NaN)).toBe('#000000')
    expect(interpolateColours(['#000000', '#ffffff'], 2)).toBe('#ffffff')
    expect(sampleRamp(sequentialRamp('viridis'), 9)).toEqual([...sequentialRamp('viridis')])
    expect(sampleRamp(['#000', '#fff'], 0)).toEqual([])
    const s = colourScale(divergingRamp(), [-1, 0, 1])
    expect(s(0)).toBe('#f7f7f7')
    expect(s(-1)).toBe('#2166ac')
    expect(scaleFraction(3, [3, 3])).toBe(0.5)
    expect(scaleFraction(-2, [-1, 0, 4])).toBe(0)
  })
  it('make sequential ramps lighten or darken monotonically', () => {
    for (const mode of ['light', 'dark'] as const)
      for (const name of ['viridis', 'magma', 'blues', 'greys'] as const) {
        const l = sequentialRamp(name, mode).map(relativeLuminance)
        const up = l.every((v, i) => i === 0 || v >= (l[i - 1] ?? 0))
        const down = l.every((v, i) => i === 0 || v <= (l[i - 1] ?? 0))
        expect(up || down).toBe(true)
      }
  })
  it('simulate colour vision and measure distinguishability', () => {
    expect(simulateColourVision('#000000', 'protanopia')).toBe('#000000')
    expect(colourDistance('#123456', '#123456')).toBe(0)
    const report = colourBlindCheck(tab10.slice(0, 4))
    expect(report.normal).toBeGreaterThan(report.deuteranopia)
    expect(report.worstPair[0]).toBeLessThan(report.worstPair[1])
    expect(colourBlindCheck(['#ff0000', '#00ff00'], 200).safe).toBe(false)
  })
})

describe('format', () => {
  it('formats numbers', () => {
    expect(formatNumber(0)).toBe('0')
    expect(formatNumber(-0)).toBe('0')
    expect(formatNumber(1 / 3)).toBe('0.3333')
    expect(formatNumber(-2, { unicodeMinus: true })).toBe('−2')
    expect(formatNumber(Number.NaN)).toBe('NaN')
    expect(formatNumber(Number.NEGATIVE_INFINITY)).toBe('−∞')
    expect(formatNumber(1e-7)).toBe('1e-7')
    expect(formatPower(1e5)).toBe('10⁵')
    expect(formatPower(-1)).toBe('-1')
    expect(formatPercent(Number.NaN)).toBe('NaN')
  })
  it('formats durations and times', () => {
    expect(formatDuration(12.5)).toBe('12.5 s')
    expect(formatDuration(7500)).toBe('2 h 5 min')
    expect(formatDuration(-0.5)).toBe('-500 ms')
    expect(formatTime(Date.UTC(2024, 0, 1, 1, 2, 3), 1000)).toBe('01:02:03')
  })
  it('finds nice ticks', () => {
    expect(niceNumber(0)).toBe(1)
    expect(niceTicks(5, 5).ticks.length).toBeGreaterThan(1)
    expect(niceTicks(10, 0).range).toEqual([0, 10])
    expect(niceTicks(Number.NaN, 1).ticks).toEqual([])
    const t = niceTicks(-0.37, 2.1)
    expect(t.range[0]).toBeLessThanOrEqual(-0.37)
    expect(t.range[1]).toBeGreaterThanOrEqual(2.1)
    expect(logTicks(-1, 10)).toEqual({ major: [], minor: [] })
    expect(logTicks(1e-10, 1e10).major.length).toBeLessThanOrEqual(8)
    expect(niceStep(0, 0)).toBe(1)
    expect(stepDecimals(2.5e-7)).toBe(8)
    expect(stepDecimals(0)).toBe(0)
  })
})

describe('echarts theme', () => {
  it('styles both modes from tokens', () => {
    expect(themeName('light')).toBe('omai-light')
    expect(echartsTheme('dark').backgroundColor).toBe('transparent')
    expect(axisStyle('dark', 14).nameTextStyle.fontSize).toBe(14)
    expect(baseOption('dark').color).toEqual(tab10)
    expect(baseOption('light').color).toEqual(categoricalPalette('light'))
    // ECharts describes every chart to a screen reader unless a view gives its own text.
    expect(echartsTheme('light')['aria']).toEqual({ enabled: true })
  })

  it('draws the values on bars as plain token-coloured text, with no outline (the embossed labels of dark mode)', () => {
    for (const mode of ['light', 'dark'] as const) {
      const option = cartesian([bars(['a', 'b'], [{ name: 'n', values: [0.378, 0.46] }], { labels: true, mode })], {
        mode,
        figure: figure({ width: 400, height: 300 }),
      })
      const svg = chartToSvg(option as never, { width: 400, height: 300, mode })
      const labels = (svg.match(/<text[^>]*>[^<]*<\/text>/g) ?? []).filter((x) => x.includes('>0.378<'))
      expect(labels).toHaveLength(1)
      expect(labels[0]).toContain(`fill="${tokens(mode).fg}"`)
      expect(labels[0]).not.toContain('stroke=')
    }
  })
})

describe('token overrides', () => {
  it('resolve an object, a per-mode pair and a function to the patch of a mode', () => {
    expect(resolveTokenOverride({ accent: '#111' }, 'dark')).toEqual({ accent: '#111' })
    expect(resolveTokenOverride({ light: { accent: '#111' } }, 'dark')).toEqual({})
    expect(resolveTokenOverride({ light: { accent: '#111' }, dark: { accent: '#222' } }, 'dark')).toEqual({
      accent: '#222',
    })
    expect(resolveTokenOverride((m) => ({ fg: m }), 'light')).toEqual({ fg: 'light' })
  })

  it('merge over the mode tokens, later over earlier, skipping undefined, keeping the mode', () => {
    expect(tokensWith('dark')).toBe(tokens('dark'))
    expect(tokensWith('dark', undefined, {})).toBe(tokens('dark'))
    const t = tokensWith('dark', { accent: '#111', fg: '#222' }, { accent: '#333' })
    expect([t.mode, t.accent, t.fg, t.bg]).toEqual(['dark', '#333', '#222', tokens('dark').bg])
  })

  it('write variables from a token object, all or some, and from a host mapping', () => {
    const t = tokensWith('light', { accent: '#7c3aed' })
    expect(tokenVariables(t)).toEqual({ ...cssVariables('light'), '--wb-accent': '#7c3aed' })
    expect(tokenVariables(t, ['accent', 'fg'])).toEqual({ '--wb-accent': '#7c3aed', '--wb-fg': tokens('light').fg })
    expect(mappedVariables({ fgSecondary: '--muted', tab3: 'red' }, 'x')).toEqual({
      '--x-fg-secondary': 'var(--muted)',
      '--x-tab3': 'red',
    })
    expect(mappedVariables({ fg: '' })).toEqual({})
  })

  it('name how tokens differ from the standard ones', () => {
    expect(tokenVariant(tokens('light'))).toBeUndefined()
    expect(tokenVariant(tokensWith('light', {}))).toBeUndefined()
    const a = tokenVariant(tokensWith('light', { accent: '#111' }))
    expect(a).toMatch(/^[0-9a-z]+$/)
    expect(tokenVariant(tokensWith('light', { accent: '#111' }))).toBe(a)
    expect(tokenVariant(tokensWith('light', { accent: '#222' }))).not.toBe(a)
  })

  it('make the ECharts theme from them, and keep tab10 unless a tab colour changed', () => {
    const t = tokensWith('dark', { fg: '#123456', tooltip: '#abcdef' })
    const theme = echartsTheme('dark', t)
    expect((theme['textStyle'] as { color: string }).color).toBe('#123456')
    expect((theme['tooltip'] as { backgroundColor: string }).backgroundColor).toBe('#abcdef')
    expect(theme.color).toBe(echartsTheme('dark').color)
    expect(echartsTheme('dark', tokensWith('dark', { tab2: '#00ff00' })).color[2]).toBe('#00ff00')
    expect(themeName('dark', 'x1')).toBe('omai-dark-x1')
    expect(axisStyle('dark', 11, t).axisLabel.color).toBe(t.muted)
  })
})
