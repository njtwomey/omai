import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { chartToSvg } from '../svg/export.ts'
import { bars } from './bars.ts'
import { lines } from './lines.ts'
import { cartesian } from './plot.ts'
import { typesetOption } from './typeset.ts'

const gamma = String.raw`weight $\gamma_I$`

describe('typesetOption', () => {
  it('returns an option without maths as it is', () => {
    const option = {
      title: { text: 'costs $5' },
      xAxis: { name: 'x' },
      series: [{ type: 'line', name: 'a', data: [[0, 1]], label: { show: true } }],
    }
    expect(typesetOption(option)).toBe(option)
  })

  it('sets titles and axis names as rich text and keeps series names', () => {
    const option = cartesian([lines([{ name: gamma, x: [0, 1], y: [0, 1] }])], {
      title: gamma,
      x: { label: '$x_i$' },
    })
    const set = typesetOption(option) as unknown as {
      title: { text: string; textStyle: { rich: Record<string, unknown> } }
      xAxis: { name: string }[]
      series: { name: string }[]
      legend: { formatter: (name: string) => string }
      tooltip: { formatter: (params: unknown) => string }
    }
    expect(set.title.text).toBe('weight {mi|γ}{mi_d|I}')
    expect(set.title.textStyle.rich['mi_d']).toMatchObject({ fontStyle: 'italic', verticalAlign: 'bottom' })
    expect(set.xAxis[0]?.name).toBe('{mi|x}{mi_d|i}')
    expect(set.series[0]?.name).toBe(gamma)
    expect(set.legend.formatter(gamma)).toBe('weight {mi|γ}{mi_d|I}')
    const tip = set.tooltip.formatter([{ seriesName: gamma, value: [7, 3], encode: { x: [0], y: [1] }, axisDim: 'x' }])
    expect(tip).toContain('<i>γ</i><sub><i>I</i></sub>')
    expect(tip).toContain('<b>3</b>')
  })
})

describe('TeX in an exported SVG', () => {
  const size = { width: 480, height: 300 }

  it('uses the shared macros and the ones it is given', () => {
    const option = cartesian([lines([{ name: 'a', x: [0, 1], y: [0, 1] }])], {
      title: String.raw`$\xvec \in \myset$`,
    })
    const svg = chartToSvg(option, { ...size, macros: { '\\myset': String.raw`\mathcal{X}` } })
    expect(svg).toContain('<tspan font-weight="bold">x</tspan> ∈ 𝒳')
    expect(typesetOption({ title: { text: String.raw`$\xvec$` } }).title.text).toBe('{mb|x}')
  })

  it('draws each label as one text with tspans', () => {
    const curves = [
      { name: gamma, x: [0, 1], y: [0, 1] },
      { name: 'b', x: [0, 1], y: [1, 0] },
    ]
    const svg = chartToSvg(
      cartesian([lines(curves)], {
        figure: figure(),
        title: String.raw`$\tau_b$`,
        x: { label: '$x_i$' },
      }),
      size,
    )
    expect(svg).not.toContain('$')
    expect(svg).toContain('>weight <tspan font-style="italic">γ</tspan>')
    expect(svg).toMatch(
      /<tspan font-style="italic">τ<\/tspan><tspan font-style="italic" style="font-size:[\d.]+px" dy=/,
    )
  })

  it('draws category labels, and leaves the same letters written plainly', () => {
    const svg = chartToSvg(cartesian([bars(['$x$', 'x'], [1, 2])]), size)
    expect(svg.match(/<tspan font-style="italic">x<\/tspan>/g)).toHaveLength(1)
    expect(svg).toContain('>x</text>')
  })

  it('does not change the SVG of a chart without maths', () => {
    const option = cartesian([lines([{ name: 'a', x: [0, 1], y: [0, 1] }])], { title: 'costs $5' })
    expect(chartToSvg(option, size)).toContain('>costs $5</text>')
  })
})
