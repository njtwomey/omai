import { describe, expect, it } from 'vitest'
import { lineChart } from '../charts/index.ts'
import { figure } from '../figure/figure.ts'
import { specToECharts } from '../spec/echarts.ts'
import { figureSpec, lineMark } from '../spec/spec.ts'
import { builtMode } from '../theme/_built.ts'
import { tokens } from '../theme/tokens.ts'
import { chartToSvg } from './export.ts'

// R6: a chart's colour mode is fixed when it is built; an export draws it in that mode, whatever it is asked.
describe('the colour mode of an export', () => {
  const dark = specToECharts(
    figureSpec({
      figure: figure({ width: 200, height: 120, mode: 'dark' }),
      panels: [{ id: 'p', marks: [lineMark({ y: [1, 2] })] }],
    }),
  )

  it('is noted on the option by the builders, and survives a copy', () => {
    expect(builtMode(dark)).toBe('dark')
    expect(builtMode({ ...dark, animation: false })).toBe('dark')
    expect(builtMode(lineChart([{ y: [1, 2] }]))).toBe('dark')
    expect(builtMode(lineChart([{ y: [1, 2] }], { mode: 'light' }))).toBe('light')
    expect(JSON.stringify(dark)).not.toContain('built-mode')
  })

  it('draws a chart in the mode it was built in, and a hand-written option dark by default', () => {
    const svg = chartToSvg(dark, { width: 200, height: 120, mode: 'light', background: true })
    expect(svg).toContain(tokens('dark').bg)
    expect(svg).not.toContain(`fill="${tokens('light').bg}"`)
    const raw = chartToSvg(
      { xAxis: { type: 'value' }, yAxis: { type: 'value' }, series: [] },
      { width: 100, height: 80, background: true },
    )
    expect(raw).toContain(tokens('dark').bg)
    const plain = chartToSvg(lineChart([{ y: [1, 2] }]), { width: 100, height: 80 })
    expect(plain).not.toContain(tokens('light').bg)
  })
})
