import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { MathText } from '../MathText.tsx'
import { MathProvider } from '../MathView.tsx'
import { Choice } from './Choice.tsx'
import { dropdownWidth, fitsSideBySide } from './options.ts'
import { Select } from './Select.tsx'

const noop = (): void => {}

describe('the sizing of choices', () => {
  it('keeps short labels side by side', () => {
    expect(fitsSideBySide(['banana', 'two modes'])).toBe(true)
    expect(fitsSideBySide(['one shared start', 'spread across the plane'])).toBe(false)
    expect(fitsSideBySide(['abcdefghijk'])).toBe(false)
    expect(fitsSideBySide(['abcdefgh', 'abcdefgh', 'abc'])).toBe(false)
    // TeX counts as what it typesets.
    expect(fitsSideBySide([String.raw`$\gamma$ = 1`, String.raw`$\gamma$ = 10`])).toBe(true)
  })

  it('widens a dropdown with its longest label', () => {
    expect(dropdownWidth(['abcdefghij'])).toBeUndefined()
    expect(dropdownWidth(['abcdefghijk'])).toBe('auto')
    expect(dropdownWidth(['x'.repeat(41)])).toBe('fill')
  })

  it('draws a Choice of long labels as a dropdown with arrows', () => {
    const options = [{ value: 'a', label: 'spread across the plane' }]
    const html = renderToStaticMarkup(<Choice label="start" value="a" options={options} onChange={noop} />)
    expect(html).not.toContain('radiogroup')
    expect(html).toContain('>spread across the plane</option>')
    expect(html).toContain('aria-label="Next option"')
  })

  it('draws a Choice of short labels as segments', () => {
    const html = renderToStaticMarkup(<Choice label="mode" value="a" options={['a', 'b']} onChange={noop} />)
    expect(html).toContain('role="radiogroup"')
  })
})

describe('TeX in control labels', () => {
  it('typesets segments and labels, and writes native options plainly', () => {
    const options = [{ value: 'a', label: String.raw`$\gamma_I$` }]
    const html = renderToStaticMarkup(
      <>
        <Choice label="$x_i$" value="a" options={options} onChange={noop} />
        <Select label="b" value="a" options={[{ value: 'a', label: '$x^2$' }]} onChange={noop} />
      </>,
    )
    expect(html).not.toContain('$')
    expect(html).toContain('<sub><i>I</i></sub>')
    expect(html).toContain('>x²</option>')
  })

  it('uses the macros of an enclosing MathProvider', () => {
    const html = renderToStaticMarkup(
      <MathProvider macros={{ '\\myset': String.raw`\mathcal{X}` }}>
        <MathText>{String.raw`$\xvec \in \myset$`}</MathText>
      </MathProvider>,
    )
    expect(html).toBe('<span><b>x</b> ∈ 𝒳</span>')
  })

  it("opens the library's list where a native one could not draw a subscript", () => {
    const select = (label: string): string =>
      renderToStaticMarkup(<Select label="s" value="a" options={[{ value: 'a', label }]} onChange={noop} />)
    expect(select(String.raw`$\gamma_I$`)).toContain('aria-haspopup="listbox"')
    expect(select(String.raw`$\gamma_I$`)).toContain('<sub><i>I</i></sub>')
    expect(select('$x^2$')).toContain('<select')
  })

  it('leaves plain strings and nodes alone', () => {
    const html = renderToStaticMarkup(
      <p>
        <MathText>plain</MathText>
        <MathText>
          <b>node</b>
        </MathText>
      </p>,
    )
    expect(html).toBe('<p>plain<b>node</b></p>')
  })
})
