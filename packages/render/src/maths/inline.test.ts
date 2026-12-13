import { describe, expect, it } from 'vitest'
import { hasMaths, mathRuns, mathSpans, mathTspans, plainText, writesPlainly } from './inline.ts'
import { macros } from './macros.ts'

describe('inline maths', () => {
  it('leaves text without maths as it is, dollars of money included', () => {
    for (const text of ['loss', 'costs $5 and $10', 'from $ to $', 'a $ sign']) {
      expect(hasMaths(text)).toBe(false)
      expect(mathRuns(text)).toEqual([{ text }])
    }
    expect(plainText(String.raw`price \$3`)).toBe('price $3')
  })

  it('sets letters italic with their subscripts and superscripts', () => {
    expect(mathRuns(String.raw`weight $\gamma_I$`)).toEqual([
      { text: 'weight ' },
      { text: 'γ', italic: true },
      { text: 'I', italic: true, script: ['sub'] },
    ])
    expect(mathRuns('$c_{k_i}^2$').map((r) => r.script)).toEqual([undefined, ['sub'], ['sub', 'sub'], ['sup']])
  })

  it('writes the symbols the site uses', () => {
    expect(plainText(String.raw`$\tau_b$`)).toBe('τ_b')
    expect(plainText(String.raw`$\|A\|_F$`)).toBe('‖A‖_F')
    expect(plainText(String.raw`$\hat{y}_i = -0.5$`)).toBe('y\u{302}ᵢ = −0.5')
    expect(plainText(String.raw`$\log p(x \mid \theta)$`)).toBe('log\u{2009}p(x | θ)')
    expect(plainText(String.raw`$\max_a Q$`)).toBe('maxₐ\u{2009}Q')
    expect(plainText(String.raw`$\frac{1}{2}$ and $\sqrt{n+1}$`)).toBe('1/2 and √(n + 1)')
    expect(plainText(String.raw`$\mathbb{E} \mathcal{N}$`)).toBe('𝔼𝒩')
  })

  it('expands the shared macros, and extra ones over them', () => {
    expect(mathRuns(String.raw`$\xvec$`)).toEqual([{ text: 'x', bold: true }])
    expect(plainText(String.raw`$x \in \reals$`)).toBe('x ∈ ℝ')
    const extra = { '\\loss': String.raw`\mathcal{L}`, '\\reals': 'R' }
    expect(plainText(String.raw`$\loss(\reals)$`, extra)).toBe('ℒ(R)')
    // The same TeX again without them is not read from their cache.
    expect(plainText(String.raw`$\loss(\reals)$`)).toBe(String.raw`$\loss(\reals)$`)
    expect(plainText(String.raw`$\reals$`)).toBe('ℝ')
  })

  it('draws every macro of the shared registry', () => {
    // The delimiters come in pairs (\LP ... \RP) and are read together.
    const pairs = ['P', 'B', 'C', 'A'].map((c) => [`\\L${c}`, `\\R${c}`] as const)
    for (const [left, right] of pairs) expect(plainText(`$${left} x ${right}$`)).toContain('x')
    const unread = Object.keys(macros).filter((name) => {
      if (pairs.some((pair) => (pair as readonly string[]).includes(name))) return false
      const args = macros[name]?.includes('#2') ? '{x}{y}' : macros[name]?.includes('#1') ? '{x}' : ''
      const source = `$${name}${args}$`
      const drawn = plainText(source)
      return drawn === source || drawn.includes('\\') || drawn.trim() === ''
    })
    expect(unread).toEqual([])
  })

  it('says when Unicode cannot write a subscript', () => {
    expect(writesPlainly('$x_i^2$')).toBe(true)
    expect(writesPlainly(String.raw`$\gamma_I$`)).toBe(false)
    expect(writesPlainly('max_iter')).toBe(true)
  })

  it('draws bars with the characters text fonts have, spaced as TeX spaces them', () => {
    const cases: readonly (readonly [string, string])[] = [
      [String.raw`|h| \le 1`, '|h| ≤ 1'],
      [String.raw`\|h\| \le 1`, '‖h‖ ≤ 1'],
      [String.raw`\abs{x} - 1`, '|x| − 1'],
      [String.raw`\lvert -x \rvert`, '|−x|'],
      [String.raw`|-x| - |-y|`, '|−x| − |−y|'],
      [String.raw`\left|\hat{g}(f)\right|`, '|g\u{302}(f)|'],
      [String.raw`\norm{x}^2`, '‖x‖²'],
      [String.raw`p(x \mid -y)`, 'p(x | −y)'],
      [String.raw`a \parallel b`, 'a ‖ b'],
      [String.raw`\lfloor x \rfloor - 1`, '⌊x⌋ − 1'],
      [String.raw`x \not= y`, 'x ≠ y'],
    ]
    for (const [tex, drawn] of cases) expect(plainText(`$${tex}$`), tex).toBe(drawn)
  })

  it('shows TeX it cannot read as written', () => {
    expect(plainText(String.raw`bad $\nocommand{$`)).toBe(String.raw`bad $\nocommand{$`)
  })

  it('places spans and writes them escaped', () => {
    expect(mathSpans('$x^2$ y', 10).map((s) => [s.size, s.dy])).toEqual([
      [10, 0],
      [7.4, -3.8],
      [10, 3.8],
    ])
    expect(mathTspans('$a < b$', 10)).toContain('&lt;')
  })
})
