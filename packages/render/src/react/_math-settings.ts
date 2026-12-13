/**
 * The maths settings of the React tree: the TeX macros and output markup that `MathProvider` supplies, read by `Tex`
 * and by every label with inline maths.
 */

import { type Context, createContext, useContext } from 'react'
import { macros as sharedMacros } from '../maths/macros.ts'
import type { TexOutput } from '../maths/tex.ts'

export interface MathSettings {
  readonly macros: Readonly<Record<string, string>>
  readonly output: TexOutput
}

export const MathContext: Context<MathSettings> = createContext<MathSettings>({
  macros: sharedMacros,
  output: 'htmlAndMathml',
})

/** The macros in force here: the shared registry with those of the enclosing providers over it. */
export function useMathMacros(): Readonly<Record<string, string>> {
  return useContext(MathContext).macros
}
