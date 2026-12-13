/**
 * A label with inline maths inside an SVG `text` element: its italic, bold, subscript and superscript parts as
 * `tspan`s.
 */

import type { ReactNode } from 'react'
import { hasMaths, mathSpans } from '../maths/inline.ts'
import { useMathMacros } from './_math-settings.ts'

/** The content of a `text` of type size `size` for a string that may hold TeX. */
export function MathTspans(props: { readonly text: string; readonly size: number }): ReactNode {
  const macros = useMathMacros()
  if (!hasMaths(props.text)) return props.text
  return mathSpans(props.text, props.size, macros).map((span, i) => (
    <tspan
      // The spans are positional and carry no identity of their own.
      // biome-ignore lint/suspicious/noArrayIndexKey: a fixed list made from one string
      key={i}
      fontSize={span.size}
      dy={span.dy}
      {...(span.italic ? { fontStyle: 'italic' } : {})}
      {...(span.bold ? { fontWeight: 'bold' } : {})}
    >
      {span.text}
    </tspan>
  ))
}
