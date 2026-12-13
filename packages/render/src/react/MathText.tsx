/**
 * A label with inline maths in React: the `$…$` parts of a string drawn in italics with subscripts and superscripts, the
 * same way the charts draw them. The controls, the player and the figure frame draw their strings with it.
 */

import { Fragment, type ReactNode } from 'react'
import { hasMaths, mathRuns } from '../maths/inline.ts'
import { useMathMacros } from './_math-settings.ts'

/**
 * A string with inline TeX (`$\\gamma_I$`) as styled text, with the shared macros and those of an enclosing
 * `MathProvider`. Anything that is not a string, and a string without maths, is returned as it is. For display equations
 * use `Tex`.
 *
 * @param props - The label as children.
 * @returns The label.
 * @index function React component: a label with inline TeX: `<MathText>weight $\\gamma_I$</MathText>`
 */
export function MathText(props: { readonly children?: ReactNode }): ReactNode {
  const text = props.children
  const macros = useMathMacros()
  if (typeof text !== 'string' || !hasMaths(text)) return text
  return (
    <span>
      {mathRuns(text, macros).map((run, i) => {
        let node: ReactNode = run.text
        if (run.italic) node = <i>{node}</i>
        if (run.bold) node = <b>{node}</b>
        for (const kind of [...(run.script ?? [])].reverse())
          node = kind === 'sub' ? <sub>{node}</sub> : <sup>{node}</sup>
        // The runs are positional and carry no identity of their own.
        // biome-ignore lint/suspicious/noArrayIndexKey: a fixed list made from one string
        return <Fragment key={i}>{node}</Fragment>
      })}
    </span>
  )
}
