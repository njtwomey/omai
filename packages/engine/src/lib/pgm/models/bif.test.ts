import { describe, expect, it } from 'vitest'
import * as P from '../index.ts'

const variables = `network tiny { property author = someone ; }
/* a block comment
   over two lines */
variable "Wind speed" { type discrete [ 2 ] { calm, strong }; property label = x ; }
variable kite {
  type discrete [ 3 ] { down, low, high }; // trailing comment
}
`
const roots = `probability ( "Wind speed" ) { table 0.6, 0.4; }
`

describe('BIF files', () => {
  it('reads back every textbook network exactly as written', () => {
    for (const name of P.textbookNetworks.names) {
      const bn = P.textbookNetworks.make({ kind: name })
      expect(P.readBif(P.writeBif(bn, { name }))).toEqual(bn)
    }
  })

  it('reads rows by parent states, in any order, with a default for the rest, quoted names and comments', () => {
    const bn = P.readBif(`${variables}${roots}probability ( kite | "Wind speed" ) {
  (strong) 0.1, 0.2, 0.7;
  default 0.9, 0.1, 0.0;
}`)
    expect(bn.nodes.map((n) => n.name)).toEqual(['Wind speed', 'kite'])
    expect(P.bayesNode(bn, 'kite').cpt).toEqual([0.9, 0.1, 0, 0.1, 0.2, 0.7])
    expect(P.readBif(P.writeBif(bn))).toEqual(bn)
  })

  it('rescales a row that rounding left short, and keeps one that sums to one as it is', () => {
    const bn = P.readBif(`variable a { type discrete [ 3 ] { x, y, z }; }
probability ( a ) { table 0.333, 0.333, 0.333; }`)
    expect(bn.nodes[0]?.cpt).toEqual([1 / 3, 1 / 3, 1 / 3])
    const exact = P.readBif(`variable a { type discrete [ 2 ] { x, y }; }
probability ( a ) { table 0.1, 0.9; }`)
    expect(exact.nodes[0]?.cpt).toEqual([0.1, 0.9])
  })

  it('names the line of what it cannot read', () => {
    const block = (body: string): string => `${variables}${roots}probability ( kite | "Wind speed" ) {\n${body}\n}`
    expect(() => P.readBif(block('(calm) 1, 0, 0;'))).toThrow(/kite has no probabilities for parent configuration 1/)
    expect(() => P.readBif(block('(calm) 1, 0, 0;\n(calm) 1, 0, 0;'))).toThrow(/twice \(line 11\)/)
    expect(() => P.readBif(block('(gale) 1, 0, 0;'))).toThrow(/Wind speed has no state gale/)
    expect(() => P.readBif(block('(calm) 0.5, 0, 0;'))).toThrow(/sums to 0.5/)
    expect(() => P.readBif(block('(calm) 1, 0;'))).toThrow(/2 values for 3 states/)
    expect(() => P.readBif(block('(calm, calm) 1, 0, 0;'))).toThrow(/names 2 parent states/)
    expect(() => P.readBif(block('table 1, 0;'))).toThrow(/has 2 values, not 6/)
    expect(() => P.readBif(`${variables}probability ( kite ) { table 1, 0, 0; }`)).toThrow(/no probability block/)
    expect(() => P.readBif(`${variables}${roots}probability ( rain ) { table 1; }`)).toThrow(/no variable rain/)
    expect(() => P.readBif(`${variables}probability ( kite | tide ) { table 1; }${roots}`)).toThrow(
      /unknown parent tide/,
    )
    expect(() => P.readBif('variable a { type discrete [ 2 ] { x, y }')).toThrow(/ends early/)
    expect(() => P.readBif('variable a { type discrete [ 3 ] { x, y }; }')).toThrow(/declares 3 states and lists 2/)
    expect(() => P.readBif('variable a { type continuous; }')).toThrow(/only discrete/)
    expect(() => P.readBif('potential ( a ) { }')).toThrow(/expected network, variable or probability/)
    expect(() => P.writeBif(P.bayesNet([{ name: 'a"b', states: ['x'], parents: [], cpt: [1] }]))).toThrow(
      /double quote/,
    )
  })
})
