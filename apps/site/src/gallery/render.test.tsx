import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { ENTRIES } from './registry.ts'

// Every recipe of the gallery drawn headless, as the server would (R7): its example renders to markup without an
// exception. Effects do not run here, so a figure built in a render or a memo is built; one built only in an effect is
// left to the thumbnails (`make thumbs`), which draw every page in a browser.
describe('every gallery recipe drawn headless', () => {
  it('renders each example to markup without an exception', async () => {
    const failed: string[] = []
    for (const e of ENTRIES)
      try {
        const { Example } = await e.load()
        renderToString(createElement(Example))
      } catch (error) {
        failed.push(`${e.file}: ${error instanceof Error ? error.message : String(error)}`)
      }
    expect(failed).toEqual([])
  }, 600_000)
})
