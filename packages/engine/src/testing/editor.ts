// What an editor offers at marked places of a snippet: the TypeScript language server (`tsc --lsp --stdio`) is asked
// for completions, as an editor asks. A type test cannot see this: a signature can change so that wrong names are still
// refused while the right ones are no longer listed. Node only; not published.

import { spawn } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const LIB = fileURLToPath(new URL('../lib/', import.meta.url))
const BASE_CONFIG = fileURLToPath(new URL('../../../../tsconfig.base.json', import.meta.url))

interface Mark {
  readonly name: string
  readonly line: number
  readonly character: number
}

// The snippet without its marks, and where each one was.
function marked(snippet: string): { readonly text: string; readonly marks: readonly Mark[] } {
  const marks: Mark[] = []
  let text = snippet.replace(/from 'omai-engine\/([a-z0-9/-]+)'/g, (_, path: string) => `from '${LIB}${path}/index.ts'`)
  for (let found = /§([A-Za-z0-9]+)§/.exec(text); found !== null; found = /§([A-Za-z0-9]+)§/.exec(text)) {
    const before = text.slice(0, found.index).split('\n')
    marks.push({ name: found[1] as string, line: before.length - 1, character: (before.at(-1) as string).length })
    text = text.slice(0, found.index) + text.slice(found.index + found[0].length)
  }
  return { text, marks }
}

interface Reply {
  readonly id?: number
  readonly method?: string
  readonly params?: { readonly items?: readonly unknown[] }
  readonly result?: unknown
  readonly error?: unknown
}

// A language server over its standard streams: requests in, replies out, and its own questions answered with nothing.
function serve(): {
  ask(method: string, params: unknown): Promise<unknown>
  tell(method: string, params: unknown): void
  close(): void
} {
  const tsc = join(dirname(createRequire(import.meta.url).resolve('typescript/package.json')), 'bin', 'tsc')
  const child = spawn(process.execPath, [tsc, '--lsp', '--stdio'], { stdio: ['pipe', 'pipe', 'ignore'] })
  const waiting = new Map<number, { resolve(value: unknown): void; reject(error: Error): void }>()
  let buffer = Buffer.alloc(0)
  let id = 0
  const send = (message: object): void => {
    const body = JSON.stringify({ jsonrpc: '2.0', ...message })
    child.stdin.write(`Content-Length: ${Buffer.byteLength(body)}\r\n\r\n${body}`)
  }
  child.on('exit', (code) => {
    for (const request of waiting.values()) request.reject(new Error(`the language server ended (${code})`))
  })
  child.stdout.on('data', (data: Buffer) => {
    buffer = Buffer.concat([buffer, data])
    for (;;) {
      const head = buffer.indexOf('\r\n\r\n')
      if (head < 0) return
      const length = Number(/Content-Length: (\d+)/.exec(buffer.subarray(0, head).toString())?.[1])
      if (buffer.length < head + 4 + length) return
      const reply = JSON.parse(buffer.subarray(head + 4, head + 4 + length).toString()) as Reply
      buffer = buffer.subarray(head + 4 + length)
      if (reply.method !== undefined) {
        const result = reply.method === 'workspace/configuration' ? reply.params?.items?.map(() => null) : null
        if (reply.id !== undefined) send({ id: reply.id, result })
      } else if (reply.id !== undefined) waiting.get(reply.id)?.resolve(reply.result)
    }
  })
  return {
    ask: (method, params) =>
      new Promise((resolve, reject) => {
        id += 1
        waiting.set(id, { resolve, reject })
        send({ id, method, params })
      }),
    tell: (method, params) => send({ method, params }),
    close: () => {
      waiting.clear()
      child.kill()
    },
  }
}

/**
 * The names an editor lists at each mark of a snippet. A mark is written `§name§` where the cursor is; imports from
 * `omai-engine/...` read the engine's source. Quotes and the `?` of an optional name are removed.
 *
 * @param snippet - TypeScript with marks.
 * @returns The names offered, by mark.
 */
export async function completionsAt(snippet: string): Promise<Readonly<Record<string, readonly string[]>>> {
  const { text, marks } = marked(snippet)
  const directory = mkdtempSync(join(tmpdir(), 'omai-editor-'))
  const file = join(directory, 'snippet.ts')
  writeFileSync(
    join(directory, 'tsconfig.json'),
    JSON.stringify({ extends: BASE_CONFIG, compilerOptions: { noEmit: true, types: [] }, include: ['snippet.ts'] }),
  )
  writeFileSync(file, text)
  const server = serve()
  try {
    await server.ask('initialize', { processId: process.pid, rootUri: null, capabilities: {} })
    server.tell('initialized', {})
    const uri = pathToFileURL(file).href
    server.tell('textDocument/didOpen', { textDocument: { uri, languageId: 'typescript', version: 1, text } })
    const out: Record<string, readonly string[]> = {}
    for (const { name, line, character } of marks) {
      const reply = await server.ask('textDocument/completion', {
        textDocument: { uri },
        position: { line, character },
      })
      const items = (
        Array.isArray(reply) ? reply : ((reply as { items?: unknown[] } | null)?.items ?? [])
      ) as readonly {
        readonly label: string
      }[]
      out[name] = items.map((item) => item.label.replace(/\?$/, '').replace(/^["'](.*)["']$/, '$1'))
    }
    return out
  } finally {
    server.close()
    rmSync(directory, { recursive: true, force: true })
  }
}
