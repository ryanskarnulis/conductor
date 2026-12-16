import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { writePageLine } from './pageLine'

// The real call, under the global mock the other tests use.
vi.unmock('./pageLine')

const fetchMock = vi.fn()

beforeEach(() => {
  fetchMock.mockReset()
  vi.stubGlobal('fetch', fetchMock)
})
afterEach(() => vi.unstubAllGlobals())

describe('writePageLine', () => {
  it('posts the situation and answers the model’s line, on the caller’s signal alone', async () => {
    fetchMock.mockResolvedValue(new Response(JSON.stringify({ line: 'Stopping it now.' }), { status: 200 }))
    const abort = new AbortController()
    const situation = { situation: 'stop_outcome', details: { outcome: 'stopping' } } as const
    await expect(writePageLine(situation, abort.signal)).resolves.toBe('Stopping it now.')
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toMatch(/\/api\/agent\/page-line$/)
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body as string)).toEqual(situation)
    // No deadline of the client's: the model takes as long as it takes.
    expect(init.signal).toBe(abort.signal)
  })

  it('throws on a 502, so the caller asks again', async () => {
    fetchMock.mockResolvedValue(new Response(JSON.stringify({ detail: 'no line was written' }), { status: 502 }))
    await expect(writePageLine({ situation: 'search_failed', details: {} }, new AbortController().signal)).rejects.toThrow()
  })
})
