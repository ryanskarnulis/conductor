import { afterEach, describe, expect, it, vi } from 'vitest'
import { fileSongs, getWorklist, openGroup } from './sort'

function answered(): Response {
  return new Response(JSON.stringify({ next_up: [] }), { status: 200 })
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe('sort api', () => {
  it('sets no deadline of its own, so the proxy decides when music is too slow', async () => {
    const timeout = vi.spyOn(AbortSignal, 'timeout')
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(() => Promise.resolve(answered()))

    await getWorklist()
    await openGroup('AC/DC')
    await fileSongs({ artist: 'Zeds Dead', genre: 'Dubstep' })

    expect(timeout).not.toHaveBeenCalled()
    for (const call of fetchMock.mock.calls) {
      expect((call[1] as RequestInit).signal ?? undefined).toBeUndefined()
    }
  })

  it('encodes the artist name into one path segment', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(() => Promise.resolve(answered()))

    await openGroup('AC/DC? #100%')

    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/artists\/AC%2FDC%3F%20%23100%25$/)
  })
})
