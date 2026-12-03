import { afterEach, describe, expect, it, vi } from 'vitest'
import { voiceStatus } from './api'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const UP = { listen: { ok: true, reason: null }, speak: { ok: true, reason: null } }

function answer(res: () => Promise<unknown>) {
  const fetchMock = vi.fn<(url: string) => Promise<unknown>>(() => res())
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

describe('voiceStatus (speech#14)', () => {
  it('returns both halves as the endpoint sent them', async () => {
    const down = {
      listen: { ok: false, reason: 'Voice is down right now — try again in a bit' },
      speak: { ok: true, reason: null },
    }
    const fetchMock = answer(async () => new Response(JSON.stringify(down), { status: 200 }))
    await expect(voiceStatus()).resolves.toEqual(down)
    expect(fetchMock.mock.calls[0][0]).toBe('/api/voice/status')
  })

  it('returns null on a non-200', async () => {
    answer(async () => new Response('', { status: 502 }))
    await expect(voiceStatus()).resolves.toBeNull()
  })

  it('returns null when fetch rejects', async () => {
    answer(() => Promise.reject(new TypeError('Failed to fetch')))
    await expect(voiceStatus()).resolves.toBeNull()
  })

  it('returns null when the body is not JSON', async () => {
    answer(async () => new Response('<html>proxy error', { status: 200 }))
    await expect(voiceStatus()).resolves.toBeNull()
  })

  it('returns null for a body of the wrong shape', async () => {
    for (const body of [null, {}, { listen: UP.listen }, { listen: { ok: 'yes' }, speak: UP.speak }]) {
      answer(async () => new Response(JSON.stringify(body), { status: 200 }))
      await expect(voiceStatus()).resolves.toBeNull()
    }
  })

  it('reads a missing reason as null', async () => {
    answer(
      async () =>
        new Response(JSON.stringify({ listen: { ok: true }, speak: { ok: true } }), { status: 200 }),
    )
    await expect(voiceStatus()).resolves.toEqual(UP)
  })

  it('gives up after the deadline even when fetch ignores the abort', async () => {
    vi.useFakeTimers()
    answer(() => new Promise(() => {}))
    const result = voiceStatus()
    await vi.advanceTimersByTimeAsync(3_000)
    await expect(result).resolves.toBeNull()
  })
})
