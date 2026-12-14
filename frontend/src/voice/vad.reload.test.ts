import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createVad } from './vad'
import { MicVAD } from '@ricky0123/vad-web'

// Canonical tests for the stale-build reload result (speech#24); they run in
// a consumer's vitest setup next to its vendored vad.ts. The real VAD
// (AudioWorklet + WASM) is replaced, as in the apps' own vad tests.

vi.mock('@ricky0123/vad-web', () => ({ MicVAD: { new: vi.fn() } }))

const micVadNew = vi.mocked(MicVAD.new)
const reload = vi.fn()
const events = () => ({ onSpeechStart: vi.fn(), onSpeechEnd: vi.fn(), onUnavailable: vi.fn() })

beforeEach(() => {
  vi.clearAllMocks()
  sessionStorage.clear()
  vi.spyOn(console, 'warn').mockImplementation(() => {})
})

describe('createVad on a stale build', () => {
  it('reloads once and says so, rather than reporting a failure', async () => {
    micVadNew.mockRejectedValue(new TypeError('Importing a module script failed.'))
    const e = events()
    await expect(createVad(e, { reload })).resolves.toBe('reloading')
    expect(reload).toHaveBeenCalledTimes(1)
    expect(e.onUnavailable).not.toHaveBeenCalled()
  })

  it('fails like any other error the second time, so a missing chunk cannot loop', async () => {
    micVadNew.mockRejectedValue(new TypeError('Importing a module script failed.'))
    await createVad(events(), { reload })
    const e = events()
    await expect(createVad(e, { reload })).resolves.toBeNull()
    expect(reload).toHaveBeenCalledTimes(1)
    expect(e.onUnavailable).toHaveBeenCalled()
  })

  it('returns null, not a reload, for an ordinary failure', async () => {
    micVadNew.mockRejectedValue(new Error('no AudioWorklet'))
    await expect(createVad(events(), { reload })).resolves.toBeNull()
    expect(reload).not.toHaveBeenCalled()
  })
})
