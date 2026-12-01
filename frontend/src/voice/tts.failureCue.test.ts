import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Canonical tests for the failure cue (a spoken reply that fails plays a short
// falling tone). They run inside a consumer's vitest setup next to its vendored
// copy of tts.ts — this repo has no JS tooling of its own — and assume jsdom.
// jsdom plays no audio, so the shared <audio> element is faked. tts.ts keeps
// module-level state, so every test re-imports a fresh copy.

class FakeURL extends URL {
  static createObjectURL = vi.fn(() => 'blob:fake')
  static revokeObjectURL = vi.fn()
}

const play = vi.fn()
let audioInstances: FakeAudio[]

class FakeAudio {
  src = ''
  currentTime = 0
  duration = NaN
  onended: (() => void) | null = null
  onerror: (() => void) | null = null
  onplaying: (() => void) | null = null
  play = play
  pause = vi.fn()
  constructor() {
    audioInstances.push(this)
  }
}

const unavailable = () => vi.fn(async () => new Response(null, { status: 503 }))

/** A fresh tts module whose shared element has been unlocked by a gesture. */
async function unlockedTts() {
  vi.resetModules()
  const tts = await import('./tts')
  tts.unlockAudio()
  await vi.waitFor(() => expect(play).toHaveBeenCalled())
  await Promise.resolve()
  play.mockClear()
  return tts
}

const cueSrc = () => audioInstances[0].src

beforeEach(() => {
  audioInstances = []
  play.mockReset().mockResolvedValue(undefined)
  vi.stubGlobal('Audio', FakeAudio)
  vi.stubGlobal('URL', FakeURL)
  vi.stubGlobal('fetch', unavailable())
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('failure cue', () => {
  it('plays when a reply cannot be fetched, and the playback settles once it ends', async () => {
    const tts = await unlockedTts()
    const reply = tts.playText('the answer')
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    expect(cueSrc()).toMatch(/^data:audio\/wav;base64,/)
    let idle = false
    void tts.audioIdle().then(() => (idle = true))
    await Promise.resolve()
    expect(idle).toBe(false)
    audioInstances[0].onended!()
    await expect(reply).resolves.toBe('no_audio')
    await vi.waitFor(() => expect(idle).toBe(true))
  })

  it('stays quiet when the element was never unlocked', async () => {
    vi.resetModules()
    const tts = await import('./tts')
    await expect(tts.playText('the answer')).resolves.toBe('no_audio')
    expect(play).not.toHaveBeenCalled()
  })

  it('sounds once for two failures close together', async () => {
    const tts = await unlockedTts()
    const ack = tts.playText('Asking chess…')
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    audioInstances[0].onended!()
    await ack
    await expect(tts.playText('the answer')).resolves.toBe('no_audio')
    expect(play).toHaveBeenCalledTimes(1)
  })

  it('is cut off by stopPlayback', async () => {
    const tts = await unlockedTts()
    const reply = tts.playText('the answer')
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    tts.stopPlayback()
    expect(audioInstances[0].pause).toHaveBeenCalled()
    await expect(reply).resolves.toBe('no_audio')
  })

  it('stays quiet for a failure a newer request has superseded', async () => {
    const tts = await unlockedTts()
    let answer!: (res: Response) => void
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockImplementationOnce(() => new Promise<Response>((resolve) => (answer = resolve)))
        .mockImplementation(async () => new Response(new Blob([new Uint8Array([1])]), { status: 200 })),
    )
    const first = tts.playText('first')
    const second = tts.playText('second')
    answer(new Response(null, { status: 503 }))
    await expect(first).resolves.toBe('no_audio')
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    expect(cueSrc()).toBe('blob:fake')
    audioInstances[0].onended!()
    await expect(second).resolves.toBe('ended')
  })
})
