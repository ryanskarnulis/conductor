import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Canonical tests for how replies give way to each other and to the outside
// world: audioIdle() waits for a reply requested after it was called
// (speech#26), a pause the client didn't ask for settles the reply
// (speech#27), an older reply's late first clip never cuts a newer one off
// (speech#28), and a stopped voice session drops the reply still on its way
// (speech#25). They run inside a consumer's vitest setup next to its vendored
// copy of tts.ts and assume jsdom. jsdom plays no audio, so the shared <audio>
// element is faked and the speak requests are answered by hand. tts.ts keeps
// module-level state, so every test re-imports a fresh copy.

class FakeURL extends URL {
  static createObjectURL = vi.fn()
  static revokeObjectURL = vi.fn()
}

const play = vi.fn()
let audioInstances: FakeAudio[]

class FakeAudio {
  src = ''
  currentTime = 0
  duration = NaN
  paused = true
  ended = false
  onended: (() => void) | null = null
  onerror: (() => void) | null = null
  onplaying: (() => void) | null = null
  onpause: (() => void) | null = null
  play = play
  pause = vi.fn()
  constructor() {
    audioInstances.push(this)
  }
}

/** The shared element every clip plays through. */
const el = () => audioInstances[0]

async function loadTts() {
  vi.resetModules()
  return import('./tts')
}

/** One speak request, answered by the test. */
interface Call {
  text: string
  answer: (res?: Response) => void
}
let calls: Call[]

const clipResponse = () => new Response(new Blob([new Uint8Array([1])]), { status: 200 })

/** Let pending promise chains run (real timers). */
const settle = () => new Promise((resolve) => setTimeout(resolve, 0))

/** Whether `promise` has settled yet. */
async function settled(promise: Promise<unknown>): Promise<boolean> {
  let done = false
  void promise.then(() => (done = true))
  await settle()
  return done
}

beforeEach(() => {
  audioInstances = []
  calls = []
  let urls = 0
  FakeURL.createObjectURL.mockReset().mockImplementation(() => `blob:${++urls}`)
  FakeURL.revokeObjectURL.mockReset()
  play.mockReset().mockImplementation(async function (this: FakeAudio) {
    this.paused = false
  })
  vi.stubGlobal('Audio', FakeAudio)
  vi.stubGlobal('URL', FakeURL)
  vi.stubGlobal(
    'fetch',
    vi.fn(
      (_url: string, init: RequestInit) =>
        new Promise<Response>((resolve) => {
          calls.push({
            text: JSON.parse(String(init.body)).text,
            answer: (res = clipResponse()) => resolve(res),
          })
        }),
    ),
  )
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('audioIdle (speech#26)', () => {
  it('also waits for a reply requested after the wait began', async () => {
    const tts = await loadTts()
    const first = tts.playText('first')
    const idle = tts.audioIdle()
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))

    // A second reply is asked for while the wait is under way (chess: a late
    // handoff reply, or move commentary).
    const second = tts.playText('second')
    el().onended?.()
    await expect(first).resolves.toBe('ended')
    expect(await settled(idle)).toBe(false)

    await vi.waitFor(() => expect(calls).toHaveLength(2))
    calls[1].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(2))
    expect(await settled(idle)).toBe(false)
    el().onended?.()
    await expect(second).resolves.toBe('ended')
    await expect(idle).resolves.toBeUndefined()
  })

  it('resolves at once when nothing is playing', async () => {
    const tts = await loadTts()
    expect(await settled(tts.audioIdle())).toBe(true)
  })
})

describe('a pause the client did not ask for (speech#27)', () => {
  it('settles the reply as cut off, so a hands-free loop listens again', async () => {
    const tts = await loadTts()
    const done = tts.playText('x'.repeat(100))
    const idle = tts.audioIdle()
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalled())

    // A phone call, Siri or another app takes the audio: the element pauses
    // with neither `ended` nor `error`.
    el().duration = 4
    el().currentTime = 1
    el().paused = true
    el().onpause?.()

    await expect(done).resolves.toBe('interrupted')
    await expect(idle).resolves.toBeUndefined()
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:1')
    // Cut off like a barge-in: what was heard is reported.
    expect(tts.takeHeard()).toEqual({
      playedMs: 1000,
      totalMs: 4000,
      heardChars: 25,
      totalChars: 100,
    })
  })

  it('ends a reply in pieces there, never asking for the rest', async () => {
    const tts = await loadTts()
    const text = Array.from({ length: 50 }, (_, i) => `${i}`.padEnd(99, 'a') + '.').join(' ')
    const done = tts.playText(text)
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(calls).toHaveLength(2))
    el().paused = true
    el().onpause?.()
    await expect(done).resolves.toBe('interrupted')
    calls[1].answer()
    await settle()
    expect(calls).toHaveLength(2)
    expect(play).toHaveBeenCalledTimes(1)
  })

  it('ignores the pause that comes just before a clip ends', async () => {
    // Browsers fire `pause` and then `ended` when a clip plays to its end.
    const tts = await loadTts()
    const done = tts.playText('hello')
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalled())
    el().paused = true
    el().ended = true
    el().onpause?.()
    el().onended?.()
    await expect(done).resolves.toBe('ended')
  })

  it("ignores a stale pause event once the element is playing again", async () => {
    const tts = await loadTts()
    const done = tts.playText('hello')
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalled())
    // A pause queued earlier reaches the element after play() resumed it.
    el().onpause?.()
    expect(await settled(done)).toBe(false)
    el().onended?.()
    await expect(done).resolves.toBe('ended')
  })

  it('has nothing extra to do for a pause stopPlayback() asked for', async () => {
    const tts = await loadTts()
    const done = tts.playText('hello')
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalled())
    tts.stopPlayback()
    // The element's own pause event arrives afterwards.
    el().paused = true
    el().onpause?.()
    await expect(done).resolves.toBe('interrupted')
    expect(el().pause).toHaveBeenCalledTimes(1)
  })
})

describe('request order for the first piece (speech#28)', () => {
  it("drops an older reply's first clip that lands after a newer reply started", async () => {
    const tts = await loadTts()
    const older = tts.playText('Asking chess…')
    const newer = tts.playText('Your move: e4 is a fine start.')
    await vi.waitFor(() => expect(calls).toHaveLength(2))

    calls[1].answer() // the newer reply's clip arrives first and plays
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    expect(el().src).toBe('blob:1')

    calls[0].answer() // the older clip, late
    await expect(older).resolves.toBe('interrupted')
    // It never took the element, and its clip was released.
    expect(play).toHaveBeenCalledTimes(1)
    expect(el().src).toBe('blob:1')
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:2')
    expect(URL.revokeObjectURL).not.toHaveBeenCalledWith('blob:1')

    el().onended?.()
    await expect(newer).resolves.toBe('ended')
  })

  it("drops an older reply's first clip even when it lands before the newer one's", async () => {
    const tts = await loadTts()
    const older = tts.playText('first')
    const newer = tts.playText('second')
    await vi.waitFor(() => expect(calls).toHaveLength(2))
    calls[0].answer()
    await expect(older).resolves.toBe('interrupted')
    expect(play).not.toHaveBeenCalled()
    calls[1].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    el().onended?.()
    await expect(newer).resolves.toBe('ended')
  })

  it('still lets a newer reply cut off an older one that is playing', async () => {
    const tts = await loadTts()
    const older = tts.playText('first')
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    const newer = tts.playText('second')
    await vi.waitFor(() => expect(calls).toHaveLength(2))
    calls[1].answer()
    await expect(older).resolves.toBe('interrupted')
    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(2))
    el().onended?.()
    await expect(newer).resolves.toBe('ended')
  })
})

describe('a stopped voice session (speech#25)', () => {
  it('stops the reply playing now', async () => {
    const tts = await loadTts()
    const done = tts.playText('hello')
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalled())
    tts.endVoiceSession()
    expect(el().pause).toHaveBeenCalled()
    await expect(done).resolves.toBe('interrupted')
  })

  it('drops a reply asked for while the stopped turn is still settling', async () => {
    const tts = await loadTts()
    let finishTurn: () => void = () => {}
    const turn = new Promise<void>((resolve) => (finishTurn = resolve))
    tts.endVoiceSession(turn)

    // The agent's answer to the turn arrives after the stop.
    await expect(tts.playText('Here is your answer.')).resolves.toBe('interrupted')
    expect(calls).toHaveLength(0)
    expect(play).not.toHaveBeenCalled()

    // Once that turn is over, other replies speak again (chess commentary on
    // a later move, say).
    finishTurn()
    await settle()
    const later = tts.playText('Nice move.')
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    calls[0].answer()
    await vi.waitFor(() => expect(play).toHaveBeenCalled())
    el().onended?.()
    await expect(later).resolves.toBe('ended')
  })

  it('speaks again once a new conversation starts, even if the old turn never ends', async () => {
    const tts = await loadTts()
    tts.endVoiceSession(new Promise(() => {}))
    await expect(tts.playText('dropped')).resolves.toBe('interrupted')
    tts.startVoiceSession()
    void tts.playText('spoken')
    await vi.waitFor(() => expect(calls).toHaveLength(1))
    expect(calls[0].text).toBe('spoken')
  })

  it('is not lifted by an older stop whose turn settles after a newer stop', async () => {
    const tts = await loadTts()
    let finishOld: () => void = () => {}
    tts.endVoiceSession(new Promise<void>((resolve) => (finishOld = resolve)))
    tts.startVoiceSession()
    tts.endVoiceSession(new Promise(() => {}))
    finishOld()
    await settle()
    await expect(tts.playText('dropped')).resolves.toBe('interrupted')
    expect(calls).toHaveLength(0)
  })

  it('plays no failure cue for a dropped reply', async () => {
    const tts = await loadTts()
    tts.unlockAudio()
    await vi.waitFor(() => expect(play).toHaveBeenCalled())
    await settle()
    play.mockClear()
    tts.endVoiceSession(new Promise(() => {}))
    await tts.playText('dropped')
    expect(play).not.toHaveBeenCalled()
  })
})
