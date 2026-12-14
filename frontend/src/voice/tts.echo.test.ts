import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Canonical tests for the echo backstop's two halves in tts.ts
// (conductor#231): isEcho(), which tells the agent's own words coming back
// through the mic from a person's reply, and spokenSince(), the memory of
// which replies were audible when an utterance began. They run inside a
// consumer's vitest setup next to its vendored copy of tts.ts and assume
// jsdom; the shared <audio> element is faked. tts.ts keeps module-level
// state, so every test re-imports a fresh copy.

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

async function loadTts() {
  vi.resetModules()
  return import('./tts')
}

beforeEach(() => {
  audioInstances = []
  play.mockReset().mockResolvedValue(undefined)
  vi.stubGlobal('Audio', FakeAudio)
  vi.stubGlobal('URL', FakeURL)
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => new Response(new Blob([new Uint8Array([1])]), { status: 200 })),
  )
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

// The reply from the 2026-11-20 incident, and what came back as a turn.
const INCIDENT = 'I could not access your chess game because the app could not be reached.'

describe('isEcho', () => {
  it('catches the incident: the reply heard back, cut short', async () => {
    const { isEcho } = await loadTts()
    expect(isEcho('I could not access it.', [INCIDENT])).toBe(true)
  })

  it('catches a verbatim stretch of the reply, whatever the case and punctuation', async () => {
    const { isEcho } = await loadTts()
    expect(isEcho('Because the app could not be reached', [INCIDENT])).toBe(true)
    expect(isEcho('your chess game', [INCIDENT])).toBe(true)
    expect(isEcho('…could NOT be reached!', [INCIDENT])).toBe(true)
  })

  it('catches a stretch with one word misheard', async () => {
    const { isEcho } = await loadTts()
    expect(isEcho('I could not excess your chess game', [INCIDENT])).toBe(true)
  })

  it('checks every recent reply', async () => {
    const { isEcho } = await loadTts()
    expect(isEcho('the app could not be reached', ['Asking chess…', INCIDENT])).toBe(true)
  })

  it('never drops a one- or two-word reply, even one the reply contains', async () => {
    const { isEcho } = await loadTts()
    const reply = 'Should I stop the timer? Yes or no. Okay, stop it then.'
    for (const said of ['yes', 'Stop.', 'no', 'stop it', 'okay stop', 'Yes, please.']) {
      expect(isEcho(said, [reply])).toBe(false)
    }
  })

  it('keeps an answer that quotes a few of the reply’s words among its own', async () => {
    const { isEcho } = await loadTts()
    const reply = 'Should I move the meeting to Friday or Monday?'
    expect(isEcho('Move it to Friday', [reply])).toBe(false)
    expect(isEcho('Move the meeting to next week instead', [reply])).toBe(false)
    const moved = 'I moved the dentist appointment to Tuesday at 3.'
    expect(isEcho('No, the dentist appointment is Wednesday', [moved])).toBe(false)
    expect(isEcho('not the dentist appointment', [moved])).toBe(false)
  })

  it('keeps words that only appear scattered through the reply', async () => {
    const { isEcho } = await loadTts()
    const reply =
      'What I can do is check the calendar, and if the weather is good I will tell you.'
    expect(isEcho('what is the weather', [reply])).toBe(false)
  })

  it('keeps anything when nothing was spoken', async () => {
    const { isEcho } = await loadTts()
    expect(isEcho('I could not access it.', [])).toBe(false)
  })
})

describe('spokenSince', () => {
  it('remembers the reply playing now', async () => {
    const tts = await loadTts()
    void tts.playText(INCIDENT)
    await vi.waitFor(() => expect(play).toHaveBeenCalled())
    expect(tts.spokenSince(Date.now())).toEqual([INCIDENT])
  })

  it('remembers a reply that ended just before, and forgets one that ended a while before', async () => {
    vi.useFakeTimers({ toFake: ['Date'] })
    const tts = await loadTts()
    const done = tts.playText(INCIDENT)
    await vi.waitFor(() => expect(play).toHaveBeenCalled())
    audioInstances[0].onended?.()
    await done
    const endedAt = Date.now()
    // An utterance that began just after the reply ended (echo of its tail).
    expect(tts.spokenSince(endedAt + 300)).toEqual([INCIDENT])
    // One that began well after: the person speaking, not the speaker.
    expect(tts.spokenSince(endedAt + 2_000)).toEqual([])
  })

  it('remembers a reply cut off by speech over it', async () => {
    const tts = await loadTts()
    const startedAt = Date.now()
    const done = tts.playText(INCIDENT)
    await vi.waitFor(() => expect(play).toHaveBeenCalled())
    tts.stopPlayback()
    await done
    expect(tts.spokenSince(startedAt)).toEqual([INCIDENT])
  })

  it('does not count a reply that never played', async () => {
    const tts = await loadTts()
    vi.stubGlobal('fetch', vi.fn(async () => new Response(null, { status: 503 })))
    await tts.playText('Voice is down.')
    expect(tts.spokenSince(0)).toEqual([])
  })
})
