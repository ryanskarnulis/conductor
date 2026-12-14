import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MicButton } from './MicButton'
import { playText, stopPlayback, unlockAudio } from './tts'
import type { SpeechEvents, Vad } from './vad'

// Canonical tests for the echo backstop (conductor#231): a transcript that is
// the agent's own reply coming back through the mic (a phone speaker next to
// the mic, echo cancellation not enough) is dropped before it reaches the
// host, while the person's own words, short answers and barge-in over the
// reply with headphones go through as before. They run in a consumer's vitest
// setup next to its vendored copies; tts.ts is the REAL module over a fake
// <audio> element and fetch; the VAD, transcription and icons are stubbed.

const transcribe = vi.hoisted(() => vi.fn())
const createVad = vi.hoisted(() => vi.fn())
vi.mock('./api', () => ({ transcribe, voiceStatus: vi.fn(async () => null) }))
vi.mock('./vad', () => ({ createVad }))
vi.mock('./wav', () => ({ encodeWav: () => new Blob(['wav']) }))
vi.mock('./icons', () => ({ MicIcon: () => null, ListeningIcon: () => null }))
vi.mock('./tts', async () => ({
  ...(await vi.importActual<typeof import('./tts')>('./tts')),
  unlockAudio: vi.fn(), // a pure user-gesture side effect; jsdom cannot play
}))

class FakeURL extends URL {
  static createObjectURL = vi.fn(() => 'blob:fake')
  static revokeObjectURL = vi.fn()
}

const play = vi.fn()
const audio: FakeAudio[] = []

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
    audio.push(this)
  }
}

const pause = vi.fn()
const resume = vi.fn()
const destroy = vi.fn()
const vad: Vad = { pause, resume, destroy }
let events: SpeechEvents

/** Push-to-talk's recorder: `stop()` hands over a clip and fires onstop. */
class FakeMediaRecorder {
  static instances: FakeMediaRecorder[] = []
  mimeType = 'audio/webm'
  state: 'inactive' | 'recording' = 'inactive'
  ondataavailable: ((e: { data: Blob }) => void) | null = null
  onstop: (() => void) | null = null
  constructor() {
    FakeMediaRecorder.instances.push(this)
  }
  start() {
    this.state = 'recording'
  }
  stop() {
    this.state = 'inactive'
    this.ondataavailable?.({ data: new Blob(['opus']) })
    this.onstop?.()
  }
}

beforeEach(() => {
  if (audio[0]) Object.assign(audio[0], { src: '', currentTime: 0, duration: NaN, onended: null })
  audio[0]?.pause.mockClear()
  play.mockReset().mockResolvedValue(undefined)
  pause.mockReset()
  resume.mockReset()
  destroy.mockReset()
  transcribe.mockReset()
  vi.mocked(unlockAudio).mockReset()
  FakeMediaRecorder.instances = []
  vi.stubGlobal('Audio', FakeAudio)
  vi.stubGlobal('URL', FakeURL)
  vi.stubGlobal('fetch', vi.fn(async () => new Response(new Blob([new Uint8Array([1])]))))
  vi.stubGlobal('MediaRecorder', FakeMediaRecorder)
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: {
      getUserMedia: vi.fn(async () => ({ getTracks: () => [{ stop: vi.fn() }] })),
    },
  })
  createVad.mockReset().mockImplementation(async (e: SpeechEvents) => {
    events = e
    return vad
  })
})

afterEach(() => {
  stopPlayback()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

// The reply from the 2026-11-20 incident, and what came back as a turn.
const REPLY = 'I could not access your chess game because the app could not be reached.'
const ECHO = 'I could not access it.'

type OnTranscript = React.ComponentProps<typeof MicButton>['onTranscript']

/** A host whose first turn speaks REPLY and later turns don't. */
function replyToFirstOnly() {
  const onTranscript = vi.fn<OnTranscript>(async () => {
    if (onTranscript.mock.calls.length === 1) void playText(REPLY)
  })
  return onTranscript
}

/** Open a hands-free conversation and wait for the mic to be listening. */
async function startConversation(props: Partial<React.ComponentProps<typeof MicButton>>) {
  render(<MicButton onTranscript={props.onTranscript ?? vi.fn()} disabled={false} {...props} />)
  fireEvent.click(screen.getByRole('button', { name: /start voice conversation/i }))
  await waitFor(() => expect(createVad).toHaveBeenCalled())
  await act(async () => {})
}

/** Speech begins (what the VAD notices first). */
function speechStarts() {
  act(() => events.onSpeechStart())
}

/** The utterance ends and transcription answers `text`. */
async function speechEnds(text: string) {
  transcribe.mockResolvedValueOnce(text)
  await act(async () => {
    events.onSpeechEnd(new Float32Array(16))
  })
}

/** Talk over the reply: speech starts, lasts long enough to cut it, ends. */
async function talkOver(text: string) {
  speechStarts()
  act(() => events.onSustainedSpeech!())
  await act(async () => {}) // the cut reply settles; the latch lets go
  await speechEnds(text)
}

describe('echo of the reply, with talk over replies on (conductor#231)', () => {
  it('drops the reply coming back through the mic, and keeps listening', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {})
    const onTranscript = replyToFirstOnly()
    await startConversation({ onTranscript, bargeIn: true })
    await speechEnds('tell me about my chess game')
    await waitFor(() => expect(play).toHaveBeenCalled())

    // The phone speaker's sound reaches the mic and trips barge-in.
    await talkOver(ECHO)
    await act(async () => {})
    expect(onTranscript).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /stop listening/i })).toHaveClass('mic-listening')
    expect(info).toHaveBeenCalled()
    info.mockRestore()
  })

  it('keeps the cut reply’s report for the person’s next utterance', async () => {
    vi.spyOn(console, 'info').mockImplementation(() => {})
    const onTranscript = replyToFirstOnly()
    await startConversation({ onTranscript, bargeIn: true })
    await speechEnds('tell me about my chess game')
    await waitFor(() => expect(play).toHaveBeenCalled())
    audio[0].duration = 4
    audio[0].currentTime = 1
    await talkOver(ECHO)

    await act(async () => {})
    speechStarts()
    await speechEnds('try again')
    await waitFor(() => expect(onTranscript).toHaveBeenCalledTimes(2))
    expect(onTranscript.mock.calls[1]).toEqual([
      'try again',
      undefined,
      { playedMs: 1000, totalMs: 4000, heardChars: Math.round(REPLY.length / 4), totalChars: REPLY.length },
    ])
  })

  it('lets barge-in with headphones through: the person’s own words over the reply', async () => {
    const onTranscript = replyToFirstOnly()
    await startConversation({ onTranscript, bargeIn: true })
    await speechEnds('tell me about my chess game')
    await waitFor(() => expect(play).toHaveBeenCalled())
    audio[0].duration = 4
    audio[0].currentTime = 2
    await talkOver('never mind, open my tasks instead')

    expect(audio[0].pause).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(onTranscript).toHaveBeenCalledTimes(2))
    expect(onTranscript.mock.calls[1][0]).toBe('never mind, open my tasks instead')
    expect(onTranscript.mock.calls[1][2]).toMatchObject({ playedMs: 2000 })
  })

  it('lets a short answer through even when the reply contains it', async () => {
    const onTranscript = vi.fn<OnTranscript>(async () => {
      if (onTranscript.mock.calls.length === 1) void playText('Should I stop the timer? Yes or no.')
    })
    await startConversation({ onTranscript, bargeIn: true })
    await speechEnds('is the timer running')
    await waitFor(() => expect(play).toHaveBeenCalled())
    await talkOver('Yes.')
    await waitFor(() => expect(onTranscript).toHaveBeenCalledTimes(2))
    expect(onTranscript.mock.calls[1][0]).toBe('Yes.')
  })
})

describe('echo of the reply, half-duplex (the default)', () => {
  it('lets the person repeat the reply’s words once it has finished', async () => {
    vi.useFakeTimers({ toFake: ['Date'] })
    const onTranscript = replyToFirstOnly()
    await startConversation({ onTranscript })
    await speechEnds('tell me about my chess game')
    await waitFor(() => expect(play).toHaveBeenCalled())
    await act(async () => audio[0].onended?.())
    await waitFor(() => expect(resume).toHaveBeenCalled())

    // The person reads it back a few seconds later, on purpose.
    vi.setSystemTime(Date.now() + 3_000)
    speechStarts()
    await speechEnds('your chess game could not be reached')
    await waitFor(() => expect(onTranscript).toHaveBeenCalledTimes(2))
  })

  it('drops the reply heard back when a reply starts while the mic is open', async () => {
    vi.spyOn(console, 'info').mockImplementation(() => {})
    const onTranscript = vi.fn()
    await startConversation({ onTranscript })
    // A late reply (chess: move commentary) starts as the mic reopens.
    speechStarts()
    void playText(REPLY)
    await waitFor(() => expect(play).toHaveBeenCalled())
    await speechEnds('because the app could not be reached')
    await act(async () => {})
    expect(onTranscript).not.toHaveBeenCalled()
  })
})

describe('echo of the reply, push-to-talk', () => {
  beforeEach(() => {
    createVad.mockResolvedValue(null)
  })

  it('treats a recording of the reply like one with nothing said', async () => {
    vi.spyOn(console, 'info').mockImplementation(() => {})
    const onTranscript = vi.fn()
    render(<MicButton onTranscript={onTranscript} disabled={false} />)
    fireEvent.click(screen.getByRole('button', { name: /start voice conversation/i }))
    await waitFor(() => expect(FakeMediaRecorder.instances).toHaveLength(1))
    // A reply starts (a late one, or from another tab's turn) while recording.
    void playText(REPLY)
    await waitFor(() => expect(play).toHaveBeenCalled())

    transcribe.mockResolvedValueOnce(ECHO)
    fireEvent.click(screen.getByRole('button', { name: /stop recording/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/didn't catch that/i)
    expect(onTranscript).not.toHaveBeenCalled()
  })
})
