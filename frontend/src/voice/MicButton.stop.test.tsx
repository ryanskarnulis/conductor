import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MicButton } from './MicButton'
import { playText, stopPlayback, unlockAudio, type PlaybackOutcome } from './tts'
import type { SpeechEvents, Vad } from './vad'

// Canonical tests for tapping the mic to stop a hands-free conversation
// (speech#25): the tap silences the reply playing and the reply still on its
// way, while the failure paths that end a conversation leave playback alone,
// and the next conversation speaks again. They run in a consumer's vitest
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
// tts.ts creates its shared element once per module load, so one instance
// serves every test (reset in beforeEach); audio[0] is always that element.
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
const speak = vi.fn(async () => new Response(new Blob([new Uint8Array([1])])))

class FakeMediaRecorder {}

beforeEach(() => {
  if (audio[0]) Object.assign(audio[0], { src: '', currentTime: 0, duration: NaN, onended: null })
  audio[0]?.pause.mockClear()
  play.mockReset().mockResolvedValue(undefined)
  pause.mockReset()
  resume.mockReset()
  destroy.mockReset()
  transcribe.mockReset()
  speak.mockClear()
  vi.mocked(unlockAudio).mockReset()
  vi.stubGlobal('Audio', FakeAudio)
  vi.stubGlobal('URL', FakeURL)
  vi.stubGlobal('fetch', speak)
  vi.stubGlobal('MediaRecorder', FakeMediaRecorder)
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: vi.fn() },
  })
  createVad.mockReset().mockImplementation(async (e: SpeechEvents) => {
    events = e
    return vad
  })
})

afterEach(() => {
  // tts.ts state is module-wide: a reply left playing would stall the next
  // test's conversation start, which waits for audio to go idle.
  stopPlayback()
  vi.unstubAllGlobals()
})

type Props = React.ComponentProps<typeof MicButton>

/** Open a hands-free conversation and wait for the mic to be listening. */
async function startConversation(props: Partial<Props>) {
  render(<MicButton onTranscript={vi.fn()} disabled={false} {...props} />)
  await tapToStart()
}

async function tapToStart() {
  createVad.mockClear()
  fireEvent.click(screen.getByRole('button', { name: /start voice conversation/i }))
  await waitFor(() => expect(createVad).toHaveBeenCalled())
  await act(async () => {})
}

/** The user says something; the mic hands it to transcription. */
async function say(text: string | null) {
  transcribe.mockResolvedValueOnce(text)
  await act(async () => {
    events.onSpeechEnd(new Float32Array(16))
  })
}

function tapToStop() {
  fireEvent.click(screen.getByRole('button', { name: /stop listening/i }))
}

/** A host like conductor's: the turn awaits the agent, then the spoken reply. */
function host() {
  let think: () => void = () => {}
  const outcomes: PlaybackOutcome[] = []
  const onTranscript = vi.fn(async () => {
    await new Promise<void>((resolve) => (think = resolve))
    outcomes.push(await playText('Here is what I found.'))
  })
  return { onTranscript, outcomes, answer: () => act(async () => think()) }
}

describe('tapping stop (speech#25)', () => {
  it('cuts off the reply that is playing', async () => {
    const { onTranscript, outcomes, answer } = host()
    await startConversation({ onTranscript })
    await say('what is on my calendar')
    await answer()
    await waitFor(() => expect(play).toHaveBeenCalled())

    act(() => tapToStop())
    expect(audio[0].pause).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(outcomes).toEqual(['interrupted']))
    expect(screen.getByRole('button', { name: /start voice conversation/i })).toBeInTheDocument()
  })

  it('drops the reply still on its way: the agent was thinking at the tap', async () => {
    const { onTranscript, outcomes, answer } = host()
    await startConversation({ onTranscript })
    await say('what is on my calendar')
    act(() => tapToStop())
    expect(destroy).toHaveBeenCalled()

    await answer()
    await waitFor(() => expect(outcomes).toEqual(['interrupted']))
    expect(speak).not.toHaveBeenCalled()
    expect(play).not.toHaveBeenCalled()
  })

  it('speaks again in the next conversation', async () => {
    let calls = 0
    const outcomes: PlaybackOutcome[] = []
    const onTranscript = vi.fn(async () => {
      calls++
      // The first turn never finishes; the second answers at once.
      if (calls === 1) await new Promise(() => {})
      outcomes.push(await playText('Second answer.'))
    })
    await startConversation({ onTranscript })
    await say('first')
    act(() => tapToStop())

    await tapToStart()
    await say('second')
    await waitFor(() => expect(play).toHaveBeenCalled())
    expect(speak).toHaveBeenCalledTimes(1)
    await act(async () => audio[0].onended?.())
    await waitFor(() => expect(outcomes).toEqual(['ended']))
  })

  it('leaves a reply alone when the conversation ends because voice is unavailable', async () => {
    await startConversation({})
    void playText('A reply from a typed turn.')
    await waitFor(() => expect(play).toHaveBeenCalled())
    await say(null)
    expect(await screen.findByRole('alert')).toHaveTextContent(/unavailable/i)
    expect(audio[0].pause).not.toHaveBeenCalled()
    // …and the next reply is spoken as usual.
    play.mockClear()
    void playText('Another reply.')
    await waitFor(() => expect(play).toHaveBeenCalled())
  })

  it('leaves a reply alone when a turn throws', async () => {
    const onTranscript = vi.fn(async () => {
      void playText('Something went wrong.')
      throw new Error('boom')
    })
    await startConversation({ onTranscript })
    await say('hello')
    expect(await screen.findByRole('alert')).toHaveTextContent(/stopped/i)
    await waitFor(() => expect(play).toHaveBeenCalled())
    expect(audio[0].pause).not.toHaveBeenCalled()
  })
})
