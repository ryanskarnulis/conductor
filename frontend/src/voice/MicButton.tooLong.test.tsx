import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MicButton } from './MicButton'
import { playText, stopPlayback, unlockAudio } from './tts'
import type { SpeechEvents, Vad } from './vad'

// Canonical tests for a recording over the voice route's size cap (speech#17):
// the host's `./api` resolves `{ tooLong: true }` for a 413, and MicButton says
// "That recording was too long" — hands-free keeps listening, push-to-talk goes
// back to idle. They run in a consumer's vitest setup next to its vendored
// copies; transcription, the VAD (no AudioWorklet in jsdom), the WAV encoder
// and the host's icons are stubbed, tts.ts is real over a fake <audio>.

const transcribe = vi.hoisted(() => vi.fn())
const createVad = vi.hoisted(() => vi.fn())
// Voice status unknown (null): the mic behaves as before speech#14.
vi.mock('./api', () => ({ transcribe, voiceStatus: vi.fn(async () => null) }))
vi.mock('./vad', () => ({ createVad }))
vi.mock('./wav', () => ({ encodeWav: () => new Blob(['wav']) }))
vi.mock('./icons', () => ({ MicIcon: () => null, ListeningIcon: () => null }))
vi.mock('./tts', async () => ({
  ...(await vi.importActual<typeof import('./tts')>('./tts')),
  unlockAudio: vi.fn(), // a pure user-gesture side effect; jsdom cannot play
}))

const TOO_LONG = 'That recording was too long'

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

const getUserMedia = vi.fn()

beforeEach(() => {
  if (audio[0]) Object.assign(audio[0], { src: '', currentTime: 0, duration: NaN, onended: null })
  play.mockReset().mockResolvedValue(undefined)
  pause.mockReset()
  resume.mockReset()
  destroy.mockReset()
  transcribe.mockReset()
  vi.mocked(unlockAudio).mockReset()
  FakeMediaRecorder.instances = []
  getUserMedia.mockReset().mockResolvedValue({ getTracks: () => [{ stop: vi.fn() }] })
  vi.stubGlobal('Audio', FakeAudio)
  vi.stubGlobal('URL', FakeURL)
  vi.stubGlobal('fetch', vi.fn(async () => new Response(new Blob([new Uint8Array([1])]))))
  vi.stubGlobal('MediaRecorder', FakeMediaRecorder)
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia },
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

/** Open a hands-free conversation and wait for the mic to be listening. */
async function startConversation(props: Partial<React.ComponentProps<typeof MicButton>>) {
  render(<MicButton onTranscript={vi.fn()} disabled={false} {...props} />)
  fireEvent.click(screen.getByRole('button', { name: /start voice conversation/i }))
  await screen.findByRole('button', { name: /stop listening/i })
}

/** The user says something; transcription answers `result`. */
async function say(result: unknown) {
  transcribe.mockResolvedValueOnce(result)
  await act(async () => {
    events.onSpeechEnd(new Float32Array(16))
  })
}

describe('a recording over the size cap, hands-free', () => {
  it('says it was too long and keeps listening', async () => {
    const onTranscript = vi.fn()
    await startConversation({ onTranscript })
    await say({ tooLong: true })

    expect(await screen.findByRole('alert')).toHaveTextContent(TOO_LONG)
    expect(screen.getByRole('alert').textContent).toBe(TOO_LONG)
    expect(onTranscript).not.toHaveBeenCalled()
    // The conversation is still open: the mic reopened, nothing torn down.
    await waitFor(() => expect(resume).toHaveBeenCalled())
    expect(destroy).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: /stop listening/i })).toHaveClass('mic-listening')
  })

  it('hears the next utterance, and clears the line once one gets through', async () => {
    const onTranscript = vi.fn(async () => {})
    await startConversation({ onTranscript })
    await say({ tooLong: true })
    await screen.findByRole('alert')

    await say('what is on my calendar')
    await waitFor(() => expect(onTranscript).toHaveBeenCalledWith('what is on my calendar', undefined))
    await waitFor(() => expect(screen.queryByRole('alert')).not.toBeInTheDocument())
    expect(screen.getByRole('button', { name: /stop listening/i })).toBeInTheDocument()
  })

  it('still ends the conversation when voice is unavailable', async () => {
    await startConversation({})
    await say(null)
    expect(await screen.findByRole('alert')).toHaveTextContent(/unavailable/i)
    expect(destroy).toHaveBeenCalled()
    expect(screen.getByRole('button', { name: /start voice conversation/i })).toBeInTheDocument()
  })

  it('keeps a cut reply\'s report for the utterance that gets through (barge-in)', async () => {
    const onTranscript = vi.fn(async () => {
      if (onTranscript.mock.calls.length === 1) void playText('x'.repeat(100))
    })
    await startConversation({ onTranscript, bargeIn: true })
    await say('tell me about saturday')
    await waitFor(() => expect(play).toHaveBeenCalled())
    audio[0].duration = 4
    audio[0].currentTime = 1
    act(() => events.onSustainedSpeech!())
    await act(async () => {})

    await say({ tooLong: true })
    await screen.findByRole('alert')
    await say('no, sunday')
    await waitFor(() => expect(onTranscript).toHaveBeenCalledTimes(2))
    expect(onTranscript.mock.calls[1]).toEqual([
      'no, sunday',
      undefined,
      { playedMs: 1000, totalMs: 4000, heardChars: 25, totalChars: 100 },
    ])
  })
})

describe('a recording over the size cap, push-to-talk', () => {
  beforeEach(() => {
    createVad.mockResolvedValue(null)
  })

  it('says it was too long and goes back to idle, sending nothing', async () => {
    const onTranscript = vi.fn()
    render(<MicButton onTranscript={onTranscript} disabled={false} />)
    fireEvent.click(screen.getByRole('button', { name: /start voice conversation/i }))
    await waitFor(() => expect(FakeMediaRecorder.instances).toHaveLength(1))

    transcribe.mockResolvedValueOnce({ tooLong: true })
    fireEvent.click(screen.getByRole('button', { name: /stop recording/i }))

    expect(await screen.findByRole('alert')).toHaveTextContent(TOO_LONG)
    expect(onTranscript).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: /start voice conversation/i })).toBeEnabled()
  })
})
