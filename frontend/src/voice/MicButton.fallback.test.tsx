import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MicButton } from './MicButton'
import type { SpeechEvents, Vad } from './vad'

// Canonical tests for the hands-free detector's failure paths and the
// push-to-talk fallback: a stale-build reload starts no recording
// (speech#24), the detector is torn down when the page goes away and an
// out-of-memory failure says what fixes it (speech#8), and the push-to-talk
// clip is named for what the browser recorded (speech#29). They run in a
// consumer's vitest setup next to its vendored copies; the VAD,
// transcription, playback and icons are stubbed.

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

const pause = vi.fn()
const resume = vi.fn()
const destroy = vi.fn()
const vad: Vad = { pause, resume, destroy }

/** Push-to-talk's recorder, recording in `mimeType`. */
class FakeMediaRecorder {
  static instances: FakeMediaRecorder[] = []
  static mimeType = 'audio/webm'
  mimeType = FakeMediaRecorder.mimeType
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
    this.ondataavailable?.({ data: new Blob(['audio']) })
    this.onstop?.()
  }
}

const stopTrack = vi.fn()
const getUserMedia = vi.fn()

beforeEach(() => {
  pause.mockReset()
  resume.mockReset()
  destroy.mockReset()
  stopTrack.mockReset()
  transcribe.mockReset()
  FakeMediaRecorder.instances = []
  FakeMediaRecorder.mimeType = 'audio/webm'
  getUserMedia.mockReset().mockResolvedValue({ getTracks: () => [{ stop: stopTrack }] })
  vi.stubGlobal('MediaRecorder', FakeMediaRecorder)
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia },
  })
  createVad.mockReset().mockResolvedValue(vad)
})

afterEach(() => {
  vi.unstubAllGlobals()
})

function tapToStart() {
  fireEvent.click(screen.getByRole('button', { name: /start voice conversation/i }))
}

describe('a stale build reloading the page (speech#24)', () => {
  it('starts no push-to-talk recording in the moment before the reload', async () => {
    createVad.mockResolvedValue('reloading')
    render(<MicButton onTranscript={vi.fn()} disabled={false} />)
    tapToStart()
    await waitFor(() => expect(createVad).toHaveBeenCalled())
    await act(async () => {})
    expect(getUserMedia).not.toHaveBeenCalled()
    expect(FakeMediaRecorder.instances).toHaveLength(0)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /stop recording/i })).not.toBeInTheDocument()
  })

  it('still falls back to push-to-talk for any other failure', async () => {
    createVad.mockResolvedValue(null)
    render(<MicButton onTranscript={vi.fn()} disabled={false} />)
    tapToStart()
    await screen.findByRole('button', { name: /stop recording/i })
  })
})

describe('the page going away (speech#8)', () => {
  it('tears the detector down on pagehide, so its memory is released before a reload', async () => {
    render(<MicButton onTranscript={vi.fn()} disabled={false} />)
    tapToStart()
    await screen.findByRole('button', { name: /stop listening/i })

    act(() => {
      window.dispatchEvent(new Event('pagehide'))
    })
    expect(destroy).toHaveBeenCalledTimes(1)
    // Shown again from the back/forward cache, the mic is ready to start.
    expect(screen.getByRole('button', { name: /start voice conversation/i })).toBeInTheDocument()
  })

  it('tears down a detector that finishes loading after the page was hidden', async () => {
    let loaded: (v: Vad) => void = () => {}
    createVad.mockReturnValue(new Promise<Vad>((resolve) => (loaded = resolve)))
    render(<MicButton onTranscript={vi.fn()} disabled={false} />)
    tapToStart()
    await waitFor(() => expect(createVad).toHaveBeenCalled())
    act(() => {
      window.dispatchEvent(new Event('pagehide'))
    })
    await act(async () => loaded(vad))
    expect(destroy).toHaveBeenCalledTimes(1)
  })

  it('releases a push-to-talk recording on pagehide', async () => {
    createVad.mockResolvedValue(null)
    render(<MicButton onTranscript={vi.fn()} disabled={false} />)
    tapToStart()
    await screen.findByRole('button', { name: /stop recording/i })
    act(() => {
      window.dispatchEvent(new Event('pagehide'))
    })
    expect(stopTrack).toHaveBeenCalled()
    expect(transcribe).not.toHaveBeenCalled()
  })

  it('leaves an idle mic alone', () => {
    render(<MicButton onTranscript={vi.fn()} disabled={false} />)
    act(() => {
      window.dispatchEvent(new Event('pagehide'))
    })
    expect(destroy).not.toHaveBeenCalled()
  })

  it('says to open a new tab, not the raw error, when the detector runs out of memory', async () => {
    createVad.mockImplementation(async (events: SpeechEvents) => {
      events.onUnavailable?.(
        "no available backend found. ERR: [wasm] RangeError: Out of memory, [cpu] Error: previous call to 'initWasm()' failed.",
      )
      return null
    })
    render(<MicButton onTranscript={vi.fn()} disabled={false} />)
    tapToStart()
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/close this tab and open a new one/i)
    expect(alert.textContent).not.toMatch(/RangeError|initWasm/)
  })

  it('still shows any other reason as it is', async () => {
    createVad.mockImplementation(async (events: SpeechEvents) => {
      events.onUnavailable?.('no AudioWorklet')
      return null
    })
    render(<MicButton onTranscript={vi.fn()} disabled={false} />)
    tapToStart()
    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Hands-free unavailable (no AudioWorklet) — tap-to-talk instead.',
    )
  })
})

describe('the push-to-talk clip’s name (speech#29)', () => {
  beforeEach(() => {
    createVad.mockResolvedValue(null)
  })

  it.each([
    ['audio/mp4', 'clip.mp4'], // iOS Safari
    ['audio/mp4;codecs=mp4a.40.2', 'clip.mp4'],
    ['audio/ogg;codecs=opus', 'clip.ogg'], // Firefox
    ['audio/webm;codecs=opus', 'clip.webm'], // Chrome
    ['', 'clip.webm'], // the browser didn't say
  ])('names a %s recording %s', async (mimeType, name) => {
    FakeMediaRecorder.mimeType = mimeType
    transcribe.mockResolvedValue('hello')
    render(<MicButton onTranscript={vi.fn()} disabled={false} />)
    tapToStart()
    fireEvent.click(await screen.findByRole('button', { name: /stop recording/i }))
    await waitFor(() => expect(transcribe).toHaveBeenCalled())
    expect(transcribe.mock.calls[0][1]).toBe(name)
  })
})
