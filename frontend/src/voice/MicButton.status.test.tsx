import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { VoiceStatus } from './api'
import { MicButton } from './MicButton'
import type { SpeechEvents, Vad } from './vad'

// Canonical tests for voice status in MicButton (speech#14): the host's
// `./api` resolves `voiceStatus()` from `GET /api/voice/status`, and the mic
// greys with the app's reason when voice can't listen. They run in a
// consumer's vitest setup next to its vendored copies; the host's api, the
// VAD, tts, the WAV encoder and the icons are stubbed.

const transcribe = vi.hoisted(() => vi.fn())
const voiceStatus = vi.hoisted(() => vi.fn())
const createVad = vi.hoisted(() => vi.fn())
vi.mock('./api', () => ({ transcribe, voiceStatus }))
vi.mock('./vad', () => ({ createVad }))
vi.mock('./wav', () => ({ encodeWav: () => new Blob(['wav']) }))
vi.mock('./icons', () => ({ MicIcon: () => null, ListeningIcon: () => null }))
vi.mock('./tts', () => ({
  unlockAudio: vi.fn(),
  audioIdle: vi.fn(async () => {}),
  stopPlayback: vi.fn(),
  takeHeard: vi.fn(() => null),
  startVoiceSession: vi.fn(),
  endVoiceSession: vi.fn(),
  spokenSince: vi.fn(() => []),
  isEcho: vi.fn(() => false),
}))

const DOWN = 'Voice is down right now — try again in a bit'
const OFF = "Voice isn't set up here"
const SPEAK_DOWN = 'Spoken replies are down right now'

const UP: VoiceStatus = { listen: { ok: true, reason: null }, speak: { ok: true, reason: null } }
const LISTEN_DOWN: VoiceStatus = {
  listen: { ok: false, reason: DOWN },
  speak: { ok: true, reason: null },
}
const VOICE_OFF: VoiceStatus = {
  listen: { ok: false, reason: OFF },
  speak: { ok: false, reason: "Spoken replies aren't set up here" },
}
const SPEAK_ONLY_DOWN: VoiceStatus = {
  listen: { ok: true, reason: null },
  speak: { ok: false, reason: SPEAK_DOWN },
}

const vad: Vad = { pause: vi.fn(), resume: vi.fn(), destroy: vi.fn() }
let events: SpeechEvents

class FakeMediaRecorder {}

beforeEach(() => {
  transcribe.mockReset()
  voiceStatus.mockReset().mockResolvedValue(UP)
  createVad.mockReset().mockImplementation(async (e: SpeechEvents) => {
    events = e
    return vad
  })
  vi.stubGlobal('MediaRecorder', FakeMediaRecorder)
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: vi.fn() },
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

/** Render the mic and let the mount check land. */
async function renderMic(props: Partial<React.ComponentProps<typeof MicButton>> = {}) {
  render(<MicButton onTranscript={vi.fn()} disabled={false} {...props} />)
  await waitFor(() => expect(voiceStatus).toHaveBeenCalledTimes(1))
  await act(async () => {})
}

const mic = () => screen.getByRole('button')

function showPage() {
  act(() => {
    document.dispatchEvent(new Event('visibilitychange'))
  })
}

describe('voice status on mount', () => {
  it('leaves the mic live when voice is up', async () => {
    await renderMic()
    expect(mic()).toHaveClass('mic-idle')
    expect(mic()).toHaveAttribute('title', 'Start voice conversation')
    expect(mic()).not.toHaveAttribute('aria-disabled')
  })

  it('greys the mic with the reason when voice is down', async () => {
    voiceStatus.mockResolvedValue(LISTEN_DOWN)
    await renderMic()
    expect(mic()).toHaveClass('mic-button', 'mic-unavailable')
    expect(mic()).toHaveAttribute('aria-disabled', 'true')
    expect(mic()).toHaveAttribute('title', DOWN)
    expect(mic()).toHaveAccessibleName('Voice input unavailable')
  })

  it('greys the mic with the reason when voice is not set up', async () => {
    voiceStatus.mockResolvedValue(VOICE_OFF)
    await renderMic()
    expect(mic()).toHaveClass('mic-unavailable')
    expect(mic()).toHaveAttribute('title', OFF)
  })

  it('keeps the old mic when the app cannot tell', async () => {
    voiceStatus.mockResolvedValue(null)
    await renderMic()
    expect(mic()).toHaveClass('mic-idle')
    fireEvent.click(mic())
    await screen.findByRole('button', { name: /stop listening/i })
    expect(createVad).toHaveBeenCalled()
  })

  it('treats a status call that rejects as cannot tell', async () => {
    voiceStatus.mockRejectedValue(new Error('host bug'))
    await renderMic()
    expect(mic()).toHaveClass('mic-idle')
  })

  it('only notes on the title when replies will not be spoken', async () => {
    voiceStatus.mockResolvedValue(SPEAK_ONLY_DOWN)
    await renderMic()
    expect(mic()).toHaveClass('mic-idle')
    expect(mic()).toHaveAttribute('title', `Start voice conversation\n${SPEAK_DOWN}`)
    expect(mic()).toHaveAccessibleName('Start voice conversation')
    fireEvent.click(mic())
    await screen.findByRole('button', { name: /stop listening/i })
  })

  it('lets the unsupported browser state win, without asking', async () => {
    vi.stubGlobal('MediaRecorder', undefined)
    voiceStatus.mockResolvedValue(LISTEN_DOWN)
    render(<MicButton onTranscript={vi.fn()} disabled={false} />)
    await act(async () => {})
    expect(mic()).toHaveClass('mic-unsupported')
    expect(voiceStatus).not.toHaveBeenCalled()
  })
})

describe('checking again', () => {
  it('asks again when the page is shown or focused, one request at a time', async () => {
    await renderMic()
    voiceStatus.mockResolvedValue(LISTEN_DOWN)
    act(() => {
      document.dispatchEvent(new Event('visibilitychange'))
      window.dispatchEvent(new Event('focus'))
    })
    await waitFor(() => expect(mic()).toHaveClass('mic-unavailable'))
    expect(voiceStatus).toHaveBeenCalledTimes(2)
  })

  it('does not ask while the page is hidden', async () => {
    await renderMic()
    vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden')
    showPage()
    expect(voiceStatus).toHaveBeenCalledTimes(1)
  })

  it('skips the tap check while a "can listen" answer is fresh', async () => {
    await renderMic()
    fireEvent.click(mic())
    await screen.findByRole('button', { name: /stop listening/i })
    expect(voiceStatus).toHaveBeenCalledTimes(1)
  })

  it('checks on the tap once the answer is stale, and stays idle if voice went down', async () => {
    const now = vi.spyOn(Date, 'now').mockReturnValue(1_000_000)
    await renderMic()
    now.mockReturnValue(1_000_000 + 10_001)
    voiceStatus.mockResolvedValue(LISTEN_DOWN)
    fireEvent.click(mic())

    expect(await screen.findByRole('alert')).toHaveTextContent(DOWN)
    expect(voiceStatus).toHaveBeenCalledTimes(2)
    expect(createVad).not.toHaveBeenCalled()
    expect(mic()).toHaveClass('mic-unavailable')
  })

  it('a tap on the greyed mic starts listening once voice is back', async () => {
    voiceStatus.mockResolvedValue(LISTEN_DOWN)
    await renderMic()
    voiceStatus.mockResolvedValue(UP)
    fireEvent.click(mic())
    await screen.findByRole('button', { name: /stop listening/i })
    expect(createVad).toHaveBeenCalledTimes(1)
  })

  it('a tap on the greyed mic says why when voice is still down', async () => {
    voiceStatus.mockResolvedValue(LISTEN_DOWN)
    await renderMic()
    fireEvent.click(mic())
    expect(await screen.findByRole('alert')).toHaveTextContent(DOWN)
    expect(voiceStatus).toHaveBeenCalledTimes(2)
    expect(createVad).not.toHaveBeenCalled()
    expect(mic()).toHaveClass('mic-unavailable')
  })

  it('a tap on the greyed mic only says why while the host has it disabled', async () => {
    voiceStatus.mockResolvedValue(LISTEN_DOWN)
    await renderMic({ disabled: true })
    fireEvent.click(mic())
    expect(screen.getByRole('alert')).toHaveTextContent(DOWN)
    expect(voiceStatus).toHaveBeenCalledTimes(1)
  })
})

describe('an open conversation', () => {
  async function openConversation() {
    await renderMic()
    fireEvent.click(mic())
    await screen.findByRole('button', { name: /stop listening/i })
  }

  it('is not greyed or checked between utterances', async () => {
    const onTranscript = vi.fn(async () => {})
    render(<MicButton onTranscript={onTranscript} disabled={false} />)
    await waitFor(() => expect(voiceStatus).toHaveBeenCalledTimes(1))
    fireEvent.click(mic())
    await screen.findByRole('button', { name: /stop listening/i })
    transcribe.mockResolvedValue('add a task')
    await act(async () => events.onSpeechEnd(new Float32Array(16)))
    await act(async () => events.onSpeechEnd(new Float32Array(16)))
    await waitFor(() => expect(onTranscript).toHaveBeenCalledTimes(2))
    expect(voiceStatus).toHaveBeenCalledTimes(1)
  })

  it('stays escapable when a re-check says voice is down', async () => {
    await openConversation()
    voiceStatus.mockResolvedValue(LISTEN_DOWN)
    showPage()
    await waitFor(() => expect(voiceStatus).toHaveBeenCalledTimes(2))
    await act(async () => {})
    expect(screen.getByRole('button', { name: /stop listening/i })).toBeInTheDocument()
    fireEvent.click(mic())
    // Ended: back to idle, which is now the greyed mic.
    expect(mic()).toHaveClass('mic-unavailable')
  })

  it('a failed transcription checks again, greying the mic if voice is down', async () => {
    await openConversation()
    voiceStatus.mockResolvedValue(LISTEN_DOWN)
    transcribe.mockResolvedValue(null)
    await act(async () => events.onSpeechEnd(new Float32Array(16)))
    expect(await screen.findByRole('alert')).toHaveTextContent(/unavailable/i)
    await waitFor(() => expect(mic()).toHaveClass('mic-unavailable'))
    expect(mic()).toHaveAttribute('title', DOWN)
  })
})
