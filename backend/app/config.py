from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The workspace root — the parent of the conductor repo — computed from this
# file's location so the dev default holds no matter where the repo is checked
# out. config.py lives at <repo>/backend/app/config.py, so parents[3] is the
# directory that contains the conductor repo and its sibling app clones (each
# with an app.yaml conductor discovers). Docker overrides this via
# FLEET_MANIFEST_DIR=/fleet (a read-only mount of that same directory).
_WORKSPACE_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    # env_ignore_empty: an empty env var (e.g. a blank optional value in a
    # compose .env) is treated as unset and falls back to the default, rather
    # than being parsed as "" — which would crash a typed-optional field.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_ignore_empty=True
    )

    app_env: str = "development"

    # The household's timezone (#130), an IANA name: every "today", calendar
    # and recalled day is in it (app/clock.py); storage stays UTC. Env only;
    # an unknown name fails startup.
    conductor_timezone: str = "America/Denver"

    @field_validator("conductor_timezone")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"CONDUCTOR_TIMEZONE {value!r} is not an IANA timezone") from exc
        return value

    # SQLite file for conversations + the delegate-thread map, relative to
    # backend/ (where dev commands run). Docker overrides with an absolute
    # /data path backed by a volume.
    database_url: str = "sqlite:///../data/conductor.db"

    # Host the API binds to. Constitution default is loopback-only; set to
    # "0.0.0.0" in .env to expose the API on the LAN.
    api_host: str = "127.0.0.1"

    # Comma-separated IPs/CIDRs of trusted reverse proxies (the nginx
    # container's compose subnet, in docker). Only requests from these peers
    # get their client key from X-Forwarded-For; see app/api/request_ip.py.
    trusted_proxy_ips: str = ""

    # Per-IP requests/min on the one model-calling endpoint
    # (POST /agent/conversations/{id}/messages).
    agent_messages_per_min: int = 10

    # Port the dev API binds to (`python -m app.main`). 8301 sits in
    # conductor's 8300-8399 workspace block (8300 is the docker-published
    # frontend). The docker image binds its own container-internal port in
    # the Dockerfile CMD, independent of this.
    api_port: int = 8301

    # Explicit CORS allow-list (the local Vite dev server, port 5174 — 5173
    # is PCC's).
    cors_origins: list[str] = [
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ]
    # Also allow the Vite dev server when loaded from a private-LAN address
    # (host IP may change via DHCP, so match the range rather than a fixed IP).
    cors_origin_regex: str | None = (
        r"http://(localhost|127\.0\.0\.1"
        r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|192\.168\.\d{1,3}\.\d{1,3}"
        r"|172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}):5174"
    )

    # --- LLM provider (shared gemma-4-12b behind llama-swap) -----------------
    # These are the connection settings; the sampling/thinking values that are
    # model knowledge live in the model's profile (app/ai/profiles/, named for
    # the model; a model with no file runs on the server's sampling).
    llamacpp_base_url: str = "http://127.0.0.1:8200/v1"
    llamacpp_model: str = "qwen4-35b-a3b"
    # No read timeout by default: a call takes as long as the model needs
    # (2026-12-04, no time limit on a model anywhere).
    llamacpp_timeout_seconds: float | None = None

    # STANDARD.md §3's completion cap for a call that names none (each prompt
    # names its own, under the model profile's per-role cap). A plan's length
    # has its own ceiling (app/ai/plan.py, 12 steps); turns have no iteration
    # or call caps (#75).
    conductor_max_tokens: int = 2048
    # The planner's sampling temperature (#150), over the model profile's.
    # Unset: the profile's (1.0 on the 12B, as every role has). Only the A/B
    # (docs/agent-evals.md) sets it.
    conductor_planner_temperature: float | None = None

    @field_validator("conductor_planner_temperature")
    @classmethod
    def _sane_temperature(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 2.0:
            raise ValueError("CONDUCTOR_PLANNER_TEMPERATURE must be between 0 and 2")
        return value

    # A completed turn's reply is the narrator's (#65, app/ai/narrator.py).
    # Off replies with the code-built record: an A/B switch for the evals.
    conductor_narrator: bool = True
    # The job watcher (#76, app/services/job_watcher.py): polls running jobs
    # and posts one note when each ends. Off in tests (they drive it directly).
    conductor_job_watcher: bool = True
    # The escalation lane (#78, app/ai/think.py): a plan's `think` step runs
    # as a background job on this model (thinking on, json_schema), and its
    # proposal waits for the person's yes. Off: a `think` step is not run and
    # code says so (#75). No timeout by default: a thought takes as long as it
    # takes (2026-12-04).
    # The thinker runs inside the job watcher, so with the watcher off the lane
    # is off too (#294): read `thinking`, never this switch alone.
    conductor_think: bool = True
    conductor_think_model: str = "qwen4-35b-a3b"
    conductor_think_timeout_seconds: float | None = None
    # Diagnostics (#62), both off by default. One JSONL record per turn
    # (app/ai/trace.py), and the exact bytes of every model call
    # (app/ai/context_capture.py; heavy, a debugging switch).
    conductor_trace_path: Path | None = None
    conductor_context_path: Path | None = None
    # A debugging switch, off by default: every utterance's audio and the
    # text heard from it are saved in this directory, to measure speech
    # models against the person's real voice. Turn it off and delete the
    # directory when the measuring is done.
    conductor_voice_capture_dir: Path | None = None

    # --- recall by meaning (shared workspace embeddings service) ------------
    # ../embeddings/: EmbeddingGemma 2 on 8600, OpenAI /v1/embeddings (#147).
    # Every recall and state-block match ranks turns by meaning beside shared
    # words. Off or unreachable: word overlap alone. A slow service is waited for
    # (#295: it shares the CPU with the model); no read limit on its calls.
    conductor_embeddings: bool = True
    embeddings_base_url: str = "http://127.0.0.1:8600/v1"
    # Saved facts by meaning (#204): an app ask that is no read, whose words
    # share no two terms with any fact, may carry the one fact it clearly
    # means (``facts.nearest``). Needs the service above; off, words alone.
    conductor_facts_by_meaning: bool = True

    # --- voice (shared workspace speech service) -----------------------------
    # ../speech/: Speaches STT on 8400, Kokoro-FastAPI TTS on 8410. Env var
    # names are the fleet voice contract's (../agent-standard/voice.md). Unset
    # or empty speech_base_url = voice off: /api/voice endpoints answer 503,
    # everything else untouched. (Compose supplies a default; an empty value in
    # .env is how a deploy turns voice off, #276.)
    speech_base_url: str | None = None
    # TTS on its own server (the house-voice Kokoro container), required for
    # spoken replies: unset means /api/voice/speak fails (502) while
    # transcription still works (speech#12).
    tts_base_url: str | None = None
    stt_model: str = "Systran/faster-whisper-small"
    tts_model: str = "speaches-ai/Kokoro-82M-v1.0-ONNX"
    tts_voice: str = "af_heart"

    # Per-IP cap on the /voice endpoints, rate-limited like the agent surface.
    # STT/TTS round-trips are cheap CPU work but proxy to a shared service;
    # 30/min covers a lively hands-free conversation with headroom (the ack
    # beats during slow delegated turns ride this budget too).
    voice_requests_per_min: int = 30

    # Per-IP cap on the fleet action proxy (`app/api/routes_fleet.py`). Higher
    # than the agent surface because that is the whole point of it: one answer
    # per click, given by somebody working down a list at their own speed, with
    # no model turn behind any of them. Still capped — a page in a loop is a
    # page in a loop.
    fleet_actions_per_min: int = 120

    # --- fleet discovery + delegation ---------------------------------------
    # Where to find the fleet manifests: one `<app>/app.yaml` per sibling app.
    # Dev default is the workspace root (parent of this repo); docker sets
    # FLEET_MANIFEST_DIR=/fleet (a read-only mount of that directory).
    fleet_manifest_dir: Path = _WORKSPACE_ROOT

    # Rewrites the HOST half of every manifest's `upstream` (host:port) — the
    # port is always kept. Empty means "use the manifest host verbatim" (dev,
    # where apps are reachable on 127.0.0.1). Docker sets
    # FLEET_UPSTREAM_HOST=host.docker.internal so the container reaches apps
    # bound on the host.
    fleet_upstream_host: str = ""

    @property
    def thinking(self) -> bool:
        """Whether a think is filed (#78): the lane is on and the job watcher
        that hands think jobs to the thinker runs (#294). With the watcher off
        nothing would ever run one, so code says the lane is off instead of
        promising an answer that never comes. The one switch every reader uses."""
        return self.conductor_think and self.conductor_job_watcher


@lru_cache
def get_settings() -> Settings:
    return Settings()
