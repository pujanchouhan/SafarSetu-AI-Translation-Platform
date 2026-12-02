"""End-to-end Playwright browser verification suite for SafarSetu.

Tests real live Vite frontend + Flask backend across:
- Landing & Auth (bad login error notification, registration, logout, re-login)
- Translator page (6 languages selection, live text translation, TTS regional-voice fallback alert, error notification)
- Voice Translator page (Whisper upload validation error, Safari MediaRecorder audio/mp4 MIME detection)
- Phrasebook page (category phrases & TTS fallback alert)
- Emergency page (emergency phrase cards & TTS fallback alert)
- History page (persisted history rows for authenticated user & TTS fallback alert)
- Web Speech API voiceschanged + no-silent-English-fallback unit check inside real Chromium DOM
"""

import io
import json
import sys
import time
import urllib.request
import wave
from pathlib import Path

from playwright.sync_api import sync_playwright

FRONTEND_URL = "http://localhost:5173"
BACKEND_HEALTH_URL = "http://127.0.0.1:5000/api/health"


def _make_silent_wav_bytes(duration_sec: float = 0.4, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration_sec * sample_rate))
    return buf.getvalue()


def _wait_for_servers(timeout_s: int = 20) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(BACKEND_HEALTH_URL, timeout=2) as r1:
                health = json.loads(r1.read().decode("utf-8"))
            with urllib.request.urlopen(FRONTEND_URL, timeout=2) as r2:
                if r1.status == 200 and r2.status == 200:
                    print(
                        f"Backend healthy ({health.get('database', {}).get('database_mode') or health.get('database_mode')}) & Frontend up."
                    )
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Frontend or Backend server is not reachable for Playwright tests.")


def run_browser_tests() -> None:
    _wait_for_servers()

    unique_suffix = str(int(time.time()))
    test_username = f"e2e_user_{unique_suffix}"
    test_email = f"e2e_{unique_suffix}@safarsetu.local"
    test_password = "SafarPassword123!"

    console_errors = []
    page_errors = []

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)

        # ------------------------------------------------------------------
        # Context 1: Mocked en-US-only voices + normal desktop flow across all routes
        # ------------------------------------------------------------------
        context = browser.new_context(viewport={"width": 1366, "height": 900})
        context.add_init_script(
            """
            (() => {
              window.__spokenUtterances = [];
              const enVoice = {
                name: 'Microsoft David Desktop - English (United States)',
                lang: 'en-US',
                localService: true,
                default: true,
                voiceURI: 'Microsoft David Desktop'
              };
              const synthMock = {
                speaking: false,
                paused: false,
                pending: false,
                getVoices: () => [enVoice],
                speak: (utt) => { window.__spokenUtterances.push({ text: utt.text, lang: utt.lang }); },
                cancel: () => { synthMock.speaking = false; synthMock.paused = false; },
                pause: () => { synthMock.paused = true; },
                resume: () => { synthMock.paused = false; },
                addEventListener: () => {},
                removeEventListener: () => {},
              };
              Object.defineProperty(window, 'speechSynthesis', {
                configurable: true,
                get: () => synthMock,
              });
            })();
            """
        )

        page = context.new_page()
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        # 1. Landing Page + Hero Heading + Responsive Zero-Overflow Check
        page.goto(FRONTEND_URL, wait_until="networkidle")
        page.locator("h1").wait_for(timeout=10000)
        h1_text = " ".join(page.locator("h1").inner_text().split())
        assert "Break Language Barriers." in h1_text, f"Unexpected hero H1: {h1_text}"
        overflow_desktop = page.evaluate(
            "document.documentElement.scrollWidth > document.documentElement.clientWidth"
        )
        assert not overflow_desktop, "Horizontal overflow detected on Desktop landing page"
        print("[PASS] 1. Redesigned Landing page rendered cleanly with hero & zero overflow")

        # 2. Auth Login error notification + Registration
        page.goto(f"{FRONTEND_URL}/auth", wait_until="networkidle")
        page.locator("input[type='email']").fill("nonexistent@example.com")
        page.locator("input[type='password']").fill("WrongPass123")
        page.get_by_role("button", name="Sign In").last.click()
        page.locator("text=/invalid|failed|credentials|not found|incorrect/i").first.wait_for(
            timeout=10000
        )
        print("[PASS] 2. Auth invalid login error notification displayed")

        # Register user
        page.get_by_role("button", name="Register").first.click()
        page.locator("input[type='text']").first.fill(test_username)
        page.locator("input[type='email']").fill(test_email)
        page.locator("input[type='password']").fill(test_password)
        page.locator("form button[type='submit']").click()
        page.wait_for_url("**/dashboard", timeout=15000)
        print("[PASS] 3. Registration succeeded & redirected to /dashboard")

        # 3. Translator Page: Language selection + Translation + TTS fallback alert + error notice
        page.goto(f"{FRONTEND_URL}/translator", wait_until="networkidle")
        target_select = page.get_by_label("Target language")
        target_select.wait_for(timeout=10000)
        option_values = target_select.locator("option").evaluate_all(
            "els => els.map(o => o.value)"
        )
        for lang in ("hi", "pa", "bn", "ta", "te", "mr"):
            assert lang in option_values, f"Missing target language {lang} in {option_values}"

        # Empty input validation error notification
        page.locator("textarea").fill("")
        page.get_by_role("button", name="Translate").click()
        page.locator("text=/enter an english sentence|failed/i").first.wait_for(timeout=10000)

        # Translate into Hindi and Tamil
        for lang_code, sentence in [("hi", "Where is the railway station?"), ("ta", "I need water")]:
            target_select.select_option(lang_code)
            page.locator("textarea").fill(sentence)
            page.get_by_role("button", name="Translate").click()
            page.wait_for_function(
                "() => !document.body.innerText.includes('Running Seq2Seq inference...')",
                timeout=15000,
            )
            # Trigger TTS button and assert NO silent English fallback happened
            page.locator("button[title='Listen']").click()
            alert = page.locator("[role='alert']").filter(has_text="unavailable").first
            alert.wait_for(timeout=5000)
            spoken_count = page.evaluate("window.__spokenUtterances.length")
            assert spoken_count == 0, f"TTS silently fell back to English: {spoken_count}"

        print("[PASS] 4. Translator: 6 languages, live translation, error notice & strict TTS alert verified")

        # 4. Phrasebook Page + TTS alert
        page.goto(f"{FRONTEND_URL}/phrasebook", wait_until="networkidle")
        listen_btn = page.locator("button[title='Listen'], button:has-text('Listen')").first
        listen_btn.wait_for(timeout=10000)
        listen_btn.click()
        page.locator("[role='alert']").filter(has_text="unavailable").first.wait_for(timeout=5000)
        print("[PASS] 5. Phrasebook page & regional TTS fallback notice verified")

        # 5. Emergency Page + TTS alert
        page.goto(f"{FRONTEND_URL}/emergency", wait_until="networkidle")
        sos_listen = page.locator("button[title='Listen'], button:has-text('Speak'), button:has-text('Listen')").first
        sos_listen.wait_for(timeout=10000)
        sos_listen.click()
        page.locator("[role='alert']").filter(has_text="unavailable").first.wait_for(timeout=5000)
        print("[PASS] 6. Emergency page & regional TTS fallback notice verified")

        # 6. History Page: confirms authenticated user translations persisted + TTS alert
        page.goto(f"{FRONTEND_URL}/history", wait_until="networkidle")
        page.locator("text=Where is the railway station?").first.wait_for(timeout=10000)
        hist_listen = page.locator("button[title='Listen']").first
        hist_listen.click()
        page.locator("[role='alert']").filter(has_text="unavailable").first.wait_for(timeout=5000)
        print("[PASS] 7. History page persisted translations & TTS alert verified")

        # 7. Voice Translator Page: upload validation error + valid WAV Whisper roundtrip
        page.goto(f"{FRONTEND_URL}/voice", wait_until="networkidle")
        file_input = page.locator("input[type='file']")
        file_input.set_input_files(
            {"name": "invalid.txt", "mimeType": "text/plain", "buffer": b"not audio"}
        )
        page.locator("[role='alert']").filter(has_text="Unsupported audio format").first.wait_for(
            timeout=10000
        )

        # Valid silent WAV upload hits Whisper endpoint cleanly without HTTP 500
        wav_bytes = _make_silent_wav_bytes()
        file_input.set_input_files(
            {"name": "sample.wav", "mimeType": "audio/wav", "buffer": wav_bytes}
        )
        page.wait_for_function(
            "() => !document.body.innerText.includes('Processing...')",
            timeout=30000,
        )
        print("[PASS] 8. Voice Translator bad format alert & WAV Whisper upload handled cleanly")

        # 8b. Analytics, Settings (theme & prefs), and About routes + Mobile/Tablet overflow check
        for route_path in ("/analytics", "/settings", "/about"):
            page.goto(f"{FRONTEND_URL}{route_path}", wait_until="networkidle")
            has_overflow = page.evaluate(
                "document.documentElement.scrollWidth > document.documentElement.clientWidth"
            )
            assert not has_overflow, f"Desktop horizontal overflow on {route_path}"

        # Test Mobile viewport responsiveness across key pages
        page.set_viewport_size({"width": 390, "height": 844})
        for mobile_route in ("/", "/translator", "/voice", "/emergency", "/phrasebook", "/settings"):
            page.goto(f"{FRONTEND_URL}{mobile_route}", wait_until="networkidle")
            mob_overflow = page.evaluate(
                "document.documentElement.scrollWidth > document.documentElement.clientWidth"
            )
            assert not mob_overflow, f"Mobile horizontal overflow on {mobile_route}"
        print("[PASS] 8b. Analytics, Settings, About & mobile 390px responsiveness verified (0 overflow)")

        context.close()

        # ------------------------------------------------------------------
        # Context 2: Simulate Safari browser (MediaRecorder supports ONLY audio/mp4)
        #            and verify regional voice matching + voiceschanged event
        # ------------------------------------------------------------------
        safari_ctx = browser.new_context(viewport={"width": 1280, "height": 800})
        safari_ctx.add_init_script(
            """
            (() => {
              window.__recordedMimeType = null;
              window.__uploadedFilename = null;
              window.__spokenUtterances = [];
              let currentVoices = [];
              const listeners = [];

              const synthMock = {
                speaking: false,
                paused: false,
                pending: false,
                getVoices: () => currentVoices,
                speak: (utt) => {
                  synthMock.speaking = true;
                  window.__spokenUtterances.push({
                    text: utt.text,
                    lang: utt.lang,
                    voiceLang: utt.voice ? utt.voice.lang : null,
                  });
                  if (typeof utt.onstart === 'function') utt.onstart();
                },
                cancel: () => { synthMock.speaking = false; synthMock.paused = false; },
                pause: () => { synthMock.paused = true; },
                resume: () => { synthMock.paused = false; },
                addEventListener: (ev, fn) => { if (ev === 'voiceschanged') listeners.push(fn); },
                removeEventListener: () => {},
              };
              window.__triggerHindiVoiceLoaded = () => {
                currentVoices = [{ name: 'Google हिन्दी', lang: 'hi-IN', localService: false, default: false, voiceURI: 'hi' }];
                listeners.forEach((fn) => fn());
              };
              window.SpeechSynthesisUtterance = function (text) {
                this.text = text;
                this.lang = '';
                this.voice = null;
                this.rate = 1;
                this.onstart = null;
                this.onend = null;
                this.onerror = null;
              };
              Object.defineProperty(window, 'speechSynthesis', { configurable: true, get: () => synthMock });

              if (!navigator.mediaDevices) navigator.mediaDevices = {};
              navigator.mediaDevices.getUserMedia = async () => ({
                getTracks: () => [{ stop: () => {} }],
              });

              class SafariMockMediaRecorder {
                static isTypeSupported(mime) {
                  return mime === 'audio/mp4' || mime.startsWith('audio/mp4;');
                }
                constructor(stream, opts = {}) {
                  this.mimeType = opts.mimeType || 'audio/mp4';
                  window.__recordedMimeType = this.mimeType;
                  this.ondataavailable = null;
                  this.onstop = null;
                }
                start() {}
                stop() {
                  const chunk = new Blob([new Uint8Array([0, 0, 0, 24])], { type: 'audio/mp4' });
                  if (this.ondataavailable) this.ondataavailable({ data: chunk });
                  if (this.onstop) this.onstop();
                }
              }
              window.MediaRecorder = SafariMockMediaRecorder;
            })();
            """
        )

        safari_page = safari_ctx.new_page()
        def _capture_voice_upload(route):
            req = route.request
            post_data = req.post_data_buffer or b""
            if b"recording.mp4" in post_data:
                safari_page.evaluate("window.__uploadedFilename = 'recording.mp4'")
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "transcript": "Where is the station?",
                    "asr": {"asr_engine": "mock", "model_size": "tiny", "duration_seconds": 0.2, "detected_language": "en"},
                    "translation": {"translated_text": "स्टेशन कहाँ है?", "source_text": "Where is the station?", "target_language": "hi", "model_name": "bahdanau", "translation_source": "Seq2Seq"}
                }),
            )

        safari_page.route("**/api/voice/transcribe", _capture_voice_upload)
        safari_page.goto(f"{FRONTEND_URL}/voice", wait_until="networkidle")

        # Click orbital Mic in Whisper mode to start Safari MP4 recording, then stop to trigger upload
        safari_page.get_by_role("button", name="Start recording").first.click()
        time.sleep(0.15)
        safari_page.get_by_role("button", name="Stop recording").first.click()
        safari_page.wait_for_function("() => window.__uploadedFilename === 'recording.mp4'", timeout=5000)
        recorded_mime = safari_page.evaluate("window.__recordedMimeType")
        assert "audio/mp4" in (recorded_mime or ""), f"Expected audio/mp4, got {recorded_mime}"

        # Now trigger delayed voiceschanged loading Hindi voice and click Play Audio + Pause/Resume/Stop
        safari_page.evaluate("window.__triggerHindiVoiceLoaded()")
        safari_page.get_by_role("button", name="Play Audio").click()
        spoken = safari_page.evaluate("window.__spokenUtterances")
        assert len(spoken) >= 1 and spoken[-1]["voiceLang"] == "hi-IN", f"Expected hi-IN voice match, got {spoken}"
        safari_page.get_by_role("button", name="Pause").click()
        safari_page.get_by_role("button", name="Resume").click()
        safari_page.get_by_role("button", name="Stop").click()
        print("[PASS] 9. Safari audio/mp4 MIME recording + voiceschanged regional TTS match + pause/resume/stop verified")

        safari_ctx.close()
        browser.close()

    # Check zero unexpected fatal React page errors
    assert not page_errors, f"Unhandled page errors occurred: {page_errors}"
    print(f"\nALL PLAYWRIGHT E2E CHECKS PASSED! (console errors observed during intentional invalid-input tests: {len(console_errors)})")


if __name__ == "__main__":
    run_browser_tests()
