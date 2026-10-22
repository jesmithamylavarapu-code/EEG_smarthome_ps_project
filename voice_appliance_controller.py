"""
Voice-Activated Appliance Controller for NeuroHome Assistive BCI.
Implements:
1. Two-Stage Mic Trigger ("Mic ON" -> Signature Audio Chime -> Appliance Command).
2. 6 Total Targets: 5 Standard Appliances (AC, Light, TV, Speaker, Fan) + 1 Emergency Help Target.
3. 5-Second Simulated Startup Delay for Appliances 1-5, followed by Automated TTS ("AC on", etc.).
4. Immediate Highlight and Loud Buzzer Sound for Help / Emergency Target (No 5s delay).
5. Robust Speech Normalization and Parsing with No Hardcoded Default Fallback.
6. Zero Confirmation Dialogs or Popups.
"""

import os
import sys
import time
import threading
import tkinter as tk
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Import centralized audio service
import audio_service

# Optional SpeechRecognition
try:
    import speech_recognition as sr
    VOICE_SUPPORT = True
except ImportError:
    VOICE_SUPPORT = False


class VoiceNeuroHomeController:
    def __init__(self, root):
        self.root = root
        self.root.title("NeuroHome: Voice & BCI Appliance Controller")
        self.root.geometry("920x680")
        self.root.configure(bg="#0f172a")

        self.mic_active = False
        self.is_listening_wake = False
        self.active_timer = None
        self.countdown_remaining = 0
        self.pending_appliance = None

        # 6 Total Targets: 5 Appliances + 1 Help / Emergency Target
        self.appliances = {
            "ac": {
                "name": "❄️ Air Conditioner",
                "tts": "AC on",
                "row": 0, "col": 0,
                "keywords": ["ac on", "turn on ac", "air conditioner on", "start ac", "cooler on", "ac", "air conditioner"]
            },
            "light": {
                "name": "💡 Electric Light",
                "tts": "Light on",
                "row": 0, "col": 1,
                "keywords": ["light on", "turn on light", "lamp on", "bulb on", "start light", "light", "lamp"]
            },
            "tv": {
                "name": "📺 Television",
                "tts": "TV on",
                "row": 0, "col": 2,
                "keywords": ["tv on", "turn on tv", "television on", "start tv", "channel on", "tv", "television"]
            },
            "speaker": {
                "name": "🔊 Bluetooth Speaker",
                "tts": "Speaker on",
                "row": 1, "col": 0,
                "keywords": ["speaker on", "turn on speaker", "music on", "audio on", "start speaker", "speaker", "audio"]
            },
            "fan": {
                "name": "🌀 Smart Fan",
                "tts": "Fan on",
                "row": 1, "col": 1,
                "keywords": ["fan on", "turn on fan", "start fan", "cooler fan", "fan", "ventilator"]
            },
            "help": {
                "name": "🚨 HELP / Emergency",
                "tts": None,  # Triggers buzzer directly
                "row": 1, "col": 2,
                "keywords": ["help", "emergency", "sos", "alert", "danger", "doctor", "caregiver"]
            }
        }

        self.cards = {}
        self.build_ui()

    def build_ui(self):
        # Header
        header = tk.Frame(self.root, bg="#0f172a")
        header.pack(fill="x", pady=12)

        tk.Label(
            header,
            text="🎙️ NEUROHOME VOICE & APPLIANCE CONTROL GATEWAY",
            font=("Segoe UI", 16, "bold"),
            fg="#38bdf8",
            bg="#0f172a"
        ).pack()

        tk.Label(
            header,
            text="Say/Click 'Mic ON' ──> Hear Signature Chime ──> Speak Target Command",
            font=("Segoe UI", 11),
            fg="#94a3b8",
            bg="#0f172a"
        ).pack(pady=4)

        # Status & Transcribed Text Box
        status_box = tk.Frame(self.root, bg="#1e293b", padx=15, pady=10, relief="solid", bd=1)
        status_box.pack(fill="x", padx=30, pady=6)

        self.status_lbl = tk.Label(
            status_box,
            text="Status: Ready. Click 'Activate Mic' or any appliance tile to trigger.",
            font=("Segoe UI", 11, "bold"),
            fg="#cbd5e1",
            bg="#1e293b"
        )
        self.status_lbl.pack()

        self.countdown_lbl = tk.Label(
            status_box,
            text="",
            font=("Segoe UI", 10, "bold"),
            fg="#f59e0b",
            bg="#1e293b"
        )
        self.countdown_lbl.pack(pady=2)

        self.transcription_lbl = tk.Label(
            status_box,
            text="Recognized Speech: [Standby]",
            font=("Segoe UI", 10, "italic"),
            fg="#38bdf8",
            bg="#1e293b"
        )
        self.transcription_lbl.pack(pady=2)

        # 6-Tile Appliance Matrix Container
        self.matrix_frame = tk.Frame(self.root, bg="#0f172a")
        self.matrix_frame.pack(expand=True, pady=10)

        for key, info in self.appliances.items():
            is_help = (key == "help")
            card_bg = "#33161c" if is_help else "#1e293b"
            card_fg = "#fca5a5" if is_help else "#f8fafc"
            bd_color = "#f43f5e" if is_help else "#334155"

            btn = tk.Button(
                self.matrix_frame,
                text=info["name"],
                font=("Segoe UI", 13, "bold"),
                width=18,
                height=4,
                relief="ridge",
                bd=2,
                bg=card_bg,
                fg=card_fg,
                activebackground="#0284c7",
                cursor="hand2",
                command=lambda k=key: self.trigger_appliance(k, source="Direct UI Click")
            )
            btn.grid(row=info["row"], column=info["col"], padx=12, pady=10)
            self.cards[key] = btn

        # Controls & Manual Testing Panel
        ctrl_frame = tk.Frame(self.root, bg="#0f172a")
        ctrl_frame.pack(pady=10)

        self.mic_btn = tk.Button(
            ctrl_frame,
            text="🎙️ Activate Mic ('Mic ON')",
            font=("Segoe UI", 11, "bold"),
            bg="#38bdf8",
            fg="#0f172a",
            padx=16,
            pady=8,
            relief="flat",
            command=self.activate_mic_trigger
        )
        self.mic_btn.grid(row=0, column=0, padx=6)

        self.listen_continuous_btn = tk.Button(
            ctrl_frame,
            text="🔄 Toggle Continuous Voice Loop",
            font=("Segoe UI", 10),
            bg="#334155",
            fg="#f8fafc",
            padx=12,
            pady=8,
            relief="flat",
            command=self.toggle_continuous_voice
        )
        self.listen_continuous_btn.grid(row=0, column=1, padx=6)

        # Quick simulated test buttons for demo/judge mode
        sim_frame = tk.Frame(self.root, bg="#0f172a")
        sim_frame.pack(pady=4)

        tk.Label(sim_frame, text="Quick Test Triggers:", font=("Segoe UI", 9, "bold"), fg="#64748b", bg="#0f172a").grid(row=0, column=0, padx=4)

        quick_tests = [
            ("AC on", lambda: self.simulate_voice_phrase("ac on")),
            ("Light on", lambda: self.simulate_voice_phrase("turn on light")),
            ("TV on", lambda: self.simulate_voice_phrase("tv on")),
            ("Speaker on", lambda: self.simulate_voice_phrase("speaker on")),
            ("HELP (Buzzer)", lambda: self.simulate_voice_phrase("help"))
        ]

        for i, (name, fn) in enumerate(quick_tests):
            b = tk.Button(
                sim_frame,
                text=name,
                font=("Segoe UI", 9),
                bg="#1e293b",
                fg="#38bdf8",
                padx=8,
                pady=4,
                relief="flat",
                command=fn
            )
            b.grid(row=0, column=i + 1, padx=4)

    # -------------------------------------------------------------
    # MIC ACTIVATION AND SIGNATURE CHIME
    # -------------------------------------------------------------
    def activate_mic_trigger(self):
        """Activates microphone session and plays signature audio chime."""
        self.mic_active = True
        self.status_lbl.config(
            text="🔔 MIC IS ON! Signature chime playing. Listening for appliance command...",
            fg="#34d399"
        )
        self.transcription_lbl.config(text="Recognized Speech: [Listening...]")
        # Play signature chime immediately
        audio_service.play_mic_chime()

        # If voice library is available, trigger one-shot voice capture
        if VOICE_SUPPORT:
            threading.Thread(target=self._capture_one_shot_speech, daemon=True).start()

    def _capture_one_shot_speech(self):
        recognizer = sr.Recognizer()
        recognizer.energy_threshold = 300
        recognizer.dynamic_energy_threshold = True

        try:
            with sr.Microphone() as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.6)
                audio = recognizer.listen(source, timeout=6, phrase_time_limit=4)
                text = recognizer.recognize_google(audio).lower().strip()
                self.root.after(0, lambda: self.process_spoken_command(text))
        except sr.WaitTimeoutError:
            self.root.after(0, lambda: self._on_unrecognized("Listening timed out."))
        except sr.UnknownValueError:
            self.root.after(0, lambda: self._on_unrecognized("Could not understand audio phrase."))
        except Exception as e:
            self.root.after(0, lambda: self._on_unrecognized(f"Mic input error: {e}"))

    # -------------------------------------------------------------
    # CONTINUOUS VOICE LISTENER
    # -------------------------------------------------------------
    def toggle_continuous_voice(self):
        if not VOICE_SUPPORT:
            self.status_lbl.config(text="Notice: SpeechRecognition not installed. Use direct buttons.", fg="#f59e0b")
            return

        if not self.is_listening_wake:
            self.is_listening_wake = True
            self.listen_continuous_btn.config(text="⏹ Stop Continuous Voice Loop", bg="#f43f5e", fg="#ffffff")
            self.status_lbl.config(text="Continuous Listening Active: Say 'MIC ON'...", fg="#38bdf8")
            threading.Thread(target=self._continuous_loop, daemon=True).start()
        else:
            self.is_listening_wake = False
            self.mic_active = False
            self.listen_continuous_btn.config(text="🔄 Toggle Continuous Voice Loop", bg="#334155", fg="#f8fafc")
            self.status_lbl.config(text="Continuous Voice Listener Stopped.", fg="#cbd5e1")

    def _continuous_loop(self):
        recognizer = sr.Recognizer()
        recognizer.energy_threshold = 300
        recognizer.dynamic_energy_threshold = True

        while self.is_listening_wake:
            try:
                with sr.Microphone() as source:
                    recognizer.adjust_for_ambient_noise(source, duration=0.6)

                    if not self.mic_active:
                        audio = recognizer.listen(source, timeout=5, phrase_time_limit=4)
                        text = recognizer.recognize_google(audio).lower().strip()
                        self.root.after(0, lambda t=text: self.transcription_lbl.config(text=f"Recognized Speech: \"{t}\""))

                        if any(w in text for w in ["mic on", "microphone on", "turn on mic", "start mic"]):
                            self.root.after(0, self.activate_mic_trigger)
                            time.sleep(0.4)
                    else:
                        audio = recognizer.listen(source, timeout=6, phrase_time_limit=5)
                        cmd = recognizer.recognize_google(audio).lower().strip()
                        self.mic_active = False
                        self.root.after(0, lambda c=cmd: self.process_spoken_command(c))
            except (sr.WaitTimeoutError, sr.UnknownValueError):
                continue
            except Exception as e:
                time.sleep(0.5)

    # -------------------------------------------------------------
    # COMMAND PARSING & DISPATCHING
    # -------------------------------------------------------------
    def process_spoken_command(self, raw_text: str):
        cleaned = raw_text.lower().strip()
        self.transcription_lbl.config(text=f"Recognized Command: \"{cleaned}\"")

        # Parse target intent
        matched_target = self.parse_intent(cleaned)

        if matched_target:
            self.trigger_appliance(matched_target, source=f"Voice: \"{cleaned}\"")
        else:
            self._on_unrecognized(f"Ambiguous phrase: \"{cleaned}\"")

    def parse_intent(self, text: str):
        """Parses speech text to appliance key without false fallbacks."""
        # 1. Emergency / Help takes absolute priority
        if any(kw in text for kw in ["help", "emergency", "sos", "alert", "danger", "doctor"]):
            return "help"

        # 2. Check each appliance keywords
        for key, info in self.appliances.items():
            if key == "help":
                continue
            for kw in info["keywords"]:
                if kw in text:
                    return key

        # Ambiguous: Return None (NO hardcoded fallback to Light!)
        return None

    def _on_unrecognized(self, reason: str):
        self.status_lbl.config(
            text=f"⚠️ {reason} State preserved. Try saying: 'AC on', 'TV on', 'Light on', 'Help'.",
            fg="#f59e0b"
        )
        self.countdown_lbl.config(text="")
        # Play neutral retry tone
        audio_service.play_retry_tone()

    # -------------------------------------------------------------
    # APPLIANCE TRIGGERING, DELAY & BUZZER
    # -------------------------------------------------------------
    def trigger_appliance(self, key: str, source: str = "Direct Trigger"):
        """
        Executes appliance or emergency trigger immediately without confirmation dialogs.
        - Help: Immediate highlight + loud buzzer sound (no delay).
        - Appliances 1-5: Immediate highlight in yellow/amber -> 5s simulated startup delay -> green highlight + automated TTS.
        """
        if key not in self.appliances:
            # Fallback for unrecognized profile: route to Help
            key = "help"

        info = self.appliances[key]

        # Cancel any previous startup countdown
        if self.active_timer:
            self.root.after_cancel(self.active_timer)
            self.active_timer = None

        # Reset all cards to standby colors
        self.reset_card_colors()

        # ==========================================================
        # CASE 1: HELP / EMERGENCY TARGET (IMMEDIATE BUZZER, NO DELAY)
        # ==========================================================
        if key == "help":
            self.cards["help"].config(bg="#ef4444", fg="#ffffff", relief="solid", bd=3)
            self.status_lbl.config(
                text=f"🚨 EMERGENCY ALERT TRIGGERED ({source})! Loud buzzer sounding immediately.",
                fg="#ef4444"
            )
            self.countdown_lbl.config(text="[EMERGENCY ACTION ACTIVE]")
            # Trigger loud buzzer immediately
            audio_service.play_buzzer()
            return

        # ==========================================================
        # CASE 2: APPLIANCES 1 TO 5 (5-SECOND STARTUP DELAY + TTS)
        # ==========================================================
        self.pending_appliance = key
        # Step 1: Highlight card in Amber indicating "Starting up..."
        self.cards[key].config(bg="#f59e0b", fg="#0f172a", relief="solid", bd=3)
        self.countdown_remaining = 5

        self.status_lbl.config(
            text=f"⚙️ Selected: [{info['name']}] ({source}). Starting up...",
            fg="#f59e0b"
        )
        self.run_countdown_step()

    def run_countdown_step(self):
        if self.countdown_remaining > 0:
            self.countdown_lbl.config(
                text=f"⏳ Action Delay (Appliance Starting Up): {self.countdown_remaining}s remaining..."
            )
            self.countdown_remaining -= 1
            self.active_timer = self.root.after(1000, self.run_countdown_step)
        else:
            self.finalize_appliance_startup()

    def finalize_appliance_startup(self):
        self.active_timer = None
        key = self.pending_appliance
        if not key or key not in self.appliances:
            return

        info = self.appliances[key]
        # Step 2: Highlight in bright green indicating active state
        self.cards[key].config(bg="#10b981", fg="#0f172a", relief="solid", bd=3)
        self.countdown_lbl.config(text=f"✅ {info['name']} IS NOW ONLINE AND ACTIVE")
        self.status_lbl.config(
            text=f"State Confirmed: [{info['name']}] Switched ON. Voice Feedback Announced.",
            fg="#10b981"
        )

        # Step 3: Play automated text-to-speech audio command announcing state ("AC on", etc.)
        tts_phrase = info.get("tts") or f"{key} on"
        audio_service.speak_phrase_async(tts_phrase)

    def reset_card_colors(self):
        for k, btn in self.cards.items():
            if k == "help":
                btn.config(bg="#33161c", fg="#fca5a5", relief="ridge", bd=2)
            else:
                btn.config(bg="#1e293b", fg="#f8fafc", relief="ridge", bd=2)

    # -------------------------------------------------------------
    # SIMULATION FOR TESTING
    # -------------------------------------------------------------
    def simulate_voice_phrase(self, phrase: str):
        """Simulates speaking a phrase (useful when mic is not connected)."""
        self.activate_mic_trigger()
        self.root.after(600, lambda: self.process_spoken_command(phrase))


if __name__ == "__main__":
    app_root = tk.Tk()
    controller = VoiceNeuroHomeController(app_root)
    app_root.mainloop()
