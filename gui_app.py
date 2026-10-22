"""
EEG P300 Smart Home BCI Control Interface.
Refactored to meet submission requirements:
1. 6 Total Targets: 5 Standard Appliances (AC, Light, TV, Speaker, Fan) + 1 Emergency Help Target.
2. 5-Second Simulated Startup Delay for Appliances (with live UI countdown), followed by Automated TTS audio announcement.
3. Immediate Highlight & Loud Buzzer Sound for Help / Emergency Target (without 5-second delay).
4. Complete Removal of all confirmation dialogs, modal popups, and permission alerts.
"""

import os
import sys
import time
import tkinter as tk
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

import audio_service


class SmartHomeBCIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("EEG P300 Smart Home BCI Control Interface")
        self.root.geometry("740x580")
        self.root.configure(bg="#1e1e2e")

        self.active_timer = None
        self.countdown_remaining = 0
        self.pending_appliance = None

        title = tk.Label(
            root, 
            text="🧠 BCI Smart Home Controller (P300 Paradigm)", 
            font=("Arial", 16, "bold"), 
            fg="#cdd6f4", 
            bg="#1e1e2e", 
            pady=12
        )
        title.pack()

        self.status_lbl = tk.Label(
            root, 
            text="Status: System Ready | Direct Trigger or Oddball Decoding Active", 
            font=("Arial", 11), 
            fg="#a6adc8", 
            bg="#1e1e2e"
        )
        self.status_lbl.pack(pady=4)

        self.countdown_lbl = tk.Label(
            root,
            text="",
            font=("Arial", 10, "bold"),
            fg="#f9e2af",
            bg="#1e1e2e"
        )
        self.countdown_lbl.pack(pady=2)

        self.frame = tk.Frame(root, bg="#1e1e2e")
        self.frame.pack(pady=10)

        # 6 Total Targets: 5 Appliances + 1 Emergency Target
        self.appliances = {
            "ac": {"name": "❄️ Air Conditioner", "tts": "AC on", "row": 0, "col": 0},
            "light": {"name": "💡 Electric Light", "tts": "Light on", "row": 0, "col": 1},
            "tv": {"name": "📺 TV", "tts": "TV on", "row": 0, "col": 2},
            "speaker": {"name": "🔊 Speaker", "tts": "Speaker on", "row": 1, "col": 0},
            "fan": {"name": "🌀 Smart Fan", "tts": "Fan on", "row": 1, "col": 1},
            "help": {"name": "🚨 HELP Alert", "tts": None, "row": 1, "col": 2}
        }

        self.cards = {}
        for key, info in self.appliances.items():
            is_help = (key == "help")
            bg_c = "#451a24" if is_help else "#313244"
            fg_c = "#f38ba8" if is_help else "#cdd6f4"

            btn = tk.Button(
                self.frame, 
                text=info["name"], 
                font=("Arial", 12, "bold"), 
                width=16, 
                height=4, 
                relief="ridge", 
                bd=3, 
                bg=bg_c, 
                fg=fg_c,
                cursor="hand2",
                command=lambda k=key: self.trigger_action(k, source="Direct Selection")
            )
            btn.grid(row=info["row"], column=info["col"], padx=10, pady=10)
            self.cards[key] = btn

        btn_box = tk.Frame(root, bg="#1e1e2e")
        btn_box.pack(pady=12)

        btn_decode = tk.Button(
            btn_box, 
            text="▶ Start Real-Time EEG Decoding (P300 Sequence)", 
            font=("Arial", 11, "bold"), 
            bg="#a6e3a1", 
            fg="#11111b", 
            padx=16, 
            pady=8, 
            relief="flat",
            cursor="hand2",
            command=self.simulate_decoding
        )
        btn_decode.grid(row=0, column=0, padx=6)

        btn_sos = tk.Button(
            btn_box, 
            text="🚨 Emergency Buzzer", 
            font=("Arial", 11, "bold"), 
            bg="#f38ba8", 
            fg="#11111b", 
            padx=14, 
            pady=8, 
            relief="flat",
            cursor="hand2",
            command=lambda: self.trigger_action("help", source="Emergency Override")
        )
        btn_sos.grid(row=0, column=1, padx=6)

    def reset_cards(self):
        for k, btn in self.cards.items():
            if k == "help":
                btn.config(bg="#451a24", fg="#f38ba8", relief="ridge", bd=3)
            else:
                btn.config(bg="#313244", fg="#cdd6f4", relief="ridge", bd=3)

    def trigger_action(self, key: str, source: str = "Manual Trigger"):
        """
        Executes immediately without confirmation modal:
        - Help: Highlight red + immediate loud buzzer sound (no delay).
        - Appliances 1-5: Highlight amber + 5s startup delay + green highlight + TTS announcement.
        """
        if key not in self.appliances:
            key = "help"

        info = self.appliances[key]

        if self.active_timer:
            self.root.after_cancel(self.active_timer)
            self.active_timer = None

        self.reset_cards()

        # CASE 1: HELP / EMERGENCY (NO 5-SECOND DELAY)
        if key == "help":
            self.cards["help"].config(bg="#f38ba8", fg="#11111b", relief="solid", bd=4)
            self.status_lbl.config(
                text=f"🚨 EMERGENCY ALERT TRIGGERED ({source})! Loud buzzer sounding immediately.",
                fg="#f38ba8"
            )
            self.countdown_lbl.config(text="[BUZZER ACTIVATED - ZERO CONFIRMATION DELAY]")
            audio_service.play_buzzer()
            return

        # CASE 2: APPLIANCES 1 TO 5 (5-SECOND DELAY + TTS)
        self.pending_appliance = key
        self.cards[key].config(bg="#f9e2af", fg="#11111b", relief="solid", bd=4)
        self.countdown_remaining = 5
        self.status_lbl.config(
            text=f"⚙️ Action Registered: [{info['name']}] ({source}). Starting up...",
            fg="#f9e2af"
        )
        self._countdown_step()

    def _countdown_step(self):
        if self.countdown_remaining > 0:
            self.countdown_lbl.config(
                text=f"⏳ Appliance Startup Delay: {self.countdown_remaining}s remaining..."
            )
            self.countdown_remaining -= 1
            self.active_timer = self.root.after(1000, self._countdown_step)
        else:
            self._finalize_appliance()

    def _finalize_appliance(self):
        self.active_timer = None
        key = self.pending_appliance
        if not key or key not in self.appliances:
            return

        info = self.appliances[key]
        self.cards[key].config(bg="#a6e3a1", fg="#11111b", relief="solid", bd=4)
        self.countdown_lbl.config(text=f"✅ {info['name']} IS NOW ONLINE")
        self.status_lbl.config(
            text=f"COMMAND EXECUTED -> {info['name']} Turned ON. Voice: \"{info['tts']}\"",
            fg="#a6e3a1"
        )
        audio_service.speak_phrase_async(info["tts"])

    def simulate_decoding(self):
        self.status_lbl.config(text="Status: Decoding 31-channel ERP epochs...", fg="#f9e2af")
        self.root.update()

        for _ in range(2):
            for k, lbl in self.cards.items():
                lbl.config(bg="#89b4fa", fg="#11111b")
                self.root.update()
                time.sleep(0.08)
                is_h = (k == "help")
                lbl.config(bg="#451a24" if is_h else "#313244", fg="#f38ba8" if is_h else "#cdd6f4")
                self.root.update()
                time.sleep(0.03)

        # Trigger Electric Light with 5-second delay and audio
        self.trigger_action("light", source="P300 ERP Surge (Confidence: 100%)")


if __name__ == "__main__":
    root = tk.Tk()
    app = SmartHomeBCIApp(root)
    root.mainloop()
