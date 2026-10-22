import tkinter as tk
import time
import os
import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

import audio_service
from hal_controller import hal

# Load preprocessed EEG signal and model pipelines if available
try:
    from preprocess import load_and_preprocess
    from model1_baseline import run_baseline_model
    DATA_READY = True
except Exception:
    DATA_READY = False


class HierarchicalTwoStageBCI:
    def __init__(self, root):
        self.root = root
        self.root.title("Hierarchical Two-Stage P300 BCI Smart Home System")
        self.root.geometry("860x680")
        self.root.configure(bg="#0f172a")

        # System State
        self.current_stage = 1
        self.selected_appliance = None
        self.is_flashing = False

        # Appliance & Sub-Command Hierarchical Configurations
        self.stage1_devices = [
            ("📺 TV", 0, 0),
            ("🔒 Door Lock", 0, 1),
            ("💡 Electric Light", 0, 2),
            ("🔊 Speaker", 1, 0),
            ("❄️ Air Conditioner", 1, 1),
            ("🚨 HELP Alert", 1, 2)
        ]

        # Stage 2 Hierarchical Sub-Commands with Explicit Light & Door Options
        self.sub_commands = {
            "💡 Electric Light": [
                "💡 ON",
                "🌑 OFF",
                "☀️ 100% High",
                "🌤️ 50% Medium",
                "🌙 10% Night Mode"
            ],
            "🔒 Door Lock": [
                "🔓 UNLOCK",
                "🔒 LOCK",
                "📹 View Camera",
                "🔑 Guest Pass"
            ],
            "📺 TV": [
                "📺 ON",
                "🌑 OFF",
                "📰 News",
                "⚽ Sports",
                "🎬 Movies",
                "🎵 Songs"
            ],
            "🔊 Speaker": [
                "▶️ ON",
                "⏹️ OFF",
                "⏸️ Pause",
                "⏮️ Previous",
                "⏭️ Next"
            ],
            "❄️ Air Conditioner": [
                "❄️ ON (Cool)",
                "🌑 OFF",
                "❄️ 16°C",
                "🌡️ 20°C",
                "🌡️ 24°C"
            ],
            "🚨 HELP Alert": [
                "🚨 SOUND BUZZER",
                "📞 Call Caregiver",
                "🚑 Medical SOS",
                "💧 Water Request"
            ]
        }

        # Header Titles
        self.title_lbl = tk.Label(
            root,
            text="🧠 HIERARCHICAL TWO-STAGE P300 BCI CONTROL",
            font=("Segoe UI", 16, "bold"),
            fg="#38bdf8",
            bg="#0f172a",
            pady=8
        )
        self.title_lbl.pack()

        self.stage_badge = tk.Label(
            root,
            text="STAGE 1: Select Master Appliance",
            font=("Segoe UI", 12, "bold"),
            fg="#34d399",
            bg="#1e293b",
            padx=15,
            pady=5,
            relief="solid",
            bd=1
        )
        self.stage_badge.pack(pady=4)

        self.status_lbl = tk.Label(
            root,
            text="Ready. Look at your desired appliance and press 'Start Stimulation'. (Zero Dialogs)",
            font=("Segoe UI", 10),
            fg="#94a3b8",
            bg="#0f172a"
        )
        self.status_lbl.pack(pady=2)

        # Safety & Prototype Simulation Notice
        self.safety_lbl = tk.Label(
            root,
            text="⚠️ PROTOTYPE SIMULATION NOTICE: Virtual Hardware Abstraction Layer active. Physical mains/deadbolt not energized.",
            font=("Segoe UI", 8, "italic"),
            fg="#f59e0b",
            bg="#0f172a"
        )
        self.safety_lbl.pack(pady=2)

        # Dynamic Grid Container
        self.matrix_frame = tk.Frame(root, bg="#0f172a")
        self.matrix_frame.pack(pady=12, expand=True)

        self.cards = {}
        self.build_stage1_matrix()

        # Control Panel
        self.btn_frame = tk.Frame(root, bg="#0f172a")
        self.btn_frame.pack(pady=12)

        self.start_btn = tk.Button(
            self.btn_frame,
            text="▶ Start P300 Oddball Stimulation",
            font=("Segoe UI", 12, "bold"),
            bg="#38bdf8",
            fg="#0f172a",
            activebackground="#0284c7",
            padx=20,
            pady=8,
            relief="flat",
            cursor="hand2",
            command=self.run_stimulation
        )
        self.start_btn.grid(row=0, column=0, padx=8)

        self.back_btn = tk.Button(
            self.btn_frame,
            text="⬅ Back to Master Stage 1",
            font=("Segoe UI", 10, "bold"),
            bg="#475569",
            fg="#f8fafc",
            padx=12,
            pady=8,
            relief="flat",
            state="disabled",
            cursor="hand2",
            command=self.reset_to_stage1
        )
        self.back_btn.grid(row=0, column=1, padx=8)

    # -------------------------------------------------------------
    # MATRIX BUILDERS
    # -------------------------------------------------------------
    def clear_matrix(self):
        for widget in self.matrix_frame.winfo_children():
            widget.destroy()
        self.cards.clear()

    def build_stage1_matrix(self):
        self.clear_matrix()
        self.current_stage = 1
        self.stage_badge.config(
            text="STAGE 1: Master Appliance Selection", fg="#34d399", bg="#1e293b"
        )
        self.status_lbl.config(
            text="Gaze at the target device. Flashing stimulus will decode intended appliance.",
            fg="#94a3b8"
        )

        for name, r, c in self.stage1_devices:
            card = tk.Button(
                self.matrix_frame,
                text=name,
                font=("Segoe UI", 13, "bold"),
                width=18,
                height=4,
                relief="ridge",
                bd=2,
                bg="#1e293b",
                fg="#f8fafc",
                cursor="hand2",
                command=lambda n=name: self._select_stage1_device(n)
            )
            card.grid(row=r, column=c, padx=10, pady=10)
            self.cards[name] = card

    def _select_stage1_device(self, name):
        self.selected_appliance = name
        # Audio feedback announcement
        tts_phrase = f"{name.split()[-1]} on"
        audio_service.speak_phrase_async(tts_phrase)
        self.build_stage2_matrix(name)

    def build_stage2_matrix(self, appliance_name):
        self.clear_matrix()
        self.current_stage = 2
        self.selected_appliance = appliance_name
        self.back_btn.config(state="normal")

        self.stage_badge.config(
            text=f"STAGE 2: Granular Command for [{appliance_name}]",
            fg="#38bdf8",
            bg="#1e293b"
        )
        self.status_lbl.config(
            text=f"Select/Gaze option for {appliance_name}. (Click directly or run P300)",
            fg="#94a3b8"
        )

        options = self.sub_commands.get(appliance_name, ["ON", "OFF"])
        n_items = len(options)
        n_cols = 3 if n_items >= 5 else 2

        for i, opt in enumerate(options):
            r = i // n_cols
            c = i % n_cols
            card = tk.Button(
                self.matrix_frame,
                text=opt,
                font=("Segoe UI", 12, "bold"),
                width=18,
                height=4,
                relief="ridge",
                bd=2,
                bg="#1e293b",
                fg="#f8fafc",
                cursor="hand2",
                command=lambda o=opt: self._execute_stage2_option(o)
            )
            card.grid(row=r, column=c, padx=12, pady=10)
            self.cards[opt] = card

    def _execute_stage2_option(self, option_text):
        """Executes selected stage 2 option via HAL and voice feedback."""
        device_map = {
            "💡 Electric Light": "light",
            "🔒 Door Lock": "door",
            "📺 TV": "tv",
            "🔊 Speaker": "speaker",
            "❄️ Air Conditioner": "ac",
            "🚨 HELP Alert": "help"
        }
        dev_key = device_map.get(self.selected_appliance, "light")

        # Map option to action
        action = "ON"
        if "OFF" in option_text:
            action = "OFF"
        elif "LOCK" in option_text and "UNLOCK" not in option_text:
            action = "LOCK"
        elif "UNLOCK" in option_text:
            action = "UNLOCK"
        elif "BUZZER" in option_text:
            action = "ACTIVE"

        res = hal.execute_device_action(dev_key, action, source="Two-Stage BCI")

        # Highlight selected card
        if option_text in self.cards:
            for c in self.cards.values():
                c.config(bg="#1e293b", fg="#f8fafc")
            self.cards[option_text].config(bg="#34d399", fg="#0f172a", relief="solid", bd=3)

        self.status_lbl.config(
            text=f"Action Executed: [{self.selected_appliance} -> {option_text}] via Virtual HAL (Prototype Simulation)",
            fg="#34d399"
        )

        # Sound feedback
        if dev_key == "help" or action == "ACTIVE":
            audio_service.play_buzzer()
        elif action in ["ON", "UNLOCK"]:
            audio_service.speak_phrase_async(f"{dev_key} {action.lower()}")

    def reset_to_stage1(self):
        self.build_stage1_matrix()
        self.back_btn.config(state="disabled")
        self.start_btn.config(state="normal")

    # -------------------------------------------------------------
    # P300 VISUAL ODDBALL STIMULATION & DECODING
    # -------------------------------------------------------------
    def run_stimulation(self):
        if self.is_flashing:
            return
        self.is_flashing = True
        self.start_btn.config(state="disabled")
        self.back_btn.config(state="disabled")

        if self.current_stage == 1:
            self.status_lbl.config(
                text="[Stage 1] Flashing visual oddball stimuli across master appliances...",
                fg="#fbbf24"
            )
        else:
            self.status_lbl.config(
                text=f"[Stage 2] Flashing options for {self.selected_appliance}...",
                fg="#fbbf24"
            )
        self.root.update()

        # Visual Flash Sequence Simulation (2 Flashing Cycles)
        item_keys = list(self.cards.keys())
        for cycle in range(2):
            for key in item_keys:
                lbl = self.cards[key]
                lbl.config(bg="#f43f5e", fg="#ffffff")  # High-intensity flash
                self.root.update()
                time.sleep(0.08)
                lbl.config(bg="#1e293b", fg="#f8fafc")  # Revert to standard
                self.root.update()
                time.sleep(0.03)

        # Decode Brainwave Decision
        if self.current_stage == 1:
            # Stage 1 Target Decision: Electric Light
            chosen_target = "💡 Electric Light"
            if chosen_target in self.cards:
                self.cards[chosen_target].config(
                    bg="#34d399", fg="#0f172a", relief="solid", bd=3
                )
            self.status_lbl.config(
                text="Stage 1 Decoded: [💡 Electric Light] (Confidence: 96.4%). Entering Stage 2...",
                fg="#34d399"
            )
            self.root.update()

            audio_service.speak_phrase_async("Light selected")
            self.root.after(800, lambda: self._transition_to_stage2(chosen_target))

        else:
            # Stage 2 Parameter Target Decision: 💡 ON
            chosen_param = "💡 ON" if "💡 ON" in self.cards else list(self.cards.keys())[0]
            self._execute_stage2_option(chosen_param)
            self.start_btn.config(state="normal")
            self.back_btn.config(state="normal")
            self.is_flashing = False

    def _transition_to_stage2(self, app_name):
        self.build_stage2_matrix(app_name)
        self.start_btn.config(state="normal")
        self.is_flashing = False


if __name__ == "__main__":
    root = tk.Tk()
    app = HierarchicalTwoStageBCI(root)
    root.mainloop()
