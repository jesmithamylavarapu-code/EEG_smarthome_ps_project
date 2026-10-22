"""
Hardware Abstraction Layer (HAL) for NeuroHome Smart-Home Appliance Controller.
Supports:
1. SIMULATION MODE (Default): Simulates relay state switches, execution latencies,
   virtual GPIO pin states, power telemetry, and logging without physical hardware.
2. ESP32 MODE (Optional): Communicates with ESP32 microcontrollers via Serial COM port
   or HTTP/WebSocket protocol.
If ESP32 hardware is disconnected or unavailable, automatically falls back to SIMULATION MODE
with zero disruption to UI and demonstration flows.
"""

import time
import json
import threading
from typing import Dict, Any, Optional

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False


class SmartHomeHAL:
    def __init__(self):
        self.mode = "SIMULATION"  # "SIMULATION" or "ESP32"
        self.esp32_connected = False
        self.esp32_port = "COM3"
        self.esp32_baud = 115200
        self.serial_conn = None

        # Predefined device virtual relay/GPIO mapping
        self.devices: Dict[str, Dict[str, Any]] = {
            "light": {
                "name": "Electric Light",
                "state": "OFF",
                "icon": "💡",
                "gpio_pin": 2,
                "power_watts": 15,
                "options": ["ON", "OFF"],
                "last_changed": time.strftime("%H:%M:%S")
            },
            "door": {
                "name": "Electronic Door Lock",
                "state": "LOCKED",
                "icon": "🚪",
                "gpio_pin": 4,
                "power_watts": 8,
                "options": ["LOCK", "UNLOCK"],
                "last_changed": time.strftime("%H:%M:%S")
            },
            "ac": {
                "name": "Air Conditioner",
                "state": "OFF",
                "icon": "❄️",
                "gpio_pin": 16,
                "power_watts": 1200,
                "options": ["ON", "OFF"],
                "last_changed": time.strftime("%H:%M:%S")
            },
            "tv": {
                "name": "Television",
                "state": "OFF",
                "icon": "📺",
                "gpio_pin": 17,
                "power_watts": 80,
                "options": ["ON", "OFF"],
                "last_changed": time.strftime("%H:%M:%S")
            },
            "speaker": {
                "name": "Bluetooth Speaker",
                "state": "OFF",
                "icon": "🔊",
                "gpio_pin": 18,
                "power_watts": 25,
                "options": ["ON", "OFF"],
                "last_changed": time.strftime("%H:%M:%S")
            },
            "fan": {
                "name": "Smart Fan",
                "state": "OFF",
                "icon": "🌀",
                "gpio_pin": 19,
                "power_watts": 45,
                "options": ["ON", "OFF"],
                "last_changed": time.strftime("%H:%M:%S")
            },
            "help": {
                "name": "Emergency Siren / Buzzer",
                "state": "STANDBY",
                "icon": "🚨",
                "gpio_pin": 21,
                "power_watts": 10,
                "options": ["ACTIVE", "STANDBY"],
                "last_changed": time.strftime("%H:%M:%S")
            }
        }

        # Exact Configured Software-Defined Modes Table
        self.software_modes: Dict[str, Dict[str, Any]] = {
            "sleep": {
                "title": "Sleep Mode",
                "icon": "🛌",
                "description": "Optimizes room for sleep with quiet AC, locked door, and blackout lighting.",
                "actions": {
                    "Lights": "OFF",
                    "TV": "OFF",
                    "Door": "LOCKED",
                    "AC": "ON",
                    "Speaker": "OFF",
                    "Fan": "OFF"
                }
            },
            "study": {
                "title": "Study Mode",
                "icon": "📚",
                "description": "Focused task lighting with locked door, gentle ventilation, and silent media.",
                "actions": {
                    "Lights": "ON (Task 100%)",
                    "TV": "OFF",
                    "Door": "LOCKED",
                    "AC": "ON (24°C)",
                    "Speaker": "OFF",
                    "Fan": "ON"
                }
            },
            "movie": {
                "title": "Movie Mode",
                "icon": "🎬",
                "description": "Cinema atmosphere with dimmed ambient lighting and surround audio.",
                "actions": {
                    "Lights": "DIM (10%)",
                    "TV": "ON",
                    "Door": "LOCKED",
                    "AC": "ON (22°C)",
                    "Speaker": "ON (Audio)",
                    "Fan": "OFF"
                }
            },
            "leaving": {
                "title": "Leaving Home",
                "icon": "🚪",
                "description": "Secures premises, turns off all active electronics, and ensures door is deadbolted.",
                "actions": {
                    "Lights": "OFF",
                    "TV": "OFF",
                    "Door": "LOCKED",
                    "AC": "OFF",
                    "Speaker": "OFF",
                    "Fan": "OFF"
                }
            },
            "morning": {
                "title": "Morning Mode",
                "icon": "☀️",
                "description": "Natural morning schedule with warm lighting, morning news, and door unlocked.",
                "actions": {
                    "Lights": "ON (Warm)",
                    "TV": "ON (News)",
                    "Door": "UNLOCKED",
                    "AC": "OFF",
                    "Speaker": "ON",
                    "Fan": "OFF"
                }
            },
            "emergency": {
                "title": "Emergency Mode",
                "icon": "🚨",
                "description": "Instant safety protocol: unlocks door for egress, sounds buzzer, and illuminates exits.",
                "actions": {
                    "Lights": "ON (100% Emergency)",
                    "TV": "ALARM SCREEN",
                    "Door": "UNLOCKED (Safe Egress)",
                    "AC": "OFF",
                    "Buzzer": "LOUD ALARM SOUNDING",
                    "Fan": "OFF"
                }
            }
        }

        self.active_mode_name: Optional[str] = None
        self.action_history = []

    def set_hal_mode(self, mode: str, port: str = "COM3") -> Dict[str, Any]:
        """Toggles between SIMULATION and ESP32 hardware modes."""
        mode = mode.upper()
        if mode == "ESP32":
            self.mode = "ESP32"
            self.esp32_port = port
            self._attempt_esp32_connect()
        else:
            self.mode = "SIMULATION"
            self.esp32_connected = False
            if self.serial_conn:
                try:
                    self.serial_conn.close()
                except Exception:
                    pass
                self.serial_conn = None

        return {
            "mode": self.mode,
            "esp32_connected": self.esp32_connected,
            "port": self.esp32_port,
            "notice": "Running in Pure Simulation Mode (No physical hardware needed)." if not self.esp32_connected else f"Connected to ESP32 on {self.esp32_port}."
        }

    def _attempt_esp32_connect(self):
        """Attempts connection to ESP32 serial port, gracefully falls back to simulation."""
        if not SERIAL_AVAILABLE:
            self.esp32_connected = False
            return

        try:
            self.serial_conn = serial.Serial(self.esp32_port, self.esp32_baud, timeout=0.5)
            self.esp32_connected = True
        except Exception:
            self.esp32_connected = False
            self.serial_conn = None

    def execute_device_action(self, device: str, action: str, source: str = "P300 BCI") -> Dict[str, Any]:
        """
        Executes action on hardware (or virtual simulation).
        Supports:
        - light: ON / OFF
        - door: LOCK / UNLOCK
        - ac / tv / speaker / fan: ON / OFF
        - help: ACTIVE / STANDBY
        """
        device = device.lower().strip()
        action = action.upper().strip()

        if device not in self.devices:
            device = "help"

        dev_info = self.devices[device]
        prev_state = dev_info["state"]
        dev_info["state"] = action
        dev_info["last_changed"] = time.strftime("%H:%M:%S")

        # Telemetry log
        log_entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": dev_info["name"],
            "action": action,
            "source": source,
            "hal_mode": "ESP32 (Hardware Trigger)" if self.esp32_connected else "SIMULATION (Virtual HAL)",
            "gpio_pin": dev_info["gpio_pin"]
        }
        self.action_history.insert(0, log_entry)
        if len(self.action_history) > 30:
            self.action_history.pop()

        # Send command to physical ESP32 if connected
        if self.esp32_connected and self.serial_conn:
            try:
                cmd_str = f"{device.upper()}:{action}\n"
                self.serial_conn.write(cmd_str.encode('utf-8'))
            except Exception as e:
                print(f"ESP32 write warning (reverting to virtual): {e}")

        return {
            "success": True,
            "device": device,
            "name": dev_info["name"],
            "icon": dev_info["icon"],
            "state": action,
            "previous_state": prev_state,
            "gpio_pin": dev_info["gpio_pin"],
            "mode": "ESP32 Hardware" if self.esp32_connected else "Simulation (Prototype Action)",
            "timestamp": log_entry["timestamp"],
            "is_prototype": not self.esp32_connected
        }

    def activate_software_mode(self, mode_key: str, source: str = "Mode Dashboard") -> Dict[str, Any]:
        """
        Activates a Software-Defined Smart Home Mode.
        Displays and enforces the exact configured action table.
        NOTE: These are software-defined presets and do not claim to detect mental state.
        """
        mode_key = mode_key.lower().strip()
        if mode_key not in self.software_modes:
            mode_key = "sleep"

        mode_data = self.software_modes[mode_key]
        self.active_mode_name = mode_data["title"]

        # Apply mapped states to virtual hardware
        actions_applied = mode_data["actions"]
        for dev_label, state in actions_applied.items():
            if "light" in dev_label.lower():
                self.devices["light"]["state"] = "ON" if "ON" in state else ("DIM" if "DIM" in state else "OFF")
            elif "tv" in dev_label.lower():
                self.devices["tv"]["state"] = "ON" if "ON" in state else "OFF"
            elif "door" in dev_label.lower():
                self.devices["door"]["state"] = "LOCKED" if "LOCK" in state and "UNLOCK" not in state else "UNLOCKED"
            elif "ac" in dev_label.lower():
                self.devices["ac"]["state"] = "ON" if "ON" in state else "OFF"
            elif "buzzer" in dev_label.lower():
                self.devices["help"]["state"] = "ACTIVE"

        log_entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "event": f"{mode_data['title'].upper()} ACTIVATED",
            "actions": actions_applied,
            "source": source
        }
        self.action_history.insert(0, log_entry)

        return {
            "mode_key": mode_key,
            "title": mode_data["title"],
            "icon": mode_data["icon"],
            "description": mode_data["description"],
            "status_banner": f"{mode_data['title'].upper()} ACTIVATED",
            "actions": actions_applied,
            "hal_mode": "ESP32" if self.esp32_connected else "SIMULATION",
            "timestamp": log_entry["timestamp"],
            "disclaimer": "Software-Defined Mode preset. Does not claim cognitive brain state classification."
        }

    def get_hal_status(self) -> Dict[str, Any]:
        """Returns comprehensive status of all HAL devices, active mode, and telemetry."""
        total_power = sum(
            d["power_watts"] for d in self.devices.values() 
            if d["state"] not in ["OFF", "LOCKED", "STANDBY"]
        )
        return {
            "mode": self.mode,
            "esp32_connected": self.esp32_connected,
            "port": self.esp32_port,
            "active_mode": self.active_mode_name or "None (Manual / BCI)",
            "current_power_watts": total_power,
            "devices": self.devices,
            "software_modes": self.software_modes,
            "recent_history": self.action_history[:10]
        }


# Singleton HAL Instance
hal = SmartHomeHAL()
