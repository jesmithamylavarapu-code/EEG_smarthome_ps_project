"""
Audio Feedback and Sound Service for NeuroHome & Assistive BCI.
Provides robust, non-blocking audio cues:
- Signature Mic Activation Chime
- Loud Emergency Buzzer (Alarm)
- Ambiguous Speech Retry Tone
- Automated Text-to-Speech (TTS) Appliance State Announcements ("AC on", "Light on", etc.)
Generates and serves standard WAV assets and supports Windows Native audio (winsound).
"""

import os
import sys
import wave
import struct
import math
import threading
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR / "audio_assets"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Native Windows sound support
try:
    import winsound
    WINSOUND_AVAILABLE = True
except ImportError:
    WINSOUND_AVAILABLE = False

# Native TTS support
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False


def _generate_wav_tone(filepath: Path, frequencies: list, duration: float = 0.5, wave_type: str = "sine", sample_rate: int = 22050, volume: float = 0.8):
    """Generates synthetic PCM WAV audio without external heavy dependencies."""
    n_samples = int(sample_rate * duration)
    with wave.open(str(filepath), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        
        n_segments = len(frequencies)
        seg_samples = n_samples // n_segments if n_segments > 0 else n_samples

        for i in range(n_samples):
            t = i / sample_rate
            seg_idx = min(i // seg_samples, n_segments - 1)
            freq = frequencies[seg_idx]

            if wave_type == "sine":
                val = math.sin(2 * math.pi * freq * t)
            elif wave_type == "square":
                val = 1.0 if math.sin(2 * math.pi * freq * t) >= 0 else -1.0
            elif wave_type == "buzzer":
                # Rapid 8Hz pulsing square/sawtooth harsh buzzer
                pulse = 1.0 if (int(t * 12) % 2 == 0) else 0.15
                sq = 1.0 if math.sin(2 * math.pi * freq * t) >= 0 else -1.0
                val = pulse * sq
            elif wave_type == "arpeggio":
                env = math.exp(-3.5 * (t - (seg_idx * (duration / n_segments))))
                val = env * math.sin(2 * math.pi * freq * t)
            else:
                val = math.sin(2 * math.pi * freq * t)

            sample_int = int(32767 * volume * max(-1.0, min(1.0, val)))
            frames.extend(struct.pack('<h', sample_int))

        wf.writeframes(frames)


def ensure_audio_assets():
    """Ensures all signature audio wav files exist in audio_assets directory."""
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    
    chime_file = AUDIO_DIR / "mic_chime.wav"
    if not chime_file.exists():
        # Pleasant 3-note ascending chime: C5 (523Hz), E5 (659Hz), G5 (784Hz)
        _generate_wav_tone(chime_file, [523.25, 659.25, 783.99], duration=0.42, wave_type="arpeggio", volume=0.85)

    buzzer_file = AUDIO_DIR / "buzzer.wav"
    if not buzzer_file.exists():
        # Harsh, loud pulsing 220Hz emergency buzzer
        _generate_wav_tone(buzzer_file, [220.0, 240.0], duration=1.2, wave_type="buzzer", volume=0.95)

    retry_file = AUDIO_DIR / "retry_tone.wav"
    if not retry_file.exists():
        # Neutral double-boop retry prompt (440Hz -> 330Hz)
        _generate_wav_tone(retry_file, [440.0, 330.0], duration=0.35, wave_type="sine", volume=0.6)

    # Pre-render standard appliance TTS files if missing
    tts_map = {
        "ac_on.wav": "AC on",
        "light_on.wav": "Light on",
        "tv_on.wav": "TV on",
        "speaker_on.wav": "Speaker on",
        "fan_on.wav": "Fan on"
    }

    for filename, phrase in tts_map.items():
        fpath = AUDIO_DIR / filename
        if not fpath.exists():
            if PYTTSX3_AVAILABLE:
                try:
                    engine = pyttsx3.init()
                    engine.save_to_file(phrase, str(fpath))
                    engine.runAndWait()
                except Exception:
                    # Fallback to audio tone
                    _generate_wav_tone(fpath, [587.33, 880.0], duration=0.6, volume=0.7)
            else:
                _generate_wav_tone(fpath, [587.33, 880.0], duration=0.6, volume=0.7)


# Initialize assets on import
try:
    ensure_audio_assets()
except Exception as e:
    print(f"Warning initializing audio assets: {e}")


def play_audio_file_async(filename: str) -> None:
    """Plays a WAV file from audio_assets asynchronously without blocking caller."""
    file_path = AUDIO_DIR / filename
    if not file_path.exists():
        ensure_audio_assets()

    def _worker():
        try:
            if WINSOUND_AVAILABLE and sys.platform == "win32" and file_path.exists():
                winsound.PlaySound(str(file_path), winsound.SND_FILENAME | winsound.SND_NODEFAULT)
            elif WINSOUND_AVAILABLE and sys.platform == "win32":
                # Fallback to beep if file somehow unreadable
                winsound.Beep(1000, 200)
            else:
                # Terminal bell for POSIX fallback
                sys.stdout.write('\a')
                sys.stdout.flush()
        except Exception as err:
            print(f"Audio playback notice: {err}")

    threading.Thread(target=_worker, daemon=True).start()


def play_mic_chime() -> None:
    """Plays the signature mic activation chime immediately."""
    play_audio_file_async("mic_chime.wav")


def play_buzzer() -> None:
    """Plays the distinct loud emergency buzzer immediately (no delay)."""
    play_audio_file_async("buzzer.wav")


def play_retry_tone() -> None:
    """Plays neutral tone prompt when speech is ambiguous / unrecognized."""
    play_audio_file_async("retry_tone.wav")


def speak_phrase_async(phrase: str) -> None:
    """Speaks phrase asynchronously via pre-rendered wav or TTS engine."""
    normalized = phrase.lower().strip()
    wav_mapping = {
        "ac on": "ac_on.wav",
        "turn on ac": "ac_on.wav",
        "air conditioner on": "ac_on.wav",
        "light on": "light_on.wav",
        "turn on light": "light_on.wav",
        "electric light on": "light_on.wav",
        "tv on": "tv_on.wav",
        "turn on tv": "tv_on.wav",
        "television on": "tv_on.wav",
        "speaker on": "speaker_on.wav",
        "turn on speaker": "speaker_on.wav",
        "fan on": "fan_on.wav",
        "turn on fan": "fan_on.wav",
        "door on": "fan_on.wav",
        "door lock on": "fan_on.wav"
    }

    if normalized in wav_mapping and (AUDIO_DIR / wav_mapping[normalized]).exists():
        play_audio_file_async(wav_mapping[normalized])
        return

    # Dynamic TTS synthesis via daemon thread
    def _tts_worker():
        try:
            if PYTTSX3_AVAILABLE:
                eng = pyttsx3.init()
                eng.say(phrase)
                eng.runAndWait()
            elif sys.platform == "win32":
                import subprocess
                safe_phrase = phrase.replace("'", "''")
                ps_cmd = f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe_phrase}')"
                subprocess.run(["powershell", "-Command", ps_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"TTS notice: {e}")

    threading.Thread(target=_tts_worker, daemon=True).start()
