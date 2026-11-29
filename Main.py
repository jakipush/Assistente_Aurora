import threading
import queue
import time
import tempfile
import os
import tkinter as tk
from tkinter import scrolledtext
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
import keyboard
import requests
from groq import Groq
import config

client = Groq(api_key=config.GROQ_API_KEY)

ui_queue = queue.Queue()
transcript_history = []
is_running = True
is_recording = False

SAMPLE_RATE = 16000


def find_aurora_audio_device():
    """Cerca automaticamente VB-Audio Virtual Cable (CABLE Output) per isolare solo Aurora."""
    if config.AUDIO_DEVICE_INDEX is not None:
        return config.AUDIO_DEVICE_INDEX, f"Dispositivo manuale (index {config.AUDIO_DEVICE_INDEX})"
    try:
        devices = sd.query_devices()
        for idx, dev in enumerate(devices):
            if "CABLE Output" in dev["name"] and dev["max_input_channels"] > 0:
                return idx, f"Solo Aurora ({dev['name']})"
    except Exception:
        pass
    return None, "Dispositivo audio predefinito"


def get_ivao_traffic_context():
    """Scarica i piloti vicini o sulla tua frequenza dai dati pubblici IVAO Whazzup."""
    try:
        r = requests.get("https://api.ivao.aero/v2/tracker/whazzup", timeout=3)
        if r.status_code == 200:
            data = r.json()
            pilots = data.get("clients", {}).get("pilots", [])
            airport_icao = config.ATC_CALLSIGN[:4].upper()
            nearby = []
            for p in pilots:
                fp = p.get("flightPlan") or {}
                if fp.get("departureId") == airport_icao or fp.get("arrivalId") == airport_icao:
                    nearby.append(
                        f"{p.get('callsign')} ({fp.get('aircraftId', '?')}) "
                        f"DEP:{fp.get('departureId')} ARR:{fp.get('arrivalId')} "
                        f"ALT:{p.get('lastTrack', {}).get('altitude')}ft"
                    )
            return "\n".join(nearby[:15]) if nearby else "Nessun piano di volo rilevato vicino a " + airport_icao
    except Exception:
        pass
    return "Dati traffico IVAO non raggiungibili al momento."


def transcribe_audio_buffer(audio_data):
    """Invia l'audio registrato mentre tenevi premuto CTRL Sinistro a Groq Whisper."""
    if len(audio_data) < SAMPLE_RATE * 0.4:  # Ignora pressioni accidentali sotto 0.4s
        ui_queue.put(("STATUS", f"Pronto | [{config.LISTEN_KEY.upper()}] Ascolta | [{config.SUGGEST_KEY.upper()}] Risposta"))
        return

    ui_queue.put(("STATUS", "⏳ Trascrizione messaggio..."))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        temp_path = tmp.name
        write(temp_path, SAMPLE_RATE, (audio_data * 32767).astype(np.int16))

    try:
        with open(temp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(temp_path, audio_file.read()),
                model="whisper-large-v3",
                prompt="IVAO ATC aviation radio communication, callsigns, flight levels, QNH, squawk, cleared for takeoff, ILS runway.",
                response_format="text"
            )
        text = transcription.strip()
        if text and len(text) > 1:
            transcript_history.append(text)
            if len(transcript_history) > 10:
                transcript_history.pop(0)
            ui_queue.put(("TRANSCRIPT", text))
        else:
            ui_queue.put(("SYSTEM", "Nessun parlato rilevato nel blocco audio."))
    except Exception as e:
        ui_queue.put(("SYSTEM", f"Errore trascrizione: {e}"))
    finally:
        ui_queue.put(("STATUS", f"Pronto | [{config.LISTEN_KEY.upper()}] Ascolta | [{config.SUGGEST_KEY.upper()}] Risposta"))
        if os.path.exists(temp_path):
            os.remove(temp_path)


def ptt_listener_loop():
    """Registra solo finché il tasto CTRL Sinistro resta premuto."""
    global is_recording
    device_idx, device_label = find_aurora_audio_device()
    ui_queue.put(("SYSTEM", f"Sorgente audio: {device_label}"))
    ui_queue.put(("SYSTEM", f"Pronto. Tieni premuto [{config.LISTEN_KEY.upper()}] mentre parla il pilota."))

    while is_running:
        if keyboard.is_pressed(config.LISTEN_KEY):
            is_recording = True
            ui_queue.put(("STATUS", "🔴 IN ASCOLTO (rilascia CTRL per trascrivere)..."))
            recorded_chunks = []

            def audio_callback(indata, frames, time_info, status):
                if is_recording:
                    recorded_chunks.append(indata.copy())

            try:
                with sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    device=device_idx,
                    callback=audio_callback
                ):
                    while keyboard.is_pressed(config.LISTEN_KEY) and is_running:
                        time.sleep(0.03)
            except Exception as e:
                ui_queue.put(("SYSTEM", f"Errore scheda audio: {e}"))
                time.sleep(1)

            is_recording = False
            if recorded_chunks:
                full_audio = np.concatenate(recorded_chunks, axis=0)
                threading.Thread(target=transcribe_audio_buffer, args=(full_audio,), daemon=True).start()
            else:
                ui_queue.put(("STATUS", f"Pronto | [{config.LISTEN_KEY.upper()}] Ascolta | [{config.SUGGEST_KEY.upper()}] Risposta"))

        time.sleep(0.05)


def generate_atc_suggestion():
    """Chiamato quando premi F12: suggerisce la risposta ATC esatta."""
    ui_queue.put(("SYSTEM", "⏳ Generazione risposta ATC in corso..."))
    recent_radio = "\n".join(transcript_history[-3:]) if transcript_history else "Nessuna trasmissione recente trascritta."
    traffic_context = get_ivao_traffic_context()

    prompt = f"""Sei un istruttore esperto di Controllo del Traffico Aereo (ATC) su IVAO.
Postazione attuale: {config.ATC_CALLSIGN}.

Ultime trasmissioni del pilota catturate (potrebbero contenere errori fonetici):
{recent_radio}

Traffico IVAO rilevato nei dintorni:
{traffic_context}

Compito:
1. Interpreta cosa ha chiesto o riportato il pilota (correggendo eventuali errori di trascrizione radio).
2. Scrivi ESATTAMENTE la risposta radio che il controllore deve leggere, in fraseologia standard ICAO inglese (e italiana se pertinente), concisa e pronta da pronunciare.
3. Aggiungi 1 riga di nota rapida solo se serve ricordare qualcosa (es. controllare QNH, squawk o separazione)."""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=300
        )
        suggestion = response.choices[0].message.content.strip()
        ui_queue.put(("SUGGESTION", suggestion))
    except Exception as e:
        ui_queue.put(("SYSTEM", f"Errore AI: {e}"))


def on_suggest_pressed():
    threading.Thread(target=generate_atc_suggestion, daemon=True).start()


# --- INTERFACCIA GRAFICA OVERLAY ---
class CopilotUI:
    def __init__(self, root):
        self.root = root
        self.root.title("IVAO Aurora ATC Copilot")
        self.root.geometry("470x440")
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#12161f")

        header = tk.Label(
            root,
            text=f"🎧 AURORA COPILOT | {config.ATC_CALLSIGN}",
            bg="#1e2533",
            fg="#38bdf8",
            font=("Consolas", 10, "bold"),
            pady=6
        )
        header.pack(fill=tk.X)

        self.status_bar = tk.Label(
            root,
            text=f"Pronto | [{config.LISTEN_KEY.upper()}] Ascolta | [{config.SUGGEST_KEY.upper()}] Risposta",
            bg="#0f172a",
            fg="#94a3b8",
            font=("Consolas", 9),
            pady=4
        )
        self.status_bar.pack(fill=tk.X)

        self.text_area = scrolledtext.ScrolledText(
            root,
            wrap=tk.WORD,
            bg="#12161f",
            fg="#e2e8f0",
            font=("Consolas", 10),
            borderwidth=0,
            padx=10,
            pady=10
        )
        self.text_area.pack(expand=True, fill=tk.BOTH)
        self.text_area.tag_config("transcript", foreground="#e2e8f0")
        self.text_area.tag_config("suggestion", foreground="#4ade80", font=("Consolas", 10, "bold"))
        self.text_area.tag_config("system", foreground="#facc15")

        btn = tk.Button(
            root,
            text=f"Cosa rispondo? ({config.SUGGEST_KEY.upper()})",
            command=on_suggest_pressed,
            bg="#0284c7",
            fg="white",
            font=("Arial", 10, "bold"),
            relief=tk.FLAT,
            pady=6
        )
        btn.pack(fill=tk.X)

        self.update_ui()

    def update_ui(self):
        while not ui_queue.empty():
            msg_type, content = ui_queue.get()
            if msg_type == "STATUS":
                color = "#ef4444" if "IN ASCOLTO" in content else "#94a3b8"
                self.status_bar.config(text=content, fg=color)
            elif msg_type == "TRANSCRIPT":
                self.text_area.insert(tk.END, f"📻 PILOTA: {content}\n", "transcript")
            elif msg_type == "SUGGESTION":
                self.text_area.insert(tk.END, f"\n✅ RISPOSTA CONSIGLIATA:\n{content}\n{'-'*42}\n", "suggestion")
            else:
                self.text_area.insert(tk.END, f"ℹ️ {content}\n", "system")
            self.text_area.see(tk.END)
        self.root.after(100, self.update_ui)


if __name__ == "__main__":
    keyboard.add_hotkey(config.SUGGEST_KEY, on_suggest_pressed)
    threading.Thread(target=ptt_listener_loop, daemon=True).start()

    root = tk.Tk()
    app = CopilotUI(root)
    try:
        root.mainloop()
    finally:
        is_running = False
