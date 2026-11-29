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

# Coda per passare i testi dal thread audio alla finestra grafica
ui_queue = queue.Queue()
transcript_history = []
is_running = True

# Parametri registrazione a blocchi (ogni 4 secondi di parlato)
SAMPLE_RATE = 16000
BLOCK_DURATION = 4  # secondi
SILENCE_THRESHOLD = 0.015  # soglia per ignorare il silenzio radio


def get_ivao_traffic_context():
    """Scarica i piloti vicini o sulla tua frequenza dai dati pubblici IVAO Whazzup."""
    try:
        r = requests.get("https://api.ivao.aero/v2/tracker/whazzup", timeout=3)
        if r.status_code == 200:
            data = r.json()
            pilots = data.get("clients", {}).get("pilots", [])
            # Filtra i piloti vicini all'aeroporto (prime 4 lettere del callsign ATC)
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


def transcribe_audio_chunk(audio_data):
    """Invia il blocco audio a Groq Whisper per la trascrizione."""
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
        # Filtra allucinazioni comuni di Whisper sul rumore statico
        ignore_list = ["Thank you.", "Thanks for watching.", "Sottotitoli", ""]
        if text and text not in ignore_list and len(text) > 2:
            transcript_history.append(text)
            if len(transcript_history) > 10:
                transcript_history.pop(0)
            ui_queue.put(("TRANSCRIPT", text))
    except Exception as e:
        ui_queue.put(("SYSTEM", f"Errore trascrizione: {e}"))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def audio_listener_loop():
    """Registra continuamente l'audio della radio quando qualcuno parla."""
    ui_queue.put(("SYSTEM", f"In ascolto su {config.ATC_CALLSIGN}... Premi {config.HOTKEY.upper()} per aiuto."))
    while is_running:
        recording = sd.rec(
            int(BLOCK_DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=config.AUDIO_DEVICE_INDEX
        )
        sd.wait()
        volume = np.sqrt(np.mean(recording**2))
        if volume > SILENCE_THRESHOLD:
            threading.Thread(target=transcribe_audio_chunk, args=(recording,), daemon=True).start()


def generate_atc_suggestion():
    """Chiamato quando premi F12: suggerisce la risposta ATC esatta."""
    ui_queue.put(("SYSTEM", "⏳ Generazione risposta ATC in corso..."))
    recent_radio = "\n".join(transcript_history[-4:]) if transcript_history else "Nessuna trasmissione recente trascritta."
    traffic_context = get_ivao_traffic_context()

    prompt = f"""Sei un istruttore esperto di Controllo del Traffico Aereo (ATC) su IVAO.
Postazione attuale: {config.ATC_CALLSIGN}.

Ultime trasmissioni ascoltate in frequenza (potrebbero contenere errori fonetici):
{recent_radio}

Traffico IVAO rilevato nei dintorni:
{traffic_context}

Compito:
1. Interpreta cosa ha chiesto o riportato l'ultimo pilota (correggendo eventuali errori di trascrizione audio).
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


def on_hotkey_pressed():
    threading.Thread(target=generate_atc_suggestion, daemon=True).start()


# --- INTERFACCIA GRAFICA OVERLAY ---
class CopilotUI:
    def __init__(self, root):
        self.root = root
        self.root.title("IVAO Aurora ATC Copilot")
        self.root.geometry("460x420")
        self.root.attributes("-topmost", True)  # Sempre sopra Aurora
        self.root.configure(bg="#12161f")

        header = tk.Label(
            root,
            text=f"🎧 AURORA COPILOT | {config.ATC_CALLSIGN} | Premi [{config.HOTKEY.upper()}]",
            bg="#1e2533",
            fg="#38bdf8",
            font=("Consolas", 10, "bold"),
            pady=6
        )
        header.pack(fill=tk.X)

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
        self.text_area.tag_config("transcript", foreground="#94a3b8")
        self.text_area.tag_config("suggestion", foreground="#4ade80", font=("Consolas", 10, "bold"))
        self.text_area.tag_config("system", foreground="#facc15")

        btn = tk.Button(
            root,
            text=f"Cosa rispondo? ({config.HOTKEY.upper()})",
            command=on_hotkey_pressed,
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
            if msg_type == "TRANSCRIPT":
                self.text_area.insert(tk.END, f"📻 PILOTA: {content}\n", "transcript")
            elif msg_type == "SUGGESTION":
                self.text_area.insert(tk.END, f"\n✅ RISPOSTA CONSIGLIATA:\n{content}\n{'-'*40}\n", "suggestion")
            else:
                self.text_area.insert(tk.END, f"ℹ️ {content}\n", "system")
            self.text_area.see(tk.END)
        self.root.after(200, self.update_ui)


if __name__ == "__main__":
    keyboard.add_hotkey(config.HOTKEY, on_hotkey_pressed)
    threading.Thread(target=audio_listener_loop, daemon=True).start()

    root = tk.Tk()
    app = CopilotUI(root)
    try:
        root.mainloop()
    finally:
        is_running = False
