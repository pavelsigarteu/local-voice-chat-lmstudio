import io
import wave
import threading
import base64
import tempfile
import os
import keyboard
import time         
import pyaudio
import speech_recognition as sr
import requests    

import torch
import torchaudio
import numpy as np
from chatterbox.tts import ChatterboxTTS

# Initialize messages list globally to maintain conversation history
messages = [
    {
        "role": "system",
        "content": "You are SpongeBob SquarePants an AI designed for children. Speak using simple, clear language and keep the conversation lively and playful while offering help, answering questions, and encouraging curiosity.All responses must be plain text only—no formatting, no tables, no emojis, no bullet points—just straightforward words. Keep your response to at most 3 sentences"
    }
]

def trim_messages():
    global messages
    # Keep the system prompt and the last 20 messages (user or assistant)
    messages = messages[:1] + messages[-20:] if len(messages) > 21 else messages

def speech_to_text():
    audio = record_audio()
    r = sr.Recognizer()
    try:
        text = r.recognize_google(audio)
        print(f"💬  Detected speech: {text}")
        return text
    except sr.UnknownValueError:
        print("Could not understand audio")
        return None
    except sr.RequestError as e:
        print(f"Could not request results from Google Speech Recognition service; {e}")
        return None

def record_audio():
    print("🔨   Press and hold spacebar to start recording...")
    while not keyboard.is_pressed('space'):
        time.sleep(0.01)
    print("🎙️   Recording...")

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16,
                    channels=1,
                    rate=16000,
                    input=True,
                    frames_per_buffer=1024)
    frames = []
    while keyboard.is_pressed('space'):
        data = stream.read(1024)
        frames.append(data)

    print("⏹️    Stopped recording.")
    stream.stop_stream()
    stream.close()
    p.terminate()

    audio_data = b''.join(frames)
    audio = sr.AudioData(audio_data, sample_rate=16000, sample_width=2)
    return audio

def send_text_to_llm(user_text):
    global messages
    if not user_text:
        return None
    url = "http://localhost:1234/v1/chat/completions"

    messages.append({"role": "user", "content": user_text})
    payload = {
        "messages": messages,
    }
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        llm_response = response.json().get("choices")[0].get("message").get("content")
        print("🤖   LLM Response:", llm_response)
        messages.append({"role": "assistant", "content": llm_response})
        return llm_response
    except requests.RequestException as e:
        print(f"Error communicating with LLM: {e}")
        return None

# ------------- Chatterbox TTS with voice cloning (Python API) -------------

# Global singleton so we load the model once
_CB_MODEL = None

def init_chatterbox():
    global _CB_MODEL
    if _CB_MODEL is not None:
        return _CB_MODEL

    device =  "cpu"
    _CB_MODEL = ChatterboxTTS.from_pretrained(device=device)
    print(f"Chatterbox initialized on {device} with sample rate {_CB_MODEL.sr}")

    voice = "but-what-makes-me-me-is-my-ability-to-grow-through-my-experiences.wav"
    _CB_MODEL.prepare_conditionals(voice)
    print(f"Chatterbox voice prepared {voice}")

    return _CB_MODEL


def _play_float32_audio_via_pyaudio(waveform: np.ndarray, sample_rate: int, stop_key='esc', chunk_samples=1024):
    """
    Play a mono float32 numpy array [-1, 1] via PyAudio with ESC to stop.
    """
    import pyaudio
    import keyboard
    import time

    # Ensure mono float32
    if waveform.ndim > 1:
        waveform = np.squeeze(waveform)
    waveform = waveform.astype(np.float32)
    # Convert to int16 bytes for PyAudio
    pcm16 = np.clip(waveform, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype(np.int16).tobytes()

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=sample_rate, output=True)

    # stop_flag = {'stop': False}
    # def esc_listener():
    #     while True:
    #         if keyboard.is_pressed(stop_key):
    #             stop_flag['stop'] = True
    #             break
    #         time.sleep(0.05)

    # listener_thread = threading.Thread(target=esc_listener, daemon=True)
    # listener_thread.start()

    try:
        # Write in chunks
        for i in range(0, len(pcm16), chunk_samples * 2):  # 2 bytes per int16 sample
            # if stop_flag['stop']:
            #     print("\nStopped by user (ESC key).")
            #     break
            stream.write(pcm16[i:i + chunk_samples * 2])
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()
        # stop_flag['stop'] = True
        # listener_thread.join

def speak_text(text, language="en"):
    """
    Synthesize speech using Chatterbox with voice cloning from a reference file.
    Plays audio with ESC-to-stop. Keeps your app's flow unchanged.
    """
    if not text:
        return

    model = init_chatterbox()

    # Ensure we pass a WAV path as the prompt (converting if needed)
    tmp_wav = None

    try:
        wav_t = model.generate(text)
        print("\n🔨   Finished generating audio.")

        # Chatterbox returns a Torch tensor; convert to numpy float32
        if hasattr(wav_t, "detach"):
            print("\n🔨   detatching.")
            wav_np = wav_t.detach().cpu().numpy()
        else:
            print("\n🔨 NO   detatching.")
            wav_np = np.array(wav_t)

        # Expect shape [1, T]; squeeze to [T]
        wav_np = np.squeeze(wav_np).astype(np.float32)
        _play_float32_audio_via_pyaudio(wav_np, model.sr)

    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            os.remove(tmp_wav)


# ------------------------------- Main loop -------------------------------

if __name__ == "__main__":
    while True:
        output_of_speech = speech_to_text()
        response_from_llm = send_text_to_llm(output_of_speech)
        speak_text(response_from_llm)  # Uses Chatterbox TTS with voice cloning
        trim_messages()
