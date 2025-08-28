import os
import keyboard
import time         
import pyaudio
import speech_recognition as sr
import requests    

import numpy as np
from chatterbox.tts import ChatterboxTTS

import sounddevice as sd
import keyboard
import threading
import time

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


def speak_text(text, language="en"):
    if not text:
        return

    model = init_chatterbox()
    tensor = model.generate(text)                # Torch Tensor [1, T]
    wav = tensor.squeeze().cpu().numpy().astype(np.float32)

    # Non-blocking play; returns immediately
    sd.play(wav, model.sr)
    # Block until done or sd.stop() is called
    sd.wait()


# ------------------------------- Main loop -------------------------------

if __name__ == "__main__":
    while True:
        output_of_speech = speech_to_text()
        response_from_llm = send_text_to_llm(output_of_speech)
        speak_text(response_from_llm)  # Uses Chatterbox TTS with voice cloning
        trim_messages()
