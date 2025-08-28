from fastrtc import ReplyOnPause, Stream, get_stt_model, get_tts_model
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

stt_model = get_stt_model()  # moonshine/base
tts_model = get_tts_model()  # kokoro
chat_model = init_chat_model(
    model="any",  # Not used by LM Studio, but required by the interface
    model_provider="openai",
    base_url="http://localhost:1234/v1",  # LM Studio's default local endpoint
    api_key="any",  # Required dummy key for LM Studio's API
)

# Maintain conversation history across interactions
messages = []
messages.append(SystemMessage(content="You are SpongeBob, the the AI for kids! Critial, most important: Do not use *, asterisk, emojis, reply in text only, and never use ALL CAPS"))

def echo(audio):
    transcript = stt_model.stt(audio)
    print(f"Transcript: {transcript}")
    
    # Add the user's message to the history
    messages.append(HumanMessage(content=transcript))
    
    # Invoke the model with the full conversation history
    response = chat_model.invoke(messages)
    response_text = response.content
    print(f"Response: {response_text}")
    
    # Add the AI's response to the history for future context
    messages.append(AIMessage(content=response_text))
    
    # Stream the TTS response
    for audio_chunk in tts_model.stream_tts_sync(response_text):
        yield audio_chunk

stream = Stream(ReplyOnPause(echo), modality="audio", mode="send-receive")
stream.ui.launch()