import io
import os
import struct
import wave
from dotenv import load_dotenv
from groq import Groq


def transcribe_test():
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        print("GROQ_API_KEY not set. Skipping live Groq transcription test.")
        return

    try:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(struct.pack("<16000h", *([0] * 16000)))
        audio_bytes = buf.getvalue()
        print("Audio bytes length:", len(audio_bytes))

        client = Groq(api_key=groq_api_key)
        result = client.audio.transcriptions.create(
            file=("test.wav", audio_bytes, "audio/wav"),
            model="whisper-large-v3-turbo",
            language="en",
        )
        print("Result:", getattr(result, "text", ""))
    except Exception as e:
        print(f"Transcription test failed cleanly: {e}")


if __name__ == "__main__":
    transcribe_test()
