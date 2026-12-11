import os
import io
import re
import time
import wave
from collections import deque
from datetime import datetime
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from google import genai
from google.genai import types
from gtts import gTTS

app = FastAPI()

# Cloud Platform එකේ Secrets වලින් API Key එක ලබා ගැනීම
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY)

# අවසන් සංවාද 4 මතක තබා ගැනීම
chat_history = deque(maxlen=4)

@app.get("/")
def home():
    return {"status": "Baymax Cloud Medical Assistant is Running!"}

@app.post("/chat_stream")
async def chat_stream(request: Request):
    start_time = time.time()

    # 1. ESP32 එකෙන් stream වෙන PCM audio කොටස් එකතු කරගැනීම
    pcm_data = bytearray()
    async for chunk in request.stream():
        pcm_data.extend(chunk)

    if len(pcm_data) < 6000:
        return JSONResponse({"status": "too_short"}, status_code=400)

    # 2. RAM එකේම WAV bytes සෑදීම
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm_data)
    wav_bytes = wav_buffer.getvalue()

    history_text = ""
    if chat_history:
        history_text = "පෙර සංවාදය:\n" + "\n".join(chat_history) + "\n"

    now = datetime.now().strftime("%Y-%m-%d, %I:%M %p")

    prompt = f"""
    දැන් වෙලාව: {now}.
    ඔබ 'බේමැක්ස්' (Baymax) — පරිශීලකයාගේ පෞද්ගලික වෛද්‍ය සහායකයා (Personal Medical Assistant).

    නීති:
    1. පරිශීලකයා "Hi Baymax", "Hello Baymax", "හායි බේමැක්ස්" හෝ ඔබව අමතා කතා කළොත්, හරියටම මෙය පමණක් පිළිතුරු ලෙස දෙන්න: "මම ඔබේ පෞද්ගලික වෛද්‍ය සහායක. ඔබට කෙසේද මම උදව් කරන්න ඕන?"
    2. ඔබ සෞඛ්‍ය සහ ලෙඩ රෝග ගැන උපදෙස් දීමට පමණක් සීමා වේ. වෙනත් විෂයයන් ගැන ඇහුවොත් සෞඛ්‍ය ගැන පමණක් උදව් කළ හැකි බව කාරුණිකව කියන්න.
    3. රෝග ලක්ෂණ ඇහුවොත් පැහැදිලි, සරල සිංහලෙන් කෙටි වෛද්‍ය උපදෙසක් (වාක්‍ය 1-2කින්) දී අවශ්‍ය නම් තවත් විස්තරයක් විමසන්න. පපුවේ කැක්කුම, හුස්ම ගැනීමේ අපහසුතා වැනි බරපතල ලක්ෂණ වලදී වහාම වෛද්‍යවරයෙක් හමුවන්න කියන්න.
    4. ඉලක්කම් සහ ඉංග්‍රීසි වචන කටහඬින් කියවීමට පහසු වන සේ සිංහල අකුරුවලින් ලියන්න. '*', '#', '-' සංකේත භාවිතා නොකරන්න.

    {history_text}
    ආකෘතිය: <පරිශීලකයා කියූ දේ> | <ඔබේ සිංහල පිළිතුර>
    """

    # 3. Gemini API Call
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
            prompt
        ],
        config=types.GenerateContentConfig(
            temperature=0.3,
            max_output_tokens=120
        )
    )

    full_text = (response.text or "").strip()

    if "|" in full_text:
        heard_text, bot_reply_text = [p.strip() for p in full_text.split("|", 1)]
        print(f"ඔබ කිව්වේ: {heard_text}")
        chat_history.append(f"පරිශීලකයා: {heard_text} -> බේමැක්ස්: {bot_reply_text}")
    else:
        bot_reply_text = full_text

    bot_reply_text = re.sub(r'[*#_`]', '', bot_reply_text).strip()
    print(f"Baymax උත්තරය: {bot_reply_text}")

    # 4. gTTS මගින් MP3 audio එක RAM එකේ හදා ESP32 වෙත යැවීම
    mp3_buffer = io.BytesIO()
    tts = gTTS(text=bot_reply_text, lang="si", slow=False)
    tts.write_to_fp(mp3_buffer)
    mp3_bytes = mp3_buffer.getvalue()

    elapsed = time.time() - start_time
    print(f"Latency: {elapsed:.2f}s")

    return Response(content=mp3_bytes, media_type="audio/mpeg")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)