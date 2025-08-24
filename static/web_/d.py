import io
import os
import socket
import struct
import threading
import wave
import requests
import webrtcvad
from collections import deque

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
RASA_URL = os.getenv("RASA_URL", "http://127.0.0.1:5005/webhooks/rest/webhook")
TTS_VOICE_MODEL = os.getenv("TTS_VOICE_MODEL", "aura-2-thalia-en")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "5001"))

if not DEEPGRAM_API_KEY:
    raise RuntimeError("DEEPGRAM_API_KEY not set")

# ---- AudioSocket constants (from Asterisk docs)
TYPE_TERMINATE = 0x00
TYPE_UUID      = 0x01
TYPE_DTMF      = 0x03
TYPE_AUDIO     = 0x10

SAMPLE_RATE = 8000             # AudioSocket requires 8 kHz
SAMPLE_WIDTH = 2               # 16-bit PCM
CHANNELS = 1

FRAME_MS = 20                  # We'll treat/send audio in 20 ms frames
SAMPLES_PER_FRAME = SAMPLE_RATE * FRAME_MS // 1000   # 160 samples @ 8kHz
BYTES_PER_FRAME = SAMPLES_PER_FRAME * SAMPLE_WIDTH   # 320 bytes

# ---- Simple VAD segmenter using webrtcvad
class VADSegmenter:
    """
    Segments incoming PCM16@8k frames into utterances using WebRTC VAD.

    Strategy:
      - Consider speech "active" after a few consecutive voiced frames.
      - Consider utterance "ended" after enough consecutive unvoiced frames.
    """
    def _init_(self, aggressiveness=2, start_trigger_frames=3, end_trigger_frames=25):
        """
        aggressiveness: 0..3 (3 is most aggressive = more likely to classify as silence)
        start_trigger_frames: number of consecutive voiced frames to start an utterance
        end_trigger_frames: number of consecutive unvoiced frames to end an utterance
            25 frames * 20 ms = 500 ms of silence
        """
        self.vad = webrtcvad.Vad(aggressiveness)
        self.start_trigger = start_trigger_frames
        self.end_trigger = end_trigger_frames
        self.buffer = bytearray()
        self.speech_active = False
        self.voiced_streak = 0
        self.unvoiced_streak = 0

    def add_audio(self, pcm_bytes):
        """
        Feed raw PCM bytes (any multiple of 20ms frames).
        Yields zero or more complete utterance bytes when silence detected.
        """
        outputs = []
        # Process per 20ms frame (320 bytes at 8k/16-bit/mono)
        # If leftover from last call, prepend first to make whole frames.
        self.buffer.extend(pcm_bytes)
        # We'll classify on a rolling basis but collect active utterance separately.
        # Use a second buffer to store current utterance.
        if not hasattr(self, "_utt"):
            self._utt = bytearray()

        # process only whole frames
        total = len(self.buffer)
        usable = total - (total % BYTES_PER_FRAME)
        view = memoryview(self.buffer)[:usable]

        for off in range(0, usable, BYTES_PER_FRAME):
            frame = view[off:off+BYTES_PER_FRAME]
            is_voiced = self.vad.is_speech(bytes(frame), SAMPLE_RATE)

            if is_voiced:
                self.voiced_streak += 1
                self.unvoiced_streak = 0
                self._utt.extend(frame)
                if not self.speech_active and self.voiced_streak >= self.start_trigger:
                    self.speech_active = True
            else:
                self.unvoiced_streak += 1
                self.voiced_streak = 0
                if self.speech_active:
                    # If we've started speech, still append the (quiet) frame to keep timing natural
                    self._utt.extend(frame)
                    if self.unvoiced_streak >= self.end_trigger:
                        # Utterance ended
                        outputs.append(bytes(self._utt))
                        self._utt.clear()
                        self.speech_active = False
                        self.unvoiced_streak = 0

        # keep remainder for next time
        remainder = self.buffer[usable:]
        self.buffer = bytearray(remainder)
        return outputs

    def flush(self):
        """Call on hangup to emit any tail utterance."""
        out = None
        if getattr(self, "_utt", None) and len(self._utt) > 0:
            out = bytes(self._utt)
            self._utt.clear()
        return out

# ---- Small helpers
def pcm16_to_wav_bytes(pcm: bytes, sample_rate=SAMPLE_RATE, channels=CHANNELS) -> bytes:
    """Wrap raw PCM16LE into a WAV container (in-memory)."""
    bio = io.BytesIO()
    with wave.open(bio, 'wb') as w:
        w.setnchannels(channels)
        w.setsampwidth(SAMPLE_WIDTH)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return bio.getvalue()

def wav_bytes_to_pcm16(wav_bytes: bytes) -> bytes:
    """Extract raw PCM16 from a WAV blob (assumed mono/16-bit)."""
    bio = io.BytesIO(wav_bytes)
    with wave.open(bio, 'rb') as w:
        assert w.getnchannels() == 1, "TTS returned multi-channel audio; expected mono"
        assert w.getsampwidth() == 2, "TTS returned non-16-bit audio"
        assert w.getframerate() == SAMPLE_RATE, f"TTS returned {w.getframerate()} Hz; expected {SAMPLE_RATE} Hz"
        frames = w.readframes(w.getnframes())
        return frames

# ---- Deepgram STT (pre-recorded)
def deepgram_transcribe_wav(wav_bytes: bytes) -> str:
    url = "https://api.deepgram.com/v1/listen"
    # Typical helpful params: smart_format punctuates & normalizes; language optional.
    params = {"smart_format": "true", "model": "nova-3"}  # adjust model as you prefer
    headers = {
        "Authorization": f"Token {DEEPGRAM_API_KEY}",
        "Content-Type": "audio/wav",
    }
    resp = requests.post(url, headers=headers, params=params, data=wav_bytes, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    # Extract best transcript
    try:
        return data["results"]["channels"][0]["alternatives"][0]["transcript"].strip()
    except Exception:
        return ""

# ---- Rasa REST webhook
def rasa_reply_text(user_text: str, sender: str) -> str:
    payload = {"sender": sender, "message": user_text}
    resp = requests.post(RASA_URL, json=payload, timeout=60)
    resp.raise_for_status()
    arr = resp.json()
    # Concatenate any text fields
    parts = [m.get("text","").strip() for m in arr if "text" in m and m.get("text")]
    return "\n".join([p for p in parts if p])

# ---- Deepgram TTS (REST)
def deepgram_tts_wav(text: str) -> bytes:
    """
    Request Linear16 8kHz audio. REST defaults include a WAV container;
    we’ll parse to raw PCM before sending over AudioSocket.
    """
    url = "https://api.deepgram.com/v1/speak"
    params = {
        "model": TTS_VOICE_MODEL,   # e.g., "aura-2-thalia-en"
        "encoding": "linear16",
        "sample_rate": str(SAMPLE_RATE),
        "container": "wav",         # ensure WAV, then strip header
    }
    headers = {
        "Authorization": f"Token {DEEPGRAM_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "audio/wav",      # we expect a WAV body
    }
    resp = requests.post(url, headers=headers, params=params, json={"text": text}, timeout=60)
    resp.raise_for_status()
    return resp.content  # WAV bytes

# ---- AudioSocket I/O helpers
def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly n bytes or raise ConnectionError."""
    chunks = []
    got = 0
    while got < n:
        chunk = sock.recv(n - got)
        if not chunk:
            raise ConnectionError("socket closed")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)

def recv_frame(sock: socket.socket):
    """
    Read one AudioSocket frame:
      1 byte type
      2 bytes payload length (big-endian)
      payload
    """
    header = recv_exact(sock, 3)
    ftype = header[0]
    length = struct.unpack(">H", header[1:3])[0]  # 16-bit BE
    payload = recv_exact(sock, length) if length else b""
    return ftype, payload

def send_audio_frames(sock: socket.socket, pcm: bytes):
    """
    Stream PCM back to Asterisk as type 0x10 frames, chunked at 20 ms (320 bytes).
    Asterisk will play it immediately to the caller.
    """
    # If length isn't an exact multiple of a frame, pad last frame with zeros.
    if len(pcm) % BYTES_PER_FRAME != 0:
        pad = BYTES_PER_FRAME - (len(pcm) % BYTES_PER_FRAME)
        pcm += b"\x00" * pad

    for off in range(0, len(pcm), BYTES_PER_FRAME):
        frame = pcm[off:off+BYTES_PER_FRAME]
        header = struct.pack(">BH", TYPE_AUDIO, len(frame))  # type + len (BE)
        sock.sendall(header + frame)

def handle_connection(conn: socket.socket, addr):
    print(f"[+] Connected from {addr}")
    uuid_hex = None
    vad = VADSegmenter(aggressiveness=2, start_trigger_frames=3, end_trigger_frames=25)

    try:
        # Expect the first frame to be UUID (type 0x01)
        ftype, payload = recv_frame(conn)
        if ftype == TYPE_UUID and len(payload) == 16:
            uuid_hex = payload.hex()
            print(f"[*] UUID: {uuid_hex}")
        else:
            print("[!] First frame wasn't UUID; continuing anyway")

        # Receive loop
        while True:
            ftype, payload = recv_frame(conn)

            if ftype == TYPE_TERMINATE:
                print("[*] Terminate received")
                break

            if ftype == TYPE_DTMF:
                # DTMF is 1 ascii byte (e.g., b'5'); you could route on this if desired
                if payload:
                    print(f"[*] DTMF: {payload.decode('ascii','ignore')}")
                continue

            if ftype == TYPE_AUDIO:
                # Feed audio to VAD segmenter
                for utter_pcm in vad.add_audio(payload):
                    # 1) send to STT
                    wav = pcm16_to_wav_bytes(utter_pcm)
                    text = deepgram_transcribe_wav(wav)
                    print(f"[STT] {text!r}")
                    if not text:
                        continue

                    # 2) ask Rasa
                    reply = rasa_reply_text(text, sender=uuid_hex or "caller")
                    if not reply:
                        reply = "Sorry, I didn't catch that."
                    print(f"[BOT] {reply!r}")

                    # 3) synthesize TTS -> WAV -> PCM
                    tts_wav = deepgram_tts_wav(reply)
                    tts_pcm = wav_bytes_to_pcm16(tts_wav)

                    # 4) stream back to Asterisk as audio frames
                    send_audio_frames(conn, tts_pcm)

            else:
                # Unknown frame type; per spec we could send 0xFF error, but
                # simply log and ignore to keep things resilient.
                print(f"[!] Unknown frame type: 0x{ftype:02x}, {len(payload)} bytes")

    except (ConnectionError, OSError) as e:
        print(f"[x] Connection error: {e}")
    finally:
        # Flush any tail utterance on hangup
        tail = vad.flush()
        if tail:
            try:
                wav = pcm16_to_wav_bytes(tail)
                text = deepgram_transcribe_wav(wav)
                if text:
                    reply = rasa_reply_text(text, sender=uuid_hex or "caller")
                    if not reply:
                        reply = "Goodbye."
                    tts_wav = deepgram_tts_wav(reply)
                    tts_pcm = wav_bytes_to_pcm16(tts_wav)
                    send_audio_frames(conn, tts_pcm)
            except Exception as e:
                print(f"[!] Error during flush: {e}")

        try:
            conn.close()
        except Exception:
            pass
        print(f"[-] Disconnected {addr}")

def serve():
    with socket.create_server((HOST, PORT), reuse_port=True) as srv:
        print(f"AudioSocket server listening on {HOST}:{PORT}")
        while True:
            conn, addr = srv.accept()
            threading.Thread(target=handle_connection, args=(conn, addr), daemon=True).start()

if _name_ == "_main_":
    serve()