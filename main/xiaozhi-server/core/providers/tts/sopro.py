"""TTS provider: Sopro V2 Turbo local, com streaming verdadeiro.

O `/speak` do Sopro devolve o WAV completo — para uma frase curta são ~3 s de
espera antes do primeiro som. O `/stream` devolve PCM int16 mono a 24 kHz em
HTTP chunked e o primeiro chunk chega em ~1,1 s. Este provider consome esse
fluxo, reamostra para a taxa do device (16 kHz), codifica em Opus 60 ms e
entrega os frames à fila do servidor à medida que chegam.

Config (config.yaml, secção TTS / SoproTTS):
    type: sopro
    stream_url: http://127.0.0.1:8772/stream
    speak_url:  http://127.0.0.1:8772/speak     # fallback não-stream
    lang: pt
    source_sample_rate: 24000
    timeout: 120
"""

import audioop
import json
import time
import urllib.request

from config.logger import setup_logging
from core.providers.tts.base import TTSProviderBase
from core.providers.tts.dto.dto import InterfaceType, SentenceType
from core.utils.tts import MarkdownCleaner

TAG = __name__
logger = setup_logging()


class TTSProvider(TTSProviderBase):
    def __init__(self, config, delete_audio_file):
        super().__init__(config, delete_audio_file)
        self.stream_url = config.get("stream_url", "http://127.0.0.1:8772/stream")
        self.speak_url = config.get("speak_url", "http://127.0.0.1:8772/speak")
        self.lang = config.get("lang", "pt")
        self.src_rate = int(config.get("source_sample_rate", 24000))
        self.timeout = float(config.get("timeout", 120))
        self.interface_type = InterfaceType.SINGLE_STREAM

    # ------------------------------------------------------------------ utils
    def _body(self, text: str) -> bytes:
        return json.dumps({"text": text, "lang": self.lang}).encode("utf-8")

    def _post(self, url: str, text: str):
        req = urllib.request.Request(
            url, data=self._body(text), headers={"Content-Type": "application/json"}
        )
        return urllib.request.urlopen(req, timeout=self.timeout)

    # ------------------------------------------------- não-stream (checkpoint)
    async def text_to_speak(self, text, output_file):
        """Caminho não-streaming: devolve o WAV completo do /speak."""
        import asyncio

        def _get() -> bytes:
            with self._post(self.speak_url, text) as r:
                return r.read()

        wav = await asyncio.to_thread(_get)
        if output_file:
            with open(output_file, "wb") as fh:
                fh.write(wav)
        return wav

    # -------------------------------------------------------------- streaming
    def to_tts_stream(self, text, opus_handler=None) -> None:
        emit = opus_handler or self.handle_opus
        original_text = text
        text = MarkdownCleaner.clean_markdown(text or "").strip()
        if not text:
            return

        t0 = time.time()
        first_frame_at = None
        state = None
        carry = b""
        frames = 0

        try:
            resp = self._post(self.stream_url, text)
        except Exception as exc:  # noqa: BLE001
            logger.bind(tag=TAG).error(f"Sopro /stream falhou: {exc}")
            return

        try:
            # O marcador FIRST diz ao leitor que uma frase nova começou.
            self.tts_audio_queue.put(
                (SentenceType.FIRST, None, original_text, getattr(self, "current_sentence_id", None))
            )
            with resp:
                while True:
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    if carry:
                        chunk = carry + chunk
                        carry = b""
                    if len(chunk) % 2:  # amostras de 16 bits partidas na fronteira
                        carry = chunk[-1:]
                        chunk = chunk[:-1]
                    pcm, state = audioop.ratecv(
                        chunk, 2, 1, self.src_rate, self.conn.sample_rate, state
                    )
                    if pcm:
                        self.opus_encoder.encode_pcm_to_opus_stream(pcm, False, emit)
                        frames += 1
                        if first_frame_at is None:
                            first_frame_at = time.time() - t0
            self.opus_encoder.encode_pcm_to_opus_stream(b"", True, emit)
        except Exception as exc:  # noqa: BLE001
            logger.bind(tag=TAG).error(f"Sopro streaming interrompido: {exc}")
        finally:
            logger.bind(tag=TAG).info(
                f"Sopro «{original_text[:40]}» 1.º áudio {first_frame_at or -1:.2f}s "
                f"total {time.time() - t0:.2f}s ({frames} chunks)"
            )
