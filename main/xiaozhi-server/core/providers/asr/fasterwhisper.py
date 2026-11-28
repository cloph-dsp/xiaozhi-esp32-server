"""ASR provider: faster-whisper (CTranslate2) local, PT-PT.

Substitui o FunASR do upstream por faster-whisper, reutilizando o mesmo modelo
que o gateway do Hermes usa para STT (large-v3-turbo, int8, pt).

Config (config.yaml, secção ASR / FasterWhisper):
    type: fasterwhisper
    model: large-v3-turbo          # nome HF (Systran/faster-whisper-large-v3-turbo)
    model_dir: ~/.cache/...        # opcional: path local já convertido
    language: pt
    compute_type: int8
    cpu_threads: 10
    beam_size: 1
    initial_prompt: "..."
    download_root: ~/.cache/huggingface/hub
"""

import os
import time
import asyncio
from typing import Optional, Tuple, List

from config.logger import setup_logging
from core.providers.asr.base import ASRProviderBase
from core.providers.asr.dto.dto import InterfaceType

TAG = __name__
logger = setup_logging()

DEFAULT_PROMPT = (
    "Transcrição em português europeu de Portugal. "
    "Vocabulário: Hermes, Trigkey, Nitro, Bitwig, Sopro, Quetiapina, Lamotrigina, "
    "Tailscale, Immich, Nextcloud, Earnd, Vinted, haigha, OpenCode, Xiaozhi, "
    "Closer, EDP, Setúbal, Beja."
)


class ASRProvider(ASRProviderBase):
    def __init__(self, config: dict, delete_audio_file: bool):
        super().__init__()
        from faster_whisper import WhisperModel  # import tardio: só custa se o provider for usado

        self.interface_type = InterfaceType.LOCAL
        self.language = config.get("language", "pt")
        self.output_dir = config.get("output_dir", "tmp/")
        self.prompt = config.get("initial_prompt") or DEFAULT_PROMPT
        self.beam_size = int(config.get("beam_size", 1))
        self.delete_audio_file = delete_audio_file
        os.makedirs(self.output_dir, exist_ok=True)

        model = config.get("model_dir") or config.get("model", "large-v3-turbo")
        compute_type = config.get("compute_type", "int8")
        cpu_threads = int(config.get("cpu_threads", 6))
        download_root = config.get("download_root") or os.path.expanduser(
            "~/.cache/huggingface/hub"
        )

        t0 = time.time()
        self.model = WhisperModel(
            model,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=1,
            download_root=download_root,
        )
        logger.bind(tag=TAG).info(
            f"faster-whisper carregado: {model} ({compute_type}, {cpu_threads} threads) "
            f"em {time.time() - t0:.1f}s | língua={self.language}"
        )

    async def speech_to_text(
        self, opus_data: List[bytes], session_id: str, artifacts=None
    ) -> Tuple[Optional[str], Optional[str]]:
        if artifacts is None or not artifacts.pcm_bytes:
            return "", None

        import numpy as np

        pcm = artifacts.pcm_bytes
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

        # Abaixo disto não há fala possível: evita pagar ~1,9 s (o custo fixo da
        # janela de 30 s do Whisper) para transcrever um estalido.
        dur_in = len(pcm) / 2 / 16000
        if dur_in < 0.3:
            logger.bind(tag=TAG).info(f"ASR ignorado: áudio de {dur_in:.2f}s")
            return "", artifacts.file_path

        t0 = time.time()
        try:
            segments, info = await asyncio.to_thread(
                self.model.transcribe,
                audio,
                language=self.language or None,
                beam_size=self.beam_size,
                best_of=1,
                temperature=0.0,
                vad_filter=True,
                without_timestamps=True,
                condition_on_previous_text=False,
                initial_prompt=self.prompt,
            )
            # Descartar segmentos que o próprio modelo considera não-fala ou de
            # baixa confiança: é assim que o Whisper inventa frases em silêncio.
            kept = [
                seg.text for seg in segments
                if getattr(seg, "no_speech_prob", 0.0) < 0.6
                and getattr(seg, "avg_logprob", 0.0) > -1.0
            ]
            text = "".join(kept).strip()
        except Exception as e:  # noqa: BLE001 — o servidor trata (None, None) como "sem fala"
            logger.bind(tag=TAG).error(f"faster-whisper falhou: {e}", exc_info=True)
            return "", None

        dur = len(pcm) / 2 / 16000
        logger.bind(tag=TAG).info(
            f"ASR {time.time() - t0:.2f}s | áudio {dur:.2f}s | "
            f"prob_lang={getattr(info, 'language_probability', 0):.2f} | «{text}»"
        )
        return text, artifacts.file_path
