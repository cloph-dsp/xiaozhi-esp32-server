"""ASR local com um zipformer streaming (sherpa-onnx).

Motivo: o faster-whisper processa sempre uma janela de 30 s, por isso gasta
~1,6-1,9 s mesmo em frases de 2 s. Medido nas mesmas 6 frases PT-PT, o
zipformer PT (Kroko, int8) deu WER 3,9% em 0,14 s contra 16,3% em 1,65 s do
Whisper small.

O reconhecedor é incremental, mas esta interface é por turno (recebe o áudio
todo), por isso alimenta-se em blocos de 100 ms e no fim fecha-se o stream.
"""

import time
from typing import List, Optional, Tuple

import numpy as np
import sherpa_onnx

from config.logger import setup_logging
from core.providers.asr.base import ASRProviderBase
from core.providers.asr.dto.dto import InterfaceType

TAG = __name__
logger = setup_logging()

# Cauda de silêncio no fim do áudio: o encoder do zipformer tem uma janela de
# 141 frames (≈5,6 s) e sem esta cauda a última palavra sai cortada.
_TAIL_SECONDS = 1.5
_CHUNK = 1600  # 100 ms a 16 kHz


class ASRProvider(ASRProviderBase):
    def __init__(self, config: dict, delete_audio_file: bool):
        super().__init__()
        self.interface_type = InterfaceType.LOCAL
        self.output_dir = config.get("output_dir", "tmp/")
        self.delete_audio_file = delete_audio_file
        self.model_dir = config["model_dir"]
        self.num_threads = int(config.get("num_threads", 4))

        t0 = time.time()
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=f"{self.model_dir}/tokens.txt",
            encoder=f"{self.model_dir}/encoder.onnx",
            decoder=f"{self.model_dir}/decoder.onnx",
            joiner=f"{self.model_dir}/joiner.onnx",
            num_threads=self.num_threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
        )
        logger.bind(tag=TAG).info(
            f"sherpa zipformer carregado em {time.time() - t0:.1f}s "
            f"({self.num_threads} threads)"
        )

    def _transcribe(self, pcm: bytes) -> str:
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        stream = self.recognizer.create_stream()
        for k in range(0, len(samples), _CHUNK):
            stream.accept_waveform(16000, samples[k:k + _CHUNK])
            while self.recognizer.is_ready(stream):
                self.recognizer.decode_stream(stream)
        stream.accept_waveform(
            16000, np.zeros(int(16000 * _TAIL_SECONDS), dtype=np.float32)
        )
        stream.input_finished()
        while self.recognizer.is_ready(stream):
            self.recognizer.decode_stream(stream)
        return self.recognizer.get_result(stream).strip()

    async def speech_to_text(
        self, opus_data: List[bytes], session_id: str, artifacts=None
    ) -> Tuple[Optional[str], Optional[str]]:
        if artifacts is None or not artifacts.pcm_bytes:
            return "", None

        pcm = artifacts.pcm_bytes
        dur = len(pcm) / 2 / 16000
        if dur < 0.3:
            logger.bind(tag=TAG).info(f"ASR ignorado: áudio de {dur:.2f}s")
            return "", artifacts.file_path

        t0 = time.time()
        try:
            text = self._transcribe(pcm)
        except Exception as e:  # noqa: BLE001
            logger.bind(tag=TAG).error(f"zipformer falhou: {e}", exc_info=True)
            return "", artifacts.file_path

        logger.bind(tag=TAG).info(
            f"ASR {time.time() - t0:.2f}s | áudio {dur:.2f}s | «{text}»"
        )
        return text, artifacts.file_path
