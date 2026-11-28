"""LLM provider: Hermes Agent via o api_server OpenAI-compatible do gateway.

O gateway do Hermes expõe POST /v1/chat/completions (modelo "hermes-agent") com o
agente completo: memória, skills, ferramentas. Este provider liga o pipeline de voz
a esse endpoint, com duas coisas que o provider `openai` genérico não faz:

  * X-Hermes-Session-Id  — continuidade de conversa (o xiaozhi cria um session_id
                           por ligação de device; cada um vira sessão no Hermes).
  * X-Hermes-Session-Key — âmbito de memória por canal ("voice-node"), para o canal
                           de voz não se misturar com o chat de texto.

Config (config.yaml, secção LLM / HermesLLM):
    type: hermes
    base_url: http://127.0.0.1:8642/v1
    model_name: hermes-agent
    api_key_env: API_SERVER_KEY       # lido de ~/.hermes/.env, nunca escrito no config
    session_key: voice-node
    max_tokens: 400
    voice_prompt: "..."               # acrescentado ao system prompt
"""

import os
import time
from typing import Generator, Optional

import openai

from config.logger import setup_logging
from core.providers.llm.base import LLMProviderBase

TAG = __name__
logger = setup_logging()

VOICE_RULE = (
    "Estás a falar por voz, num altifalante pequeno. Responde em português europeu "
    "de Portugal (nunca brasileiro). Uma a três frases curtas, linguagem falada, "
    "sem markdown, sem listas, sem emojis, sem parênteses técnicos. Não digas que és "
    "um modelo nem descrevas o que vais fazer: responde."
)


def _read_env_file(path: str) -> dict:
    out = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip("'\"")
    except OSError:
        pass
    return out


class LLMProvider(LLMProviderBase):
    def __init__(self, config: dict):
        self.base_url = config.get("base_url", "http://127.0.0.1:8642/v1")
        self.model_name = config.get("model_name", "hermes-agent")
        self.session_key = config.get("session_key", "voice-node")
        self.max_tokens = int(config.get("max_tokens", 400))
        self.temperature = config.get("temperature")
        self.voice_prompt = config.get("voice_prompt") or VOICE_RULE

        api_key = config.get("api_key") or ""
        env_name = config.get("api_key_env")
        if not api_key and env_name:
            api_key = os.environ.get(env_name, "")
            if not api_key:
                api_key = _read_env_file(
                    os.path.expanduser("~/.hermes/.env")
                ).get(env_name, "")
        if not api_key:
            raise ValueError(
                "Hermes LLM: falta a chave. Define api_key_env: API_SERVER_KEY "
                "(em ~/.hermes/.env) ou api_key no config."
            )

        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=float(config.get("timeout", 60)),
            default_headers={"X-Hermes-Session-Key": self.session_key},
        )
        # O xiaozhi gera um session_id novo por ligação de device. Se cada
        # utterance abrir uma sessão nova no Hermes, o prompt do agente é
        # pré-preenchido de raiz e o TTFT triplica. Fixar a sessão mantém a
        # cache quente E dá continuidade à conversa entre carregamentos no botão.
        self.fixed_session = bool(config.get("fixed_session", True))
        # Mandar o histórico local é redundante com a sessão do Hermes.
        self.send_history = bool(config.get("send_history", False))
        # A sessão fixa mantém o prefill quente, mas o histórico cresce a cada
        # turno e o TTFT deriva com o tempo. Rodar a sessão depois de um
        # intervalo de silêncio mantém a conversa quente durante um diálogo
        # seguido e reinicia o contexto quando o assunto já mudou.
        self.session_ttl = int(config.get("session_ttl_s", 1200))
        self._session_epoch = 0
        self._last_turn_at = 0.0
        logger.bind(tag=TAG).info(
            f"Hermes LLM: {self.base_url} modelo={self.model_name} "
            f"session_key={self.session_key} fixed_session={self.fixed_session} "
            f"ttl={self.session_ttl}s"
        )

    # ---------------------------------------------------------------- helpers
    def _prepare(self, dialogue: list) -> list:
        """Injeta a regra de voz no system prompt e limpa campos que o Hermes não usa."""
        msgs = []
        for m in dialogue:
            role = m.get("role")
            content = m.get("content")
            if role == "tool" or m.get("tool_calls"):
                continue
            if content is None:
                continue
            msgs.append({"role": role, "content": content})

        # O gateway do Hermes guarda a sessão (comprovado: mandou-se uma mensagem
        # só e ele lembrou-se do número dito antes). Mandar o histórico todo é
        # pagar duas vezes — e cresce a cada turno. Por omissão vai só o system
        # prompt e a última mensagem do utilizador.
        if not self.send_history:
            system = [m for m in msgs if m["role"] == "system"][:1]
            user = [m for m in msgs if m["role"] == "user"][-1:]
            msgs = system + user

        if msgs and msgs[0]["role"] == "system":
            msgs[0] = {
                "role": "system",
                "content": msgs[0]["content"].rstrip() + "\n\n" + self.voice_prompt,
            }
        else:
            msgs.insert(0, {"role": "system", "content": self.voice_prompt})
        return msgs

    # ---------------------------------------------------------------- streaming
    def reset_session(self) -> None:
        """Forca sessao nova no proximo turno (usado quando a conversa expira)."""
        self._session_epoch += 1
        self._last_turn_at = 0.0
        logger.bind(tag=TAG).info(f"sessao reiniciada pelo TTL da conversa (epoch {self._session_epoch})")

    def response(self, session_id, dialogue, **kwargs) -> Generator[str, None, None]:
        body = {
            "model": self.model_name,
            "messages": self._prepare(dialogue),
            "stream": True,
            "max_tokens": int(kwargs.get("max_tokens") or self.max_tokens),
        }
        if self.temperature is not None:
            body["temperature"] = float(self.temperature)

        # Visivel no log: quantas mensagens e quantos caracteres vao por turno.
        # Sem isto o custo escondido do historico nao se ve.
        chars = sum(len(m.get("content") or "") for m in body["messages"])
        logger.bind(tag=TAG).info(
            f"payload: {len(body['messages'])} msgs, {chars} chars "
            f"(histórico {'ON' if self.send_history else 'OFF'})"
        )

        extra_headers = {}
        if self.fixed_session:
            now = time.time()
            if self._last_turn_at and now - self._last_turn_at > self.session_ttl:
                self._session_epoch += 1
                logger.bind(tag=TAG).info(
                    f"sessão rodada após {int(now - self._last_turn_at)}s de pausa"
                )
            self._last_turn_at = now
            sid = f"{self.session_key}-{self._session_epoch}"
        else:
            sid = session_id
        if sid:
            extra_headers["X-Hermes-Session-Id"] = str(sid)

        stream = self.client.chat.completions.create(
            **body, extra_headers=extra_headers or None
        )
        try:
            for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                delta = choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield content
        finally:
            stream.close()

    def response_with_functions(
        self, session_id, dialogue, functions=None, **kwargs
    ) -> Generator[tuple, None, None]:
        """Streaming com tool calling.

        `functions` chega já no formato OpenAI (`[{"type":"function",...}]`). O
        servidor executa a ferramenta no device (MCP) e volta a chamar o modelo
        com o resultado. Sem isto, ferramentas como `self.set_dormant` nunca são
        chamadas — a resposta limitava-se a texto.
        """
        body = {
            "model": self.model_name,
            "messages": self._prepare(dialogue),
            "stream": True,
            "max_tokens": int(kwargs.get("max_tokens") or self.max_tokens),
        }
        if self.temperature is not None:
            body["temperature"] = float(self.temperature)
        if functions:
            body["tools"] = functions
            body["tool_choice"] = "auto"

        extra_headers = {}
        if self.fixed_session:
            now = time.time()
            if self._last_turn_at and now - self._last_turn_at > self.session_ttl:
                self._session_epoch += 1
                logger.bind(tag=TAG).info(
                    f"sessão rodada após {int(now - self._last_turn_at)}s de pausa"
                )
            self._last_turn_at = now
            sid = f"{self.session_key}-{self._session_epoch}"
        else:
            sid = session_id
        if sid:
            extra_headers["X-Hermes-Session-Id"] = str(sid)

        stream = self.client.chat.completions.create(
            **body, extra_headers=extra_headers or None
        )
        try:
            for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                delta = choices[0].delta
                content = getattr(delta, "content", None)
                tool_calls = getattr(delta, "tool_calls", None)
                if content or tool_calls:
                    yield content, tool_calls
        finally:
            stream.close()
