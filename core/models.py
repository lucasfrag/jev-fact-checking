"""Backends de inferência. Recebem uma lista de conversas (mensagens no formato chat) e devolvem uma
lista de textos (None = falhou; o runner tenta de novo na próxima execução).

  - "hf":     o modelo do Hugging Face direto com `transformers` (generate em lote, padding à esquerda).
  - "openai": ChatGPT pela API da OpenAI (precisa de OPENAI_API_KEY e do pacote `openai`).
  - "laya":   Laya (open-source, local; pacote `laya`), mesma interface do Jev.
  - "jev":    Jev pela API do TypeSafe (precisa de TYPESAFE_API_KEY); resposta estruturada, sem texto.
  - "mock":   rótulo aleatório, para testar o pipeline sem modelo.
"""
from __future__ import annotations

import random
import re
from typing import List, Optional


def merge_system(messages: List[dict]) -> List[dict]:
    """Para templates sem papel 'system': junta o system no início da 1ª mensagem do usuário."""
    if not messages or messages[0]["role"] != "system":
        return messages
    sys_msg, rest = messages[0]["content"], [dict(m) for m in messages[1:]]
    rest[0]["content"] = f"{sys_msg}\n\n{rest[0]['content']}"
    return rest


def add_empty_think(text: str) -> str:
    """Modelos de raciocínio (DeepSeek-R1 distill): fecha um bloco <think> vazio no fim do prompt para o
    modelo responder direto. Funciona com templates que já abrem o <think> e com os que não abrem."""
    if text.rstrip().endswith("<think>"):
        return text.rstrip() + "\n\n</think>\n\n"
    return text + "<think>\n\n</think>\n\n"


class HFBackend:
    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 512, seed: int = 0,
                 batch_size: int = 8, dtype: str = "bfloat16", quantization: Optional[str] = None,
                 device_map: str = "auto", attn_implementation: Optional[str] = None,
                 chat_template_kwargs: Optional[dict] = None, merge_system: bool = False,
                 empty_think: bool = False, trust_remote_code: bool = False):
        if model.startswith("TODO"):
            raise ValueError(f"defina o checkpoint do modelo em MODELS (main.py); está '{model}'")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        set_seed(seed)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
        self.tok.padding_side = "left"                  # geração em lote precisa de padding à esquerda
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        kw = dict(dtype=getattr(torch, dtype), device_map=device_map, trust_remote_code=trust_remote_code)
        if attn_implementation:
            kw["attn_implementation"] = attn_implementation
        if quantization:                                 # "4bit" | "8bit" (bitsandbytes), se faltar memória
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=getattr(torch, dtype))
                if quantization == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model, **kw)
        except ValueError as err:                        # multimodais (Gemma) -> classe image-text-to-text
            from transformers import AutoModelForImageTextToText
            try:
                self.model = AutoModelForImageTextToText.from_pretrained(model, **kw)
            except ValueError:
                raise err from None                      # não era multimodal: mostra o erro original
        self.model.eval()
        self._report_devices()

        self.batch_size, self.max_tokens = batch_size, max_tokens
        self.gen_kw = dict(max_new_tokens=max_tokens, pad_token_id=self.tok.pad_token_id)
        if temperature > 0:
            self.gen_kw.update(do_sample=True, temperature=temperature)
        else:                                            # guloso; anula sampling do generation_config (Qwen3)
            self.gen_kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        self.ctk, self.merge, self.empty_think = chat_template_kwargs or {}, merge_system, empty_think

    def _report_devices(self) -> None:
        """Mostra em qual GPU o modelo está (com CUDA_VISIBLE_DEVICES=2, a placa 2 aparece como cuda:0)
        e avisa se o device_map='auto' jogou camadas para CPU/disco (não coube na GPU -> muito lento)."""
        import os
        torch = self.torch
        if torch.cuda.is_available():
            gpus = [f"cuda:{i} = {torch.cuda.get_device_name(i)} "
                    f"({torch.cuda.get_device_properties(i).total_memory / 2**30:.0f} GB)"
                    for i in range(torch.cuda.device_count())]
            print(f"  GPUs visíveis (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'todas')}): "
                  + "; ".join(gpus), flush=True)
        else:
            print("  aviso: nenhuma GPU visível; rodando na CPU", flush=True)
        dm = getattr(self.model, "hf_device_map", None) or {}
        off = sorted({str(v) for v in dm.values() if str(v) in ("cpu", "disk")})
        if off and torch.cuda.is_available():
            print(f"  AVISO: o modelo não coube na GPU; {sum(str(v) in off for v in dm.values())} módulo(s) "
                  f"foram para {'/'.join(off)} e a geração vai ficar MUITO lenta. Use quantization='8bit' "
                  f"ou '4bit' em MODELS.", flush=True)

    def render(self, messages: List[dict]) -> str:
        msgs = merge_system(messages) if self.merge else messages
        try:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.ctk)
        except Exception:            # ex.: template que rejeita o papel system
            text = self.tok.apply_chat_template(merge_system(messages), tokenize=False,
                                                add_generation_prompt=True, **self.ctk)
        return add_empty_think(text) if self.empty_think else text

    def _generate(self, prompts: List[str]) -> List[str]:
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        with self.torch.inference_mode():
            out = self.model.generate(**enc, **self.gen_kw)
        new = out[:, enc["input_ids"].shape[1]:]
        return self.tok.batch_decode(new, skip_special_tokens=True)

    def generate(self, batch: List[List[dict]]) -> List[Optional[str]]:
        prompts = [self.render(m) for m in batch]
        # ordena por tamanho para lotes com pouco padding; devolve na ordem original
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        outs: List[Optional[str]] = [None] * len(prompts)
        i, bs = 0, self.batch_size
        while i < len(order):
            idx = order[i:i + bs]
            try:
                for j, text in zip(idx, self._generate([prompts[j] for j in idx])):
                    outs[j] = text
                i += len(idx)
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                if bs == 1:                              # nem sozinho cabe: marca como falha e segue
                    print("    aviso: OOM com batch 1; exemplo pulado", flush=True)
                    i += 1
                else:
                    bs = max(1, bs // 2)
                    print(f"    aviso: OOM; batch_size reduzido para {bs}", flush=True)
        return outs


class OpenAIBackend:
    """ChatGPT via API da OpenAI (Chat Completions), com requisições em paralelo e novas tentativas.

    A chave vem da variável de ambiente `api_key_env` (padrão OPENAI_API_KEY); nunca fica no código.
    Parâmetros que o modelo não aceitar (ex.: `temperature` em modelos de raciocínio) são removidos
    automaticamente na 1ª recusa, com aviso, e a requisição é refeita sem eles."""

    # Podem ser removidos se o modelo recusar (não mudam o experimento de forma relevante).
    # `reasoning_effort` NÃO: removê-lo faria o modelo raciocinar no nível padrão sem ninguém perceber.
    OPTIONAL = ("temperature", "seed")

    def __init__(self, model: str, api_key_env: str = "OPENAI_API_KEY", base_url: Optional[str] = None,
                 temperature: float = 0.0, max_tokens: int = 512, seed: Optional[int] = 0,
                 reasoning_effort: Optional[str] = None, concurrency: int = 8, retries: int = 6,
                 timeout: float = 120, merge_system: bool = False):
        import os
        import threading
        from openai import OpenAI
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"defina a variável de ambiente {api_key_env} com a chave da API")
        self.client = OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=0)
        self.model, self.concurrency, self.retries, self.merge = model, concurrency, retries, merge_system
        self.params = {"max_completion_tokens": max_tokens}
        for k, v in (("temperature", temperature), ("seed", seed), ("reasoning_effort", reasoning_effort)):
            if v is not None:
                self.params[k] = v
        self.usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self.lock = threading.Lock()
        self.dropped: set = set()

    def _drop_unsupported(self, err: Exception) -> bool:
        """True se o erro fala de um parâmetro opcional: remove-o (uma vez só) e a chamada é refeita.
        Com requisições em paralelo, várias recebem o mesmo erro antes da remoção -> `dropped`."""
        msg = str(err).lower()
        for k in self.OPTIONAL:
            if k in msg and (k in self.params or k in self.dropped):
                with self.lock:
                    if self.params.pop(k, None) is not None:
                        self.dropped.add(k)
                        print(f"    aviso: o modelo não aceita '{k}'; seguindo sem ele", flush=True)
                return True
        return False

    def _one(self, messages: List[dict]) -> Optional[str]:
        import time
        import openai
        msgs = merge_system(messages) if self.merge else messages
        attempt = 0
        while attempt < self.retries:
            try:
                r = self.client.chat.completions.create(model=self.model, messages=msgs, **dict(self.params))
                with self.lock:
                    self.usage["requests"] += 1
                    if r.usage:
                        self.usage["prompt_tokens"] += r.usage.prompt_tokens or 0
                        self.usage["completion_tokens"] += r.usage.completion_tokens or 0
                return r.choices[0].message.content or ""
            except openai.BadRequestError as e:
                if "reasoning_effort" in self.params and re.search(r"reasoning[._]effort", str(e), re.I):
                    raise RuntimeError(
                        f"o modelo '{self.model}' não aceita reasoning_effort="
                        f"'{self.params['reasoning_effort']}'. Ajuste em MODELS (main.py); "
                        f"'none' só existe no gpt-6-luna e no gpt-6.1-terra. Erro da API: {str(e)[:200]}") from None
                if self._drop_unsupported(e):
                    continue                             # refaz sem o parâmetro (não conta tentativa)
                print(f"    erro 400 da API (exemplo pulado): {str(e)[:200]}", flush=True)
                return None
            except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError):
                raise                                    # chave/modelo errados: não adianta insistir
            except Exception as e:                       # rate limit, timeout, 5xx, rede
                attempt += 1
                wait = min(60, 2 ** attempt)
                print(f"    erro na API ({type(e).__name__}); nova tentativa em {wait}s", flush=True)
                time.sleep(wait)
        return None

    def generate(self, batch: List[List[dict]]) -> List[Optional[str]]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(self._one, batch))


class JevBackend:
    """Jev (TypeSafe, modelo "System One") pela API: https://docs.typesafe.ai

    O Jev não gera texto: responde perguntas tipadas. Cada claim vira UMA pergunta Choice com
    `criteria` = {rótulo: definição oficial} e `state` = claim + evidência (Benchmark.build_structured).
    A resposta traz o rótulo escolhido, a probabilidade de cada rótulo e a confiança.
    Chave na variável de ambiente `api_key_env` (padrão TYPESAFE_API_KEY). Usa só a biblioteca padrão."""

    structured = True
    URL = "https://api.typesafe.ai/v1/systemone"

    def __init__(self, model: str = "jev-1.14.0", api_key_env: str = "TYPESAFE_API_KEY",
                 base_url: Optional[str] = None, concurrency: int = 8, retries: int = 8,
                 timeout: float = 120):
        import os
        import threading
        self.key = os.environ.get(api_key_env)
        if not self.key:
            raise RuntimeError(f"defina a variável de ambiente {api_key_env} com a chave da API do TypeSafe")
        self.model, self.url = model, base_url or self.URL
        self.concurrency, self.retries, self.timeout = concurrency, retries, timeout
        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0}
        self.lock = threading.Lock()

    def _post(self, body: dict) -> Optional[dict]:
        import json
        import time
        import urllib.error
        import urllib.request
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        for attempt in range(1, self.retries + 1):
            req = urllib.request.Request(self.url, data=data, method="POST", headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                if e.code in (401, 403):
                    raise RuntimeError(f"Jev: chave inválida ou sem acesso ({e.code}): {detail}") from None
                if e.code == 422:                        # pergunta malformada: erro sistemático, para tudo
                    raise RuntimeError(f"Jev: requisição inválida (422): {detail}") from None
                if e.code in (400, 413):                 # ex.: max_tokens_exceeded -> pula só este claim
                    print(f"    erro {e.code} do Jev (exemplo pulado): {detail}", flush=True)
                    return None
                wait = float(e.headers.get("retry-after") or min(60, 2 ** attempt))
                print(f"    Jev {e.code}; nova tentativa em {wait:.0f}s", flush=True)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                wait = min(60, 2 ** attempt)
                print(f"    erro de rede com o Jev ({type(e).__name__}); nova tentativa em {wait}s", flush=True)
            time.sleep(wait)
        return None

    def _one(self, request: dict) -> Optional[dict]:
        body = {"model": self.model, "state": request["state"],
                "questions": {"verdict": {"type": "choice", "instructions": request["instructions"],
                                          "criteria": request["criteria"]}}}
        resp = self._post(body)
        if resp is None:
            return None
        ans = resp["answers"]["verdict"]
        with self.lock:
            self.usage["requests"] += 1
            for k in ("input_tokens", "output_tokens"):
                self.usage[k] += (resp.get("usage") or {}).get(k, 0)
        return {"choice": ans["choice"], "probabilities": ans.get("probabilities"),
                "confidence": ans.get("confidence"), "model": resp.get("model")}

    def generate_structured(self, requests: List[dict]) -> List[Optional[dict]]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(self._one, requests))


class LayaBackend:
    """Laya (Convai Innovations, open-source "System One"): https://huggingface.co/convaiinnovations/laya

    Mesma interface do Jev (pergunta Choice com {rótulo: definição}), mas roda localmente: um encoder (ModernBERT /
    mmBERT) que responde num único forward pass, sem gerar texto. Precisa do pacote `laya` (pip install laya).
    - checkpoint "english": ModernBERT-large, contexto de 512 tokens (claim + evidência + pergunta). Corta evidência
      longa: o metrics.json conta os casos em api_usage.truncated.
    - checkpoint "multilingual": mmBERT-base, lê até 8.192 tokens com max_len=8192 (nada é cortado nos nossos datasets).
    - revisão fixada (LAYA_REVISION=reviewed = os commits revisados pelos autores), para reprodutibilidade."""

    structured = True

    def __init__(self, checkpoint: str = "english", max_len: Optional[int] = None, device: Optional[str] = None,
                 batch_size: int = 8, revision: str = "reviewed"):
        import os
        import threading
        os.environ.setdefault("LAYA_REVISION", revision)
        from laya import Router
        self.router = Router(device=device)
        self.checkpoint, self.max_len, self.batch_size = checkpoint, max_len, batch_size
        self.usage = {"requests": 0, "input_tokens": 0, "truncated": 0, "state_tokens_dropped": 0}
        self.lock = threading.Lock()
        print(f"  Laya: checkpoint={checkpoint} max_len={max_len or 'padrão'} device={device or 'auto'} "
              f"revisão={os.environ['LAYA_REVISION']}", flush=True)

    def generate_structured(self, requests: List[dict]) -> List[Optional[dict]]:
        reqs = [{"state": r["state"], "model": self.checkpoint, "max_len": self.max_len,
                 "questions": {"verdict": {"type": "choice", "instructions": r["instructions"],
                                           "criteria": r["criteria"]}}}
                for r in requests]
        outs = self.router.predict_batch(reqs, batch_size=self.batch_size, sort_by_length=True)
        results: List[Optional[dict]] = []
        for out in outs:
            ans = (out.get("answers") or {}).get("verdict")
            if not ans:
                results.append(None)
                continue
            u = out.get("usage") or {}
            with self.lock:
                self.usage["requests"] += 1
                self.usage["input_tokens"] += u.get("input_tokens", 0)
                self.usage["truncated"] += int(bool(u.get("truncated")))
                self.usage["state_tokens_dropped"] += u.get("state_tokens_dropped", 0)
            results.append({"choice": ans["choice"], "probabilities": ans.get("probabilities"),
                            "confidence": ans.get("confidence"),
                            "model": f"laya-{(out.get('routing') or {}).get('model', self.checkpoint)}",
                            "extra": {"truncated": bool(u.get("truncated")),
                                      "state_tokens_dropped": u.get("state_tokens_dropped", 0)}})
        return results


class MockBackend:
    def __init__(self, seed: int = 0, **_):
        self.rng = random.Random(seed)

    def generate(self, batch: List[List[dict]]) -> List[Optional[str]]:
        outs = []
        for msgs in batch:
            m = re.search(r"one of: (.+?)>|exactly as above: (.+)$", msgs[-1]["content"], re.M)
            opts = (m.group(1) or m.group(2)).split(" | ")
            outs.append(f"Justification: mock.\nVerdict: {self.rng.choice(opts)}")
        return outs


BACKENDS = {"hf": HFBackend, "openai": OpenAIBackend, "jev": JevBackend, "laya": LayaBackend,
            "mock": MockBackend}


def load_backend(cfg: dict):
    cfg = dict(cfg)
    backend = cfg.pop("backend")
    if backend not in BACKENDS:
        raise ValueError(f"backend '{backend}' desconhecido (opções: {list(BACKENDS)})")
    return BACKENDS[backend](**cfg)
