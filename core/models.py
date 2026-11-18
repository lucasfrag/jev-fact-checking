"""Backends de inferência. Recebem uma lista de conversas (mensagens no formato chat) e devolvem uma
lista de textos (None = falhou; o runner tenta de novo na próxima execução).

  - "hf":   o modelo do Hugging Face direto com `transformers` (generate em lote, padding à esquerda).
  - "mock": rótulo aleatório, para testar o pipeline sem modelo.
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
        except ValueError:                               # multimodais (Gemma) -> classe image-text-to-text
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(model, **kw)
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


BACKENDS = {"hf": HFBackend, "mock": MockBackend}


def load_backend(cfg: dict):
    cfg = dict(cfg)
    backend = cfg.pop("backend")
    if backend not in BACKENDS:
        raise ValueError(f"backend '{backend}' desconhecido (opções: {list(BACKENDS)})")
    return BACKENDS[backend](**cfg)
