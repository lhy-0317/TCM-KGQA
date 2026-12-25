"""LLM inference abstraction supporting Qwen3.5 local (4-bit), OpenAI/DashScope API, and deterministic mock."""

from __future__ import annotations

import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterator

import httpx

from src.config import LLMConfig

_THINK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL)


@dataclass
class LLMResponse:
    """Unified response container returned by all LLM backends."""

    text: str
    thinking: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    model_name: str = ""


def split_thinking_trace(raw_text: str) -> tuple[str, str]:
    """Extract `<think>...</think>` reasoning blocks and return `(clean_answer, thinking)`."""
    if not raw_text:
        return "", ""
    matches = _THINK_RE.findall(raw_text)
    thinking = "\n".join(m.strip() for m in matches if m.strip()).strip()
    clean = _THINK_RE.sub("", raw_text).strip()
    # Handle truncated unclosed <think> tag if generation stopped early
    if "<think>" in clean and "</think>" not in clean:
        head, tail = clean.split("<think>", 1)
        clean = head.strip()
        thinking = (thinking + "\n" + tail.strip()).strip()
    return clean, thinking


class BaseLLM(ABC):
    """Abstract base class for chat-completion LLMs."""

    model_name: str = "base"

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> LLMResponse:
        """Generate a complete response for chat messages."""

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> Iterator[str]:
        """Stream partial text tokens; defaults to yielding full generation."""
        yield self.generate(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
        ).text


class QwenLocalLLM(BaseLLM):
    """Local HuggingFace / ModelScope Qwen3.5 & Qwen3 inference with 6GB-VRAM 4-bit support."""

    def __init__(
        self,
        model_name: str,
        fallback_model_name: str | None = None,
        load_in_4bit: bool = True,
        default_max_new_tokens: int = 1024,
        default_temperature: float = 0.3,
        default_top_p: float = 0.9,
        default_enable_thinking: bool = False,
        lora_path: str | None = None,
    ) -> None:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.default_max_new_tokens = default_max_new_tokens
        self.default_temperature = default_temperature
        self.default_top_p = default_top_p
        self.default_enable_thinking = default_enable_thinking

        quant_config = None
        if load_in_4bit and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig

                compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                quant_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=True,
                )
            except Exception:
                quant_config = None

        candidates = [model_name] + ([fallback_model_name] if fallback_model_name else [])
        last_error: Exception | None = None

        if torch.cuda.is_available():
            device_map: Any = {"": 0} if torch.cuda.device_count() == 1 else "auto"
        else:
            device_map = "cpu"

        self.tokenizer = None
        self.model = None
        for candidate in candidates:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(candidate, trust_remote_code=True)
                load_kwargs: dict[str, Any] = {
                    "device_map": device_map,
                    "trust_remote_code": True,
                }
                if quant_config is not None:
                    load_kwargs["quantization_config"] = quant_config
                else:
                    load_kwargs["torch_dtype"] = (
                        torch.float16 if torch.cuda.is_available() else torch.float32
                    )

                try:
                    self.model = AutoModelForCausalLM.from_pretrained(candidate, **load_kwargs)
                except Exception:
                    # Qwen3.5 unified vision-language hybrids may require AutoModelForMultimodalLM / ImageTextToText
                    cls_name = getattr(transformers, "AutoModelForMultimodalLM", None) or getattr(
                        transformers, "AutoModelForImageTextToText", None
                    )
                    if cls_name is None:
                        raise
                    self.model = cls_name.from_pretrained(candidate, **load_kwargs)

                if lora_path:
                    from peft import PeftModel  # type: ignore

                    self.model = PeftModel.from_pretrained(self.model, lora_path)

                self.model.eval()
                self.model_name = candidate
                break
            except Exception as exc:
                last_error = exc
                continue

        if self.model is None or self.tokenizer is None:
            raise RuntimeError(f"Failed to load local Qwen model {candidates}: {last_error}")

    def _format_prompt(self, messages: list[dict[str, str]], enable_thinking: bool) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> LLMResponse:
        import torch

        t0 = time.perf_counter()
        use_thinking = self.default_enable_thinking if enable_thinking is None else enable_thinking
        temp = self.default_temperature if temperature is None else temperature
        max_tok = max_new_tokens or self.default_max_new_tokens

        prompt_text = self._format_prompt(messages, use_thinking)
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tok,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temp > 0:
            gen_kwargs.update({"do_sample": True, "temperature": temp, "top_p": self.default_top_p})
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        new_ids = outputs[0][prompt_tokens:]
        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        clean_text, thinking = split_thinking_trace(raw_text)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return LLMResponse(
            text=clean_text,
            thinking=thinking,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": int(len(new_ids)),
                "total_tokens": prompt_tokens + int(len(new_ids)),
            },
            latency_ms=elapsed_ms,
            model_name=self.model_name,
        )

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> Iterator[str]:
        import torch
        from transformers import TextIteratorStreamer

        use_thinking = self.default_enable_thinking if enable_thinking is None else enable_thinking
        temp = self.default_temperature if temperature is None else temperature
        max_tok = max_new_tokens or self.default_max_new_tokens

        prompt_text = self._format_prompt(messages, use_thinking)
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

        gen_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": max_tok,
            "pad_token_id": self.tokenizer.eos_token_id,
            "streamer": streamer,
        }
        if temp > 0:
            gen_kwargs.update({"do_sample": True, "temperature": temp, "top_p": self.default_top_p})
        else:
            gen_kwargs["do_sample"] = False

        def _worker() -> None:
            with torch.no_grad():
                self.model.generate(**gen_kwargs)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        for chunk in streamer:
            if chunk:
                yield chunk
        thread.join(timeout=5.0)


class OpenAICompatibleLLM(BaseLLM):
    """OpenAI / Alibaba DashScope / SiliconFlow / vLLM HTTP API client."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_name: str = "qwen3.5-plus",
        default_max_new_tokens: int = 1024,
        default_temperature: float = 0.3,
        default_top_p: float = 0.9,
        default_enable_thinking: bool = False,
        timeout_seconds: float = 120.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when using the `openai` LLM backend.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.default_max_new_tokens = default_max_new_tokens
        self.default_temperature = default_temperature
        self.default_top_p = default_top_p
        self.default_enable_thinking = default_enable_thinking
        self.timeout_seconds = timeout_seconds

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        use_thinking = self.default_enable_thinking if enable_thinking is None else enable_thinking
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_new_tokens or self.default_max_new_tokens,
            "temperature": self.default_temperature if temperature is None else temperature,
            "top_p": self.default_top_p,
        }
        if "dashscope" in self.base_url:
            payload["enable_thinking"] = use_thinking

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]["message"]
        raw_content = str(choice.get("content") or "")
        reasoning = str(choice.get("reasoning_content") or "")
        clean_text, parsed_think = split_thinking_trace(raw_content)
        thinking = (reasoning + "\n" + parsed_think).strip()
        usage = data.get("usage", {})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return LLMResponse(
            text=clean_text,
            thinking=thinking,
            usage={
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            },
            latency_ms=elapsed_ms,
            model_name=self.model_name,
        )

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> Iterator[str]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_new_tokens or self.default_max_new_tokens,
            "temperature": self.default_temperature if temperature is None else temperature,
            "top_p": self.default_top_p,
            "stream": True,
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    try:
                        import json

                        delta = json.loads(body)["choices"][0].get("delta", {})
                        content = delta.get("content")
                        if content:
                            yield str(content)
                    except Exception:
                        continue


class MockGroundedLLM(BaseLLM):
    """Deterministic context-grounded LLM used for offline testing and ablation validation.

    Strict grounding property: it ONLY uses facts explicitly present inside the
    provided prompt context (`[Doc-*]`, `[KG-*]`, or contraindication alerts).
    If no relevant context is present, it cannot guess multi-hop facts, allowing
    realistic evaluation of retrieval improvements across iterations.
    """

    model_name = "mock-grounded-qwen3.5"

    _OOD_MARKERS = ("python", "冒泡排序", "股票", "比特币", "足球", "航天火箭", "玄虚草")
    _DOC_LINE_RE = re.compile(r"\[(Doc-\d+|KG-\d+)\]\s*(.+)")
    _OPTION_RE = re.compile(r"([A-D])[.、:：\s]+([^\n]+)")

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        full_prompt = "\n".join(m.get("content", "") for m in messages)
        user_msg = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")

        # Extract query line if structured prompt is passed
        q_match = re.search(r"用户问题[:：]\s*(.+)", user_msg)
        query = q_match.group(1).strip() if q_match else user_msg.strip()
        q_lower = query.lower()

        # Check evidence lines in prompt
        evidence_lines = self._DOC_LINE_RE.findall(full_prompt)
        has_alert = "配伍禁忌告警" in full_prompt or "十八反" in full_prompt or "十九畏" in full_prompt
        thinking = ""

        # OOD or zero-evidence refusal check
        is_ood = any(marker in q_lower for marker in self._OOD_MARKERS)
        if is_ood or ("未检索到" in full_prompt and not evidence_lines):
            answer = (
                "抱歉，依据当前中医中药知识库与检索上下文，未能检索到可靠依据，"
                "且该问题可能超出中医中药专业问答范围，因此无法给出确定性结论。"
            )
            return LLMResponse(
                text=answer,
                thinking="未检测到有效中医知识库依据，触发保守拒识。" if enable_thinking else "",
                usage={"prompt_tokens": len(full_prompt), "completion_tokens": len(answer), "total_tokens": len(full_prompt) + len(answer)},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                model_name=self.model_name,
            )

        if not evidence_lines:
            # No-RAG mode: only limited parametric stub, prone to missing specific details
            answer = (
                f"关于“{query[:40]}”，在未连接外部中医典籍与知识图谱的情况下，"
                "建议结合具体证候辨证论治，并在执业中医师指导下用药。"
            )
            return LLMResponse(
                text=answer,
                thinking="无外部检索上下文可用。" if enable_thinking else "",
                usage={"prompt_tokens": len(full_prompt), "completion_tokens": len(answer), "total_tokens": len(full_prompt) + len(answer)},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                model_name=self.model_name,
            )

        # Score evidence lines against query tokens (bigrams + single chars)
        q_chars = {c for c in query if "\u4e00" <= c <= "\u9fff"}
        q_bigrams = {query[i : i + 2] for i in range(max(0, len(query) - 1))}

        scored: list[tuple[float, str, str]] = []
        for ref_id, content in evidence_lines:
            overlap_bi = sum(1 for bg in q_bigrams if bg in content)
            overlap_ch = sum(1 for ch in q_chars if ch in content)
            bonus = 3.0 if ("禁忌" in query and ("十八反" in content or "十九畏" in content or "禁忌" in content)) else 0.0
            scored.append((overlap_bi * 2.5 + overlap_ch * 0.2 + bonus, ref_id, content))
        scored.sort(key=lambda x: x[0], reverse=True)

        top_evidence = scored[:4]
        evidence_blob = "\n".join(content for _, _, content in scored)

        # Handle MCQ if options A-D are present in query
        options = self._OPTION_RE.findall(query)
        mcq_choice_line = ""
        if len(options) >= 2:
            best_opt = options[0][0]
            best_opt_score = -1.0
            for opt_letter, opt_text in options:
                clean_opt = re.sub(r"[，。、；\s]+", "", opt_text)
                score = 0.0
                for _, _, ctx in top_evidence:
                    if clean_opt and clean_opt in ctx:
                        score += 5.0
                    for i in range(max(0, len(clean_opt) - 1)):
                        if clean_opt[i : i + 2] in ctx:
                            score += 1.0
                if score > best_opt_score:
                    best_opt_score = score
                    best_opt = opt_letter
            mcq_choice_line = f"答案：{best_opt}。"

        summary_parts: list[str] = []
        if has_alert:
            alert_lines = [
                f"{content} [{ref_id}]"
                for _, ref_id, content in scored
                if "十八反" in content or "十九畏" in content or "禁用" in content or "禁忌" in content
            ]
            if alert_lines:
                summary_parts.append("【配伍与禁忌校验】存在明确的配伍禁忌风险：" + "；".join(alert_lines[:2]))

        for _, ref_id, content in top_evidence:
            snippet = content.replace("\n", " ")[:180]
            summary_parts.append(f"- {snippet} [{ref_id}]")

        body = "\n".join(summary_parts)
        if mcq_choice_line:
            answer = f"{mcq_choice_line}\n\n【辨证与文献依据】\n{body}\n\n【安全提示】本回答仅供参考，具体临床用药请遵执业中医师辨证处方。"
        else:
            answer = f"【辨证与方药解析】\n{body}\n\n【安全提示】本回答基于中医典籍与知识图谱整理，具体用药请遵执业中医师指导。"

        if enable_thinking:
            thinking = f"已检索到 {len(evidence_lines)} 条上下文证据，优先匹配高相关条目 {', '.join(r for _, r, _ in top_evidence)}。"

        return LLMResponse(
            text=answer,
            thinking=thinking,
            usage={
                "prompt_tokens": len(full_prompt),
                "completion_tokens": len(answer),
                "total_tokens": len(full_prompt) + len(answer),
            },
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            model_name=self.model_name,
        )


def create_llm(config: LLMConfig, lora_path: str | None = None) -> BaseLLM:
    """Factory creating the configured LLM backend."""
    backend = config.backend.lower().strip()
    if backend == "mock":
        return MockGroundedLLM()
    if backend == "openai":
        return OpenAICompatibleLLM(
            api_key=config.api_key,
            base_url=config.api_base_url,
            model_name=config.api_model_name,
            default_max_new_tokens=config.max_new_tokens,
            default_temperature=config.temperature,
            default_top_p=config.top_p,
            default_enable_thinking=config.enable_thinking,
            timeout_seconds=config.timeout_seconds,
        )
    if backend == "local":
        return QwenLocalLLM(
            model_name=config.model_name,
            fallback_model_name=config.fallback_model_name,
            load_in_4bit=config.load_in_4bit,
            default_max_new_tokens=config.max_new_tokens,
            default_temperature=config.temperature,
            default_top_p=config.top_p,
            default_enable_thinking=config.enable_thinking,
            lora_path=lora_path,
        )
    raise ValueError(f"Unsupported LLM backend: {config.backend}")
