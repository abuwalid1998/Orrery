"""LLM fine-tuning, evaluation and serving adapter (Hugging Face transformers + PEFT).

Runs only inside execution-plane processes (training worker, evaluation worker, serving runtime).

Training data — one row per example, any of these column layouts:
    prompt / completion        (also prompt/response, question/answer, input/output)
    instruction [/ input] / output
    messages                   chat turns: [{"role": "user"|"assistant"|"system", "content": "..."}] (list or JSON)
    text                       raw text (continued pre-training; loss on every token)

Methods:
    lora   small trainable adapters on a frozen base (default; CPU, Apple Silicon or GPU)
    qlora  4-bit quantised base + adapters (NVIDIA GPU with bitsandbytes) — falls back to lora elsewhere
    full   every weight is trained (most memory)

The package contains a ready-to-serve model directory (adapters merged by default), the tokenizer, the prompt
format and generation defaults. The serving runtime exposes it through an OpenAI-compatible API.
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd

PAIR_COLUMNS = [("prompt", "completion"), ("prompt", "response"), ("question", "answer"), ("input", "output"),
                ("instruction", "output"), ("instruction", "response")]
PLAIN_TEMPLATE = "{system}### Instruction:\n{prompt}\n\n### Response:\n"
DEFAULTS = {"base_model": "Qwen/Qwen2.5-0.5B-Instruct", "method": "lora", "epochs": 3, "learning_rate": 2e-4,
            "batch_size": 4, "gradient_accumulation": 1, "max_seq_len": 512, "lora_r": 16, "lora_alpha": 32,
            "lora_dropout": 0.05, "target_modules": "auto", "train_on_completion_only": True, "merge_adapter": True,
            "max_new_tokens": 256, "system_prompt": ""}


def _quiet() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------------------------------ data → examples


def _messages(v: Any) -> list[dict[str, str]]:
    if isinstance(v, str):
        v = json.loads(v)
    return [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in list(v)]


def detect_format(columns: list[str]) -> tuple[str, dict[str, str]]:
    lower = {c.lower(): c for c in columns}
    for key in ("messages", "conversations"):
        if key in lower:
            return "messages", {"messages": lower[key]}
    if "instruction" in lower and "output" in lower:
        return "instruction", {"instruction": lower["instruction"], "output": lower["output"],
                               **({"input": lower["input"]} if "input" in lower else {})}
    for p, c in PAIR_COLUMNS:
        if p in lower and c in lower:
            return "pair", {"prompt": lower[p], "completion": lower[c]}
    if "text" in lower:
        return "text", {"text": lower["text"]}
    raise ValueError("training data needs columns prompt/completion (or prompt/response, question/answer, "
                     "input/output), instruction/[input]/output, messages, or text — found " + ", ".join(columns))


def to_examples(df: pd.DataFrame) -> tuple[str, list[dict[str, Any]]]:
    """Normalise rows into {"messages": [...], "completion": str} or {"text": str} examples."""
    fmt, cols = detect_format(list(df.columns))
    out: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        if fmt == "text":
            t = row.get(cols["text"])
            if isinstance(t, str) and t.strip():
                out.append({"text": t})
            continue
        if fmt == "messages":
            msgs = _messages(row[cols["messages"]])
            if not msgs or msgs[-1]["role"] != "assistant":
                continue
            out.append({"messages": msgs[:-1], "completion": msgs[-1]["content"]})
            continue
        if fmt == "instruction":
            prompt = str(row[cols["instruction"]])
            extra = row.get(cols.get("input", ""), None)
            if isinstance(extra, str) and extra.strip():
                prompt = f"{prompt}\n\n{extra}"
            completion = row[cols["output"]]
        else:
            prompt, completion = row[cols["prompt"]], row[cols["completion"]]
        if prompt is None or completion is None or (isinstance(prompt, float) and math.isnan(prompt)):
            continue
        out.append({"messages": [{"role": "user", "content": str(prompt)}], "completion": str(completion)})
    return fmt, out


class PromptFormatter:
    """Turns chat messages into model text — the tokenizer's chat template when it has one, a plain template if not.
    The same formatter is used for training and serving, so the deployed model sees exactly what it learnt from."""

    def __init__(self, tokenizer, system_prompt: str = "", mode: str | None = None):
        self.tok = tokenizer
        self.system_prompt = system_prompt or ""
        self.mode = mode or ("chat_template" if getattr(tokenizer, "chat_template", None) else "plain")

    def prompt(self, messages: list[dict[str, str]]) -> str:
        msgs = list(messages)
        if self.system_prompt and not any(m["role"] == "system" for m in msgs):
            msgs = [{"role": "system", "content": self.system_prompt}, *msgs]
        if self.mode == "chat_template":
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        system = "".join(f"{m['content']}\n\n" for m in msgs if m["role"] == "system")
        turns = [m for m in msgs if m["role"] != "system"]
        history = ""
        for m in turns[:-1]:
            history += f"### {'Instruction' if m['role'] == 'user' else 'Response'}:\n{m['content']}\n\n"
        last = turns[-1]["content"] if turns else ""
        return history + PLAIN_TEMPLATE.format(system=system, prompt=last)


def encode(example: dict[str, Any], fmt: PromptFormatter, max_len: int, completion_only: bool) -> dict[str, list[int]]:
    tok = fmt.tok
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    if "text" in example:
        ids = tok(example["text"], add_special_tokens=True)["input_ids"][: max_len - len(eos)] + eos
        return {"input_ids": ids, "labels": list(ids)}
    p = tok(fmt.prompt(example["messages"]), add_special_tokens=fmt.mode == "plain")["input_ids"]
    c = tok(example["completion"], add_special_tokens=False)["input_ids"] + eos
    if len(p) + len(c) > max_len:  # keep the end of the prompt and as much of the answer as fits
        keep_c = min(len(c), max(max_len // 2, max_len - len(p)))
        c = c[:keep_c]
        p = p[-(max_len - keep_c):] if max_len - keep_c > 0 else []
    ids = p + c
    labels = ([-100] * len(p) if completion_only else list(p)) + c
    return {"input_ids": ids, "labels": labels}


def collate(batch: list[dict[str, list[int]]], pad_id: int):
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


# ------------------------------------------------------------------------------------------ model loading


def device_info() -> dict[str, Any]:
    import torch

    if torch.cuda.is_available():
        bf16 = torch.cuda.is_bf16_supported()
        return {"device": "cuda", "dtype": torch.bfloat16 if bf16 else torch.float16,
                "name": torch.cuda.get_device_name(0)}
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return {"device": "mps", "dtype": torch.float32, "name": "Apple Silicon"}
    return {"device": "cpu", "dtype": torch.float32, "name": "CPU"}


def load_tokenizer(source: str, token: str | None = None):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(source, token=token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    return tok


def load_base(source: str, method: str, dev: dict[str, Any], token: str | None, log) -> tuple[Any, str]:
    from transformers import AutoModelForCausalLM

    if method == "qlora":
        import importlib.util

        if dev["device"] != "cuda" or importlib.util.find_spec("bitsandbytes") is None:
            log("QLoRA needs an NVIDIA GPU with bitsandbytes — falling back to LoRA on " + dev["name"])
            method = "lora"
        else:
            import torch
            from peft import prepare_model_for_kbit_training
            from transformers import BitsAndBytesConfig

            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16 if dev["dtype"] == torch.bfloat16 else torch.float16)
            model = AutoModelForCausalLM.from_pretrained(source, quantization_config=q, device_map={"": 0}, token=token)
            return prepare_model_for_kbit_training(model), method
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dev["dtype"], token=token)
    return model.to(dev["device"]), method


def _target_modules(spec: str) -> Any:
    spec = (spec or "auto").strip()
    if spec in ("auto", "all-linear"):
        return "all-linear"
    return [m.strip() for m in spec.split(",") if m.strip()]


# ------------------------------------------------------------------------------------------ training


def mean_loss(model, encoded: list[dict[str, list[int]]], pad_id: int, device: str, batch_size: int = 8) -> float | None:
    import torch

    if not encoded:
        return None
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(encoded), batch_size):
            b = {k: v.to(device) for k, v in collate(encoded[i:i + batch_size], pad_id).items()}
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
            labels = b["labels"][:, 1:]
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                                                     ignore_index=-100, reduction="sum")
            total += float(loss)
            count += int((labels != -100).sum())
    model.train()
    return total / count if count else None


def generate(model, tok, prompt_text: str, *, max_new_tokens: int = 128, temperature: float = 0.0, top_p: float = 1.0,
             stop: list[str] | None = None, device: str = "cpu", add_special_tokens: bool = False) -> dict[str, Any]:
    import torch

    enc = tok(prompt_text, return_tensors="pt", add_special_tokens=add_special_tokens)
    enc = {k: v.to(device) for k, v in enc.items()}
    kw: dict[str, Any] = {"max_new_tokens": int(max_new_tokens), "pad_token_id": tok.pad_token_id}
    if tok.eos_token_id is not None:
        kw["eos_token_id"] = tok.eos_token_id
    if temperature and temperature > 0:
        kw.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
    else:
        kw["do_sample"] = False
    with torch.no_grad():
        out = model.generate(**enc, **kw)
    new = out[0, enc["input_ids"].shape[1]:]
    text = tok.decode(new, skip_special_tokens=True)
    finish = "length" if len(new) >= int(max_new_tokens) else "stop"
    for s in stop or []:
        if s and s in text:
            text, finish = text.split(s, 1)[0], "stop"
    return {"text": text.strip(), "finish_reason": finish, "prompt_tokens": int(enc["input_ids"].shape[1]),
            "completion_tokens": int(len(new))}


def train_llm(spec: dict[str, Any], df: pd.DataFrame, out: Path, *, log_metric, emit, log=None) -> int:
    import sys

    log = log or (lambda m: print(m, flush=True))
    _quiet()
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers.optimization import get_linear_schedule_with_warmup
    except ImportError as e:
        print(f"ERROR: LLM fine-tuning needs `pip install 'orrery[llm]'` on this agent ({e})", file=sys.stderr)
        return 2
    from .package import runtime_environment, write_manifest

    t0 = time.time()
    p = {**DEFAULTS, **(spec.get("params") or {})}
    seed = int(spec.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        fmt_name, examples = to_examples(df)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if len(examples) < 2:
        print("ERROR: need at least 2 usable training examples", file=sys.stderr)
        return 2
    random.Random(seed).shuffle(examples)
    n_eval = max(1, int(len(examples) * float(spec.get("test_size", 0.2)))) if len(examples) >= 5 else 0
    eval_ex, train_ex = examples[:n_eval], examples[n_eval:]
    dev = device_info()
    log(f"data: {len(examples)} examples ({fmt_name} format) | train={len(train_ex)} eval={len(eval_ex)} | "
        f"device={dev['name']}")
    emit("progress", {"stage": "load_model", "pct": 5})
    base = str(p["base_model"])
    log(f"loading base model {base} …")
    try:
        tok = load_tokenizer(base, token)
        model, method = load_base(base, str(p["method"]), dev, token, log)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: could not load base model '{base}': {type(e).__name__}: {e}\n"
              "Check the model id, network access to huggingface.co (or a mirror via HF_ENDPOINT), and set HF_TOKEN "
              "on the agent for gated models.", file=sys.stderr)
        return 2
    fmt = PromptFormatter(tok, str(p.get("system_prompt") or ""))
    max_len = int(p["max_seq_len"])
    completion_only = bool(p["train_on_completion_only"]) and fmt_name != "text"
    train_enc = [encode(e, fmt, max_len, completion_only) for e in train_ex]
    eval_enc = [encode(e, fmt, max_len, completion_only) for e in eval_ex]
    train_enc = [e for e in train_enc if any(label != -100 for label in e["labels"])]

    if method in ("lora", "qlora"):
        cfg = LoraConfig(r=int(p["lora_r"]), lora_alpha=int(p["lora_alpha"]), lora_dropout=float(p["lora_dropout"]),
                         target_modules=_target_modules(str(p["target_modules"])), task_type="CAUSAL_LM", bias="none")
        model = get_peft_model(model, cfg)
    trainable = sum(x.numel() for x in model.parameters() if x.requires_grad)
    total = sum(x.numel() for x in model.parameters())
    log(f"method={method} | trainable parameters {trainable:,} of {total:,} ({100 * trainable / max(total, 1):.2f}%)")

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    baseline = mean_loss(model, eval_enc, pad_id, dev["device"])
    if baseline is not None:
        log_metric("eval_loss", baseline, 0)
        log(f"baseline eval loss {baseline:.4f} (perplexity {math.exp(min(baseline, 50)):.2f})")

    bs, accum, epochs = int(p["batch_size"]), int(p["gradient_accumulation"]), int(p["epochs"])
    steps_per_epoch = max(1, math.ceil(len(train_enc) / bs / accum))
    total_steps = steps_per_epoch * epochs
    opt = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad], lr=float(p["learning_rate"]),
                            weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.05 * total_steps)), total_steps)
    model.train()
    step, eval_loss = 0, baseline
    emit("progress", {"stage": "train", "pct": 10})
    for epoch in range(epochs):
        order = list(range(len(train_enc)))
        random.Random(seed + epoch).shuffle(order)
        running, micro = 0.0, 0
        for i in range(0, len(order), bs):
            batch = {k: v.to(dev["device"]) for k, v in collate([train_enc[j] for j in order[i:i + bs]], pad_id).items()}
            loss = model(**batch).loss / accum
            loss.backward()
            running += float(loss) * accum
            micro += 1
            if micro % accum == 0 or i + bs >= len(order):
                torch.nn.utils.clip_grad_norm_([x for x in model.parameters() if x.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                log_metric("train_loss", running / micro, step)
                log_metric("learning_rate", sched.get_last_lr()[0], step)
                if step % max(1, total_steps // 20) == 0:
                    log(f"epoch {epoch + 1}/{epochs} step {step}/{total_steps} loss {running / micro:.4f}")
                running, micro = 0.0, 0
        eval_loss = mean_loss(model, eval_enc, pad_id, dev["device"])
        if eval_loss is not None:
            log_metric("eval_loss", eval_loss, step)
            log(f"epoch {epoch + 1}: eval loss {eval_loss:.4f} (perplexity {math.exp(min(eval_loss, 50)):.2f})")
        emit("progress", {"stage": "train", "pct": 10 + int(70 * (epoch + 1) / epochs)})

    emit("progress", {"stage": "package", "pct": 85})
    model.eval()
    samples = []
    for e in eval_ex[:3]:
        if "messages" not in e:
            continue
        g = generate(model, tok, fmt.prompt(e["messages"]), max_new_tokens=min(64, int(p["max_new_tokens"])),
                     device=dev["device"], add_special_tokens=fmt.mode == "plain")
        samples.append({"prompt": e["messages"][-1]["content"], "reference": e["completion"], "generated": g["text"]})

    merged = method == "full" or (method == "lora" and bool(p["merge_adapter"]))
    manifest_model: dict[str, Any]
    if merged:
        final = model.merge_and_unload() if method == "lora" else model
        final.save_pretrained(out / "model")
        tok.save_pretrained(out / "model")
        manifest_model = {"model_dir": "model", "adapter": None}
    else:
        model.save_pretrained(out / "adapter")
        tok.save_pretrained(out / "adapter")
        manifest_model = {"model_dir": None, "adapter": "adapter"}
        log("saved adapters only (base model is loaded from its source when serving)")

    metrics = {}
    if eval_loss is not None:
        metrics = {"test_eval_loss": eval_loss, "test_perplexity": math.exp(min(eval_loss, 50))}
    if baseline is not None:
        metrics["test_baseline_perplexity"] = math.exp(min(baseline, 50))
    example_prompt = eval_ex[0]["messages"][-1]["content"] if eval_ex and "messages" in eval_ex[0] else "Hello"
    manifest = {
        "flavor": "transformers", "framework": "transformers", "task_type": "text_generation", "learning": "generative",
        "target": None, "classes": None, **manifest_model,
        "base_model": base, "method": method, "prompt_format": fmt.mode, "system_prompt": fmt.system_prompt,
        "data_format": fmt_name,
        "generation": {"max_new_tokens": int(p["max_new_tokens"]), "temperature": 0.7, "top_p": 0.95},
        "signature": {"inputs": [{"name": "prompt", "type": "string", "required": True},
                                 {"name": "system", "type": "string", "required": False},
                                 {"name": "max_new_tokens", "type": "integer", "required": False},
                                 {"name": "temperature", "type": "number", "required": False}],
                      "outputs": [{"name": "text", "type": "string"}, {"name": "finish_reason", "type": "string"},
                                  {"name": "prompt_tokens", "type": "integer"},
                                  {"name": "completion_tokens", "type": "integer"}]},
        "input_example": {"prompt": example_prompt, "max_new_tokens": 4},
        "metrics": metrics,
        "evaluation": {"metrics": {k.removeprefix("test_"): v for k, v in metrics.items()}, "samples": samples,
                       "definitions": LLM_DEFINITIONS},
        "training": {"template": "llm_finetune", "params": p, "seed": seed, "dataset_digest": spec.get("dataset_digest"),
                     "rows_train": len(train_ex), "rows_test": len(eval_ex), "steps": step, "device": dev["name"],
                     "trainable_parameters": trainable, "total_parameters": total,
                     "duration_s": round(time.time() - t0, 3)},
        "environment": runtime_environment(),
    }
    write_manifest(out, manifest)
    emit("result", {"metrics": metrics, "duration_s": manifest["training"]["duration_s"],
                    "environment": manifest["environment"], "samples": samples})
    log(f"training complete in {manifest['training']['duration_s']}s")
    return 0


LLM_DEFINITIONS = {
    "eval_loss": "Mean cross-entropy per answer token on held-out examples (lower is better).",
    "perplexity": "exp(eval_loss): how 'surprised' the model is by the reference answers (lower is better).",
    "baseline_perplexity": "Perplexity of the base model before fine-tuning, for comparison.",
    "exact_match": "Share of generated answers identical to the reference (after trimming, case-insensitive).",
    "token_f1": "Word-overlap F1 between generated and reference answers (0..1).",
}


# ------------------------------------------------------------------------------------------ serving / evaluation


class TransformersPredictor:
    """Loads a fine-tuned causal LM package and generates text. Thread-safe (one generation at a time)."""

    def __init__(self, model_dir: Path, manifest: dict[str, Any]):
        _quiet()
        from transformers import AutoModelForCausalLM

        self.model_dir = Path(model_dir)
        self.manifest = manifest
        self.task_type = "text_generation"
        self.classes = None
        self.feature_columns = [f["name"] for f in manifest.get("signature", {}).get("inputs", [])]
        self.dev = device_info()
        token = os.environ.get("HF_TOKEN")
        if manifest.get("model_dir"):
            src = self.model_dir / manifest["model_dir"]
            self.tok = load_tokenizer(str(src))
            self.model = AutoModelForCausalLM.from_pretrained(str(src), dtype=self.dev["dtype"]).to(self.dev["device"])
        else:
            from peft import PeftModel

            adapter = self.model_dir / manifest["adapter"]
            self.tok = load_tokenizer(str(adapter))
            base = AutoModelForCausalLM.from_pretrained(manifest["base_model"], dtype=self.dev["dtype"], token=token)
            self.model = PeftModel.from_pretrained(base.to(self.dev["device"]), str(adapter))
        self.model.eval()
        self.fmt = PromptFormatter(self.tok, manifest.get("system_prompt", ""), manifest.get("prompt_format"))
        self.gen = manifest.get("generation", {})
        self.lock = threading.Lock()

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int | None = None, temperature: float | None = None,
             top_p: float | None = None, stop: list[str] | None = None) -> dict[str, Any]:
        msgs = [{"role": m.get("role", "user"), "content": _content_text(m.get("content", ""))} for m in messages]
        prompt = self.fmt.prompt(msgs)
        with self.lock:
            return generate(self.model, self.tok, prompt,
                            max_new_tokens=max_tokens or self.gen.get("max_new_tokens", 256),
                            temperature=self.gen.get("temperature", 0.7) if temperature is None else temperature,
                            top_p=self.gen.get("top_p", 0.95) if top_p is None else top_p, stop=stop,
                            device=self.dev["device"], add_special_tokens=self.fmt.mode == "plain")

    def chat_stream(self, messages: list[dict[str, Any]], *, max_tokens: int | None = None, temperature: float | None = None,
                    top_p: float | None = None, stop: list[str] | None = None):
        """Yield text pieces as they are generated; the last item is a dict with finish_reason and token counts."""
        import torch
        from transformers import TextIteratorStreamer

        msgs = [{"role": m.get("role", "user"), "content": _content_text(m.get("content", ""))} for m in messages]
        prompt = self.fmt.prompt(msgs)
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=self.fmt.mode == "plain")
        enc = {k: v.to(self.dev["device"]) for k, v in enc.items()}
        limit = int(max_tokens or self.gen.get("max_new_tokens", 256))
        temp = self.gen.get("temperature", 0.7) if temperature is None else temperature
        kw: dict[str, Any] = {"max_new_tokens": limit, "pad_token_id": self.tok.pad_token_id}
        if self.tok.eos_token_id is not None:
            kw["eos_token_id"] = self.tok.eos_token_id
        if temp and temp > 0:
            kw.update(do_sample=True, temperature=float(temp), top_p=float(self.gen.get("top_p", 0.95) if top_p is None else top_p))
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        result: dict[str, Any] = {}

        def run():
            with self.lock, torch.no_grad():
                out = self.model.generate(**enc, **kw, streamer=streamer)
                result["new_tokens"] = int(out.shape[1] - enc["input_ids"].shape[1])

        th = threading.Thread(target=run, daemon=True)
        th.start()
        text = ""
        stopped = False
        for piece in streamer:
            if stopped or not piece:
                continue
            nxt = text + piece
            hit = next((s for s in (stop or []) if s and s in nxt), None)
            if hit:
                piece = nxt.split(hit, 1)[0][len(text):]
                stopped = True
            text += piece
            if piece:
                yield piece
        th.join()
        n = result.get("new_tokens", 0)
        yield {"finish_reason": "stop" if stopped or n < limit else "length", "prompt_tokens": int(enc["input_ids"].shape[1]),
               "completion_tokens": n}

    def predict(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in records:
            msgs = ([{"role": "system", "content": r["system"]}] if r.get("system") else []) + \
                   [{"role": "user", "content": str(r.get("prompt", ""))}]
            out.append(self.chat(msgs, max_tokens=r.get("max_new_tokens"), temperature=r.get("temperature")))
        return out

    def frame(self, records):
        return pd.DataFrame.from_records(records)

    def predict_raw(self, df):  # pragma: no cover - not used for generative models
        raise NotImplementedError("use predict() / chat() for text generation")


def _content_text(c: Any) -> str:
    if isinstance(c, list):  # OpenAI content parts
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return str(c)


def _f1(a: str, b: str) -> float:
    ta, tb = a.lower().split(), b.lower().split()
    if not ta or not tb:
        return float(ta == tb)
    common = sum(min(ta.count(w), tb.count(w)) for w in set(ta))
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def evaluate_llm(predictor: TransformersPredictor, df: pd.DataFrame, max_generate: int = 50) -> dict[str, Any]:
    _, examples = to_examples(df)
    fmt = predictor.fmt
    enc = [encode(e, fmt, 1024, True) for e in examples]
    pad = predictor.tok.pad_token_id if predictor.tok.pad_token_id is not None else 0
    loss = mean_loss(predictor.model, enc, pad, predictor.dev["device"])
    metrics: dict[str, Any] = {}
    if loss is not None:
        metrics.update(eval_loss=loss, perplexity=math.exp(min(loss, 50)))
    samples, em, f1 = [], [], []
    for e in [x for x in examples if "messages" in x][:max_generate]:
        g = predictor.chat(e["messages"], max_tokens=min(128, max(16, len(e["completion"].split()) * 3)), temperature=0)
        em.append(float(g["text"].strip().lower() == e["completion"].strip().lower()))
        f1.append(_f1(g["text"], e["completion"]))
        if len(samples) < 10:
            samples.append({"prompt": e["messages"][-1]["content"], "reference": e["completion"], "generated": g["text"]})
    if em:
        metrics.update(exact_match=sum(em) / len(em), token_f1=sum(f1) / len(f1))
    return {"metrics": metrics, "samples": samples, "rows": len(df), "averaging": None,
            "definitions": {k: LLM_DEFINITIONS[k] for k in metrics if k in LLM_DEFINITIONS}}
