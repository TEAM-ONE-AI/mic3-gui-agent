"""Claude API client with persistent cost accounting and hard budget enforcement."""

from __future__ import annotations

import base64
import fcntl
import io
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LEDGER_PATH = REPO_ROOT / "runs" / "api_cost_ledger.jsonl"
HARD_CAP_USD = 150.0
DEFAULT_AUTHORIZED_LIMIT_USD = 125.0  # $150 total minus $25 reserve

# Prices in USD per 1M tokens: (input, output, cache_write, cache_read)
MODEL_PRICING_PER_M: dict[str, tuple[float, float, float, float]] = {
    "claude-haiku-5-5": (1.00, 5.00, 1.25, 0.10),
    "claude-haiku-4-5": (1.00, 5.00, 1.25, 0.10),
    "claude-3-5-haiku": (0.80, 4.00, 1.00, 0.08),
    "claude-sonnet-5-5": (3.00, 15.00, 3.75, 0.30),
    "claude-sonnet-5": (3.00, 15.00, 3.75, 0.30),
    "claude-sonnet-4-6": (3.00, 15.00, 3.75, 0.30),
    "claude-sonnet-4-5": (3.00, 15.00, 3.75, 0.30),
    "claude-sonnet-4": (3.00, 15.00, 3.75, 0.30),
    "claude-3-7-sonnet": (3.00, 15.00, 3.75, 0.30),
    "claude-3-5-sonnet": (3.00, 15.00, 3.75, 0.30),
    "claude-opus-5-5": (15.00, 75.00, 18.75, 1.50),
    "claude-opus-5": (15.00, 75.00, 18.75, 1.50),
    "claude-opus-4-8": (15.00, 75.00, 18.75, 1.50),
    "claude-opus-4-7": (15.00, 75.00, 18.75, 1.50),
    "claude-opus-4-6": (15.00, 75.00, 18.75, 1.50),
    "claude-opus-4-5": (15.00, 75.00, 18.75, 1.50),
    "claude-opus-4": (15.00, 75.00, 18.75, 1.50),
    "claude-fable-5-2": (5.00, 25.00, 6.25, 0.50),
    "claude-fable-5-1": (5.00, 25.00, 6.25, 0.50),
    "claude-fable-5": (5.00, 25.00, 6.25, 0.50),
}
FALLBACK_PRICING_PER_M = (5.00, 25.00, 6.25, 0.50)

DEFAULT_VISION_MODEL = os.environ.get("SCOPE_CLAUDE_MODEL", "claude-sonnet-5-5")
ESCALATION_VISION_MODEL = os.environ.get("SCOPE_ESCALATION_MODEL", "claude-opus-5-5")


class BudgetExceededError(RuntimeError):
    """Raised when a Claude API request would exceed the authorized budget."""


def _lookup_pricing(model: str) -> tuple[float, float, float, float]:
    m = model.lower()
    for prefix, prices in MODEL_PRICING_PER_M.items():
        if prefix in m:
            return prices
    return FALLBACK_PRICING_PER_M


def compute_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_creation_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> float:
    p_in, p_out, p_cw, p_cr = _lookup_pricing(model)
    return (
        input_tokens * p_in
        + output_tokens * p_out
        + cache_creation_tokens * p_cw
        + cache_read_tokens * p_cr
    ) / 1_000_000.0


def load_api_key(env_path: Path | None = None) -> str | None:
    """Load Anthropic/Claude API key from environment or .env without ever logging it."""
    for name in ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"):
        val = os.environ.get(name, "").strip()
        if val:
            return val
    p = env_path or (REPO_ROOT / ".env")
    if p.is_file():
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k in ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY") and v:
                return v
    return None


@dataclass
class CostLedger:
    """File-locked persistent JSONL spend tracker with hard spending cap."""

    path: Path = DEFAULT_LEDGER_PATH
    limit_usd: float = DEFAULT_AUTHORIZED_LIMIT_USD

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        env_limit = os.environ.get("SCOPE_BUDGET_USD")
        if env_limit is not None:
            self.limit_usd = min(float(env_limit), HARD_CAP_USD)
        else:
            self.limit_usd = min(float(self.limit_usd), HARD_CAP_USD)

    def _lock_path(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return self.path.with_suffix(self.path.suffix + ".lock")

    def total_spent_usd(self) -> float:
        if not self.path.is_file():
            return 0.0
        total = 0.0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                total += float(rec.get("cost_usd", 0.0))
            except Exception:
                continue
        return total

    def remaining_usd(self) -> float:
        return max(0.0, self.limit_usd - self.total_spent_usd())

    def summary(self) -> dict[str, Any]:
        calls = 0
        total_cost = 0.0
        total_in = 0
        total_out = 0
        by_purpose: dict[str, float] = {}
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                calls += 1
                c = float(rec.get("cost_usd", 0.0))
                total_cost += c
                total_in += int(rec.get("input_tokens", 0))
                total_out += int(rec.get("output_tokens", 0))
                p = str(rec.get("purpose", "unknown"))
                by_purpose[p] = round(by_purpose.get(p, 0.0) + c, 6)
        return {
            "calls": calls,
            "total_cost_usd": round(total_cost, 6),
            "limit_usd": round(self.limit_usd, 2),
            "remaining_usd": round(max(0.0, self.limit_usd - total_cost), 6),
            "input_tokens": total_in,
            "output_tokens": total_out,
            "by_purpose_usd": by_purpose,
        }

    def check_budget(self, estimated_max_usd: float) -> float:
        with open(self._lock_path(), "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                spent = self.total_spent_usd()
                if spent + estimated_max_usd > self.limit_usd:
                    raise BudgetExceededError(
                        f"Claude API budget exceeded: spent=${spent:.4f}, "
                        f"est_request=${estimated_max_usd:.4f}, limit=${self.limit_usd:.2f}"
                    )
                return self.limit_usd - spent
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def record(self, entry: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._lock_path(), "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def encode_image_b64(
    rgb: np.ndarray,
    max_width: int = 1280,
    quality: int = 82,
    fmt: str = "JPEG",
) -> tuple[str, str, float]:
    """Encode an RGB numpy array to base64. Returns (b64, media_type, scale)."""
    img = Image.fromarray(rgb.astype(np.uint8))
    w, h = img.size
    scale = 1.0
    if w > max_width:
        scale = max_width / float(w)
        img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        img.save(buf, format="PNG", optimize=True)
        media = "image/png"
    else:
        img.save(buf, format="JPEG", quality=quality)
        media = "image/jpeg"
    return base64.standard_b64encode(buf.getvalue()).decode("ascii"), media, scale


def _extract_json(text: str) -> Any:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for opener, closer in (("{", "}"), ("[", "]")):
            i = text.find(opener)
            j = text.rfind(closer)
            if i != -1 and j > i:
                try:
                    return json.loads(text[i : j + 1])
                except json.JSONDecodeError:
                    pass
    raise ValueError(f"Could not parse JSON from response: {text[:300]}")


class ClaudeClient:
    """Budget-enforced Anthropic Claude vision & reasoning client."""

    def __init__(
        self,
        ledger: CostLedger | None = None,
        default_model: str = DEFAULT_VISION_MODEL,
        enabled: bool | None = None,
    ) -> None:
        self.ledger = ledger or CostLedger(
            path=Path(os.environ.get("SCOPE_COST_LEDGER", str(DEFAULT_LEDGER_PATH)))
        )
        self.default_model = default_model
        if enabled is None:
            enabled = os.environ.get("SCOPE_DISABLE_LLM", "0") != "1"
        self.enabled = enabled
        self._client = None

    def available(self) -> bool:
        if not self.enabled:
            return False
        if self.ledger.remaining_usd() <= 0.01:
            return False
        return load_api_key() is not None

    def _get_client(self):
        if self._client is None:
            key = load_api_key()
            if not key:
                raise RuntimeError("No CLAUDE_API_KEY or ANTHROPIC_API_KEY found.")
            import anthropic

            self._client = anthropic.Anthropic(api_key=key)
        return self._client

    def ask_text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 512,
        purpose: str = "text",
    ) -> str:
        model = model or self.default_model
        est_in = max(500, len(prompt) // 3 + (len(system) // 3 if system else 0))
        est_cost = compute_cost_usd(model, est_in, max_tokens)
        self.ledger.check_budget(est_cost)

        t0 = time.time()
        kwargs: dict[str, Any] = dict(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        if system:
            kwargs["system"] = system
        resp = self._get_client().messages.create(**kwargs)
        dt = time.time() - t0

        usage = resp.usage
        in_tok = int(getattr(usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(usage, "output_tokens", 0) or 0)
        cw_tok = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        cr_tok = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        cost = compute_cost_usd(model, in_tok, out_tok, cw_tok, cr_tok)
        self.ledger.record(
            {
                "ts": round(time.time(), 3),
                "model": model,
                "purpose": purpose,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cache_creation_tokens": cw_tok,
                "cache_read_tokens": cr_tok,
                "cost_usd": round(cost, 6),
                "latency_s": round(dt, 3),
            }
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    def ask_vision(
        self,
        rgb: np.ndarray,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 768,
        purpose: str = "vision",
        max_width: int = 1280,
        quality: int = 82,
    ) -> tuple[str, float]:
        """Send an image + prompt to Claude. Returns (response_text, image_scale)."""
        model = model or self.default_model
        b64, media, scale = encode_image_b64(rgb, max_width=max_width, quality=quality)
        # Vision images are ~ (w*h)/750 tokens; conservative upper bound 2500 + text
        est_in = 2500 + len(prompt) // 3 + (len(system) // 3 if system else 0)
        est_cost = compute_cost_usd(model, est_in, max_tokens)
        self.ledger.check_budget(est_cost)

        t0 = time.time()
        kwargs: dict[str, Any] = dict(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": media, "data": b64},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        if system:
            kwargs["system"] = system
        resp = self._get_client().messages.create(**kwargs)
        dt = time.time() - t0

        usage = resp.usage
        in_tok = int(getattr(usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(usage, "output_tokens", 0) or 0)
        cw_tok = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        cr_tok = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        cost = compute_cost_usd(model, in_tok, out_tok, cw_tok, cr_tok)
        self.ledger.record(
            {
                "ts": round(time.time(), 3),
                "model": model,
                "purpose": purpose,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cache_creation_tokens": cw_tok,
                "cache_read_tokens": cr_tok,
                "cost_usd": round(cost, 6),
                "latency_s": round(dt, 3),
            }
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return text, scale

    def ask_vision_json(
        self,
        rgb: np.ndarray,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 768,
        purpose: str = "vision_json",
        max_width: int = 1280,
        quality: int = 82,
    ) -> tuple[Any, float]:
        text, scale = self.ask_vision(
            rgb,
            prompt,
            system=system,
            model=model,
            max_tokens=max_tokens,
            purpose=purpose,
            max_width=max_width,
            quality=quality,
        )
        return _extract_json(text), scale
