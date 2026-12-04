"""Model catalog mapping and reasoning effort resolution for Antigravity."""

from __future__ import annotations

from typing import Any

_FALLBACK_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.1-pro",
    "claude-sonnet-4-6",
    "claude-opus-4-6-thinking",
    "gpt-oss-120b-medium",
]

_MODEL_ALIASES = {
    "default": "gemini-4-hydrogen",
    "flash": "gemini-4-hydrogen",
    "gemini-flash": "gemini-4-hydrogen",
    "hydrogen": "gemini-4-hydrogen",
    "gemini-4": "gemini-4-hydrogen",
    "gemini-3.8": "gemini-3.8-flash",
    "pro": "gemini-3.1-pro",
    "gemini-pro": "gemini-3.1-pro",
    "gemini-3.1": "gemini-3.1-pro",
    "sonnet": "claude-sonnet-4-6",
    "claude-sonnet": "claude-sonnet-4-6",
    "opus": "claude-opus-4-6-thinking",
    "claude-opus": "claude-opus-4-6-thinking",
}

# Effort suffixes currently recognized on Gemini model IDs by agy.
_EFFORT_SUFFIXES = ("-xhigh", "-high", "-medium", "-low")


def _normalize_effort(effort: str | None) -> str | None:
    if not effort:
        return None
    e = str(effort).strip().lower()
    if e in ("none", "off", "minimal"):
        return "low"
    if e in ("xhigh", "max", "ultra"):
        # Keep xhigh distinct; callers map to family-specific concrete values.
        return "xhigh"
    if e in ("low", "medium", "high"):
        return e
    return "medium"


def _strip_effort_suffix(model: str) -> tuple[str, str | None]:
    """Return (base_model, suffix_effort) if model ends with a known effort tag."""
    lower = model.lower()
    for suffix in _EFFORT_SUFFIXES:
        if lower.endswith(suffix):
            return model[: -len(suffix)], suffix[1:]  # drop leading '-'
    return model, None


def _gemini_uses_cli_effort_flag(base_model: str) -> bool:
    """Hydrogen-family accepts bare base + ``--effort``; legacy flash/pro do not.

    agy currently rejects:
      --model gemini-3.8-flash-high --effort high
      --model gemini-3.8-flash --effort high
    and accepts either:
      --model gemini-4-hydrogen --effort high
      --model gemini-4-hydrogen-high
    but NOT both together.
    """
    b = base_model.lower()
    return "hydrogen" in b


def _concrete_gemini_effort(base_model: str, effort: str) -> str:
    """Map normalized effort onto the concrete token this Gemini family accepts."""
    b = base_model.lower()
    if b == "gemini-3.1-pro" or b.endswith("3.1-pro"):
        # pro only exposes low/high in agy
        return "low" if effort == "low" else "high"
    if "hydrogen" in b:
        if effort in ("low", "medium", "high", "xhigh"):
            return effort
        return "medium"
    # legacy flash etc.: low/medium/high only
    if effort == "xhigh":
        return "high"
    if effort in ("low", "medium", "high"):
        return effort
    return "medium"


def resolve_model_and_effort(
    model: str | None,
    reasoning_effort: str | None = None,
) -> tuple[str, str | None]:
    """Map user/hermes model request to concrete CLI model ID and effort level.

    Contract with ``agy`` (verified 2026-12-04):
    - Never pass ``--effort`` together with a model id that already embeds an
      effort suffix (``-low/-medium/-high/-xhigh``). That combination errors as
      ``invalid model selection``.
    - Hydrogen family: prefer bare base + ``--effort`` (also accepts suffix-only).
    - Legacy flash/pro: effort is baked into the model id; ``--effort`` is not
      supported even on the bare base name.
    - Claude / GPT-OSS: never send ``--effort``.
    """
    m = str(model or "gemini-4-hydrogen").strip()
    m = _MODEL_ALIASES.get(m.lower(), m)

    base_model, suffix_effort = _strip_effort_suffix(m)

    # Resolve effort: explicit argument > model suffix > config setting > default
    effort = _normalize_effort(reasoning_effort)
    if not effort and suffix_effort:
        effort = suffix_effort
    if not effort:
        try:
            from hermes_cli.config import load_config_readonly

            cfg_effort = load_config_readonly().get("agent", {}).get("reasoning_effort")
            effort = _normalize_effort(cfg_effort)
        except Exception:
            pass
    if not effort:
        effort = "medium"

    # Non-Gemini: effort is either baked into the id or unsupported via --effort.
    if not base_model.lower().startswith("gemini-"):
        # Keep original id (including any baked suffix like gpt-oss-*-medium).
        return m, None

    concrete = _concrete_gemini_effort(base_model, effort)

    if _gemini_uses_cli_effort_flag(base_model):
        # Hydrogen: bare base + --effort. Do NOT also suffix the model id.
        return base_model, concrete

    # Legacy flash / pro: bake effort into the model id; never pass --effort.
    return f"{base_model}-{concrete}", None
