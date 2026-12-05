"""
LLM provider layer: token streaming + automatic fallback.

Providers are tried in this order (only those with an API key are used):
    Anthropic -> Groq -> Gemini
If a provider fails *before* it has produced any text (bad key, quota, outage),
the next one is tried. Once text has started streaming we can't switch provider
mid-answer, so the error is raised instead.

Everything here is plain functions that take a `cfg` dict, so it works inside a
streaming response where the Flask request context may already be gone.
"""
import logging

log = logging.getLogger(__name__)

PROVIDER_ORDER = ("anthropic", "groq", "gemini")


def llm_settings(config):
    """Copy the LLM-related settings out of Flask's config into a plain dict."""
    keys = ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "GROQ_API_KEY", "GROQ_MODEL",
            "GEMINI_API_KEY", "GEMINI_MODEL")
    settings = {k: config.get(k, "") for k in keys}
    settings["LLM_MAX_TOKENS"] = int(config.get("LLM_MAX_TOKENS", 2500))
    return settings


def configured_providers(cfg):
    return [p for p in PROVIDER_ORDER if cfg.get(f"{p.upper()}_API_KEY")]


# ---- one streaming function per provider; each yields text fragments ----

def _stream_anthropic(cfg, system, messages, max_tokens):
    import anthropic
    client = anthropic.Anthropic(api_key=cfg["ANTHROPIC_API_KEY"])
    with client.messages.stream(
        model=cfg["ANTHROPIC_MODEL"], max_tokens=max_tokens, system=system, messages=messages,
    ) as stream:
        for text in stream.text_stream:
            if text:
                yield text


def _stream_groq(cfg, system, messages, max_tokens):
    from groq import Groq
    client = Groq(api_key=cfg["GROQ_API_KEY"])
    stream = client.chat.completions.create(
        model=cfg["GROQ_MODEL"],
        max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}] + messages,
        stream=True,
    )
    for event in stream:
        if not event.choices:
            continue
        delta = event.choices[0].delta.content
        if delta:
            yield delta


def _stream_gemini(cfg, system, messages, max_tokens):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=cfg["GEMINI_API_KEY"])
    contents = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in messages
    ]
    stream = client.models.generate_content_stream(
        model=cfg["GEMINI_MODEL"],
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=max_tokens),
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text


PROVIDER_FUNCS = {
    "anthropic": _stream_anthropic,
    "groq": _stream_groq,
    "gemini": _stream_gemini,
}


class NoProviderConfigured(RuntimeError):
    pass


def stream_answer(cfg, system, messages, max_tokens=1000):
    """
    Generator yielding ("provider", name) once, then ("token", text) repeatedly.
    `messages` is a list of {"role": "user"|"assistant", "content": str} ending with a user turn.
    """
    providers = configured_providers(cfg)
    if not providers:
        raise NoProviderConfigured("No LLM provider configured")

    errors = []
    for name in providers:
        started = False
        try:
            for text in PROVIDER_FUNCS[name](cfg, system, messages, max_tokens):
                if not started:
                    started = True
                    yield ("provider", name)
                yield ("token", text)
            if started:
                return
            errors.append(f"{name}: returned an empty response")
        except Exception as exc:
            if started:
                raise  # can't swap provider halfway through an answer
            log.warning("LLM provider %s failed, trying next: %s", name, exc)
            errors.append(f"{name}: {exc}")

    raise RuntimeError("All configured LLM providers failed — " + "; ".join(errors))


def complete_answer(cfg, system, messages, max_tokens=1000):
    """Non-streaming convenience wrapper. Returns (provider_name, full_text)."""
    provider, parts = None, []
    for kind, value in stream_answer(cfg, system, messages, max_tokens):
        if kind == "provider":
            provider = value
        else:
            parts.append(value)
    return provider, "".join(parts)
