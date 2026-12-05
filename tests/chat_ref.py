#!/usr/bin/env python3
"""Reference renderer for the Qwen4 chat template, using real jinja2 with the same environment
Hugging Face transformers builds in `_compile_jinja_template`:

  ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[generation tag, loopcontrols])
  tojson = json.dumps(x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)
  raise_exception(message) -> TemplateError

Usage:
  chat_ref.py CASES.json > RESULTS.json     render every case ({"name", "request", "canonicalize"})
  chat_ref.py --check-gguf MODEL.gguf       verify tests/chat_template.jinja equals the GGUF's template
"""
import json
import os
import sys

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.join(HERE, "chat_template.jinja")


class RaisedByTemplate(jinja2.exceptions.TemplateError):
    pass


class GenerationExtension(jinja2.ext.Extension):
    """`{% generation %}...{% endgeneration %}`: renders its body (transformers only tracks offsets)."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_generation_support"), [], [], body).set_lineno(lineno)

    @jinja2.pass_eval_context
    def _generation_support(self, context, caller):
        return caller()


def make_env():
    def raise_exception(message):
        raise RaisedByTemplate(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[GenerationExtension, jinja2.ext.loopcontrols]
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


TEMPLATE_VARS = ("messages", "tools", "add_generation_prompt", "enable_thinking", "reasoning_effort", "preserve_thinking")


def canonicalize(request):
    """Mirror of qw::canonicalize_chat_request."""
    msgs = request.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict) or not isinstance(m.get("tool_calls"), list):
                continue
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc
                if "function" in tc:
                    fn = tc["function"]
                    if not isinstance(fn, dict):
                        continue
                if not isinstance(fn.get("arguments"), str):
                    continue
                text = fn["arguments"]
                if text.strip(" \t\r\n") == "":
                    fn["arguments"] = {}
                    continue
                parsed = json.loads(text)
                if isinstance(parsed, str):
                    raise ValueError("tool call arguments must be an object")
                fn["arguments"] = parsed
    kw = request.get("chat_template_kwargs")
    if isinstance(kw, dict):
        for key in ("enable_thinking", "reasoning_effort", "preserve_thinking"):
            if key in kw and key not in request:
                request[key] = kw[key]
    for key in ("enable_thinking", "preserve_thinking", "add_generation_prompt"):
        if key in request:
            if request[key] is None:
                del request[key]
            elif not isinstance(request[key], bool):
                raise ValueError(f"'{key}' must be a boolean")
    request.setdefault("add_generation_prompt", True)
    if "enable_thinking" not in request:
        th = request.get("thinking")
        if isinstance(th, dict) and isinstance(th.get("type"), str):
            if th["type"] == "disabled":
                request["enable_thinking"] = False
            elif th["type"] == "enabled":
                request["enable_thinking"] = True
    if "reasoning_effort" in request:
        eff = request["reasoning_effort"]
        if eff is None:
            del request["reasoning_effort"]
        elif not isinstance(eff, str):
            raise ValueError("'reasoning_effort' must be a string")
        else:
            request["reasoning_effort"] = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}.get(eff, eff)
    if request.get("tool_choice") == "none":
        request.pop("tools", None)
    if "tools" in request and request["tools"] is not None and not isinstance(request["tools"], list):
        raise ValueError("'tools' must be an array")


def render_case(template, case):
    request = case["request"]
    try:
        if case.get("canonicalize"):
            canonicalize(request)
        kwargs = {key: request[key] for key in TEMPLATE_VARS if key in request}
        return {"ok": True, "text": template.render(**kwargs)}
    except RaisedByTemplate as e:
        return {"ok": False, "raised": True, "message": str(e)}
    except Exception as e:  # noqa: BLE001 - any implicit Jinja/Python error
        return {"ok": False, "raised": False, "message": f"{type(e).__name__}: {e}"}


def gguf_chat_template(path):
    """tokenizer.chat_template of a GGUF file (minimal metadata reader, no dependencies)."""
    import struct

    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        def rd(c):
            return struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]

        def skip_or_read(t, want):
            if t == 8:
                n = rd("Q")
                return f.read(n) if want else f.seek(n, 1)
            if t == 9:
                et, n = rd("I"), rd("Q")
                if et == 8:
                    for _ in range(n):
                        f.seek(rd("Q"), 1)
                else:
                    f.seek(n * struct.calcsize("<" + fmt[et]), 1)
                return None
            return rd(fmt[t])

        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        rd("I")
        rd("Q")
        for _ in range(rd("Q")):
            key = f.read(rd("Q")).decode("utf-8")
            val = skip_or_read(rd("I"), key == "tokenizer.chat_template")
            if key == "tokenizer.chat_template":
                return val.decode("utf-8")
    raise KeyError("tokenizer.chat_template")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--check-gguf":
        tmpl = gguf_chat_template(sys.argv[2])
        same = tmpl == open(TEMPLATE_PATH, encoding="utf-8").read()
        print("template matches GGUF" if same else "TEMPLATE DIFFERS FROM GGUF")
        sys.exit(0 if same else 1)

    template = make_env().from_string(open(TEMPLATE_PATH, encoding="utf-8").read())
    cases = json.load(open(sys.argv[1], encoding="utf-8"))
    results = [dict(render_case(template, c), name=c["name"]) for c in cases]
    json.dump(results, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
