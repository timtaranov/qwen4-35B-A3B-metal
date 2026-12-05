#!/usr/bin/env python3
"""Diffs qw::render_chat (C++ port) against the real Jinja template of Qwen4 (tests/chat_ref.py, which renders
tests/chat_template.jinja, a copy of the GGUF's tokenizer.chat_template, with jinja2 set up like Hugging Face
transformers).

  python3 tests/chat_test.py [--fuzz N] [--seed S] [-v]

Builds tests/bin/chat_test from tests/chat_test.cpp + src/chat.cpp, generates hand-written and
random cases, renders them with both implementations and compares byte for byte.  Error cases must
fail in both; when the template calls raise_exception the message must match exactly.
"""
import argparse
import copy
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.path.join(HERE, "bin", "chat_test")

U = {"role": "user", "content": "Hi"}
S = {"role": "system", "content": "You are terse."}
A = {"role": "assistant", "content": "Hello!"}

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}, "unit": {"enum": ["c", "f"]}},
            "required": ["city"],
        },
    },
}
NESTED = {
    "type": "function",
    "function": {
        "name": "zeta_search",
        "description": "Recherche “avancée” — 日本語 \U0001F600 with \"quotes\" and \\ backslash\n\ttabs",
        "parameters": {
            "type": "object",
            "zzz": 1,
            "aaa": {"b": [1, 2.0, 2.5, True, None, {"y": 1, "x": [[], {}]}], "a": -0.0},
            "properties": {
                "q": {"type": "string", "minLength": 1},
                "limits": {"type": "array", "items": {"type": "number", "minimum": 1e-05, "maximum": 1e16}},
                "é": {"type": "integer", "default": 10000000000},
                "Z": {},
                "a": {"const": 1.5e300},
            },
        },
    },
}


def call(name, args, cid=None, **extra):
    tc = {"type": "function", "function": {"name": name, "arguments": args}}
    if cid is not None:
        tc["id"] = cid
    tc.update(extra)
    return tc


def handwritten():
    cases = []

    def add(name, request, canonicalize=False):
        cases.append({"name": name, "request": request, "canonicalize": canonicalize})

    G = {"add_generation_prompt": True}

    # --- basic conversations -----------------------------------------------------------------
    add("user only", {"messages": [U], **G})
    add("user only, no generation prompt", {"messages": [U]})
    add("system+user", {"messages": [S, U], **G})
    add("two systems then user", {"messages": [S, {"role": "system", "content": "Second."}, U], **G})
    add("developer + system", {"messages": [{"role": "developer", "content": " Dev. "}, S, {"role": "developer", "content": ""}, U], **G})
    add("system only", {"messages": [S], **G})
    add("empty systems only", {"messages": [{"role": "system", "content": " \n"}, {"role": "system"}], **G})
    add("no messages", {"messages": [], **G})
    add("messages missing", {**G})
    add("messages null", {"messages": None})
    add("multi-turn", {"messages": [S, U, A, {"role": "user", "content": "And again?"}, {"role": "assistant", "content": "Sure."}, U], **G})
    add("system in the middle", {"messages": [U, S, A, S, U]})
    add("developer in the middle", {"messages": [U, {"role": "developer", "content": "x"}]})
    add("assistant first", {"messages": [A, U], **G})
    add("unicode content", {"messages": [{"role": "user", "content": "¿Qué tal? 日本語 \U0001F600\n\tline2 \"q\" \\ <|im_end|> {{ x }} {% y %}"}], **G})
    add("whitespace content", {"messages": [{"role": "user", "content": "  \n lead and trail \n\n"}, {"role": "assistant", "content": "　 a   "}], **G})
    add("whitespace-only content", {"messages": [{"role": "user", "content": " \n\t "}, {"role": "assistant", "content": "\n"}], **G})

    # --- thinking switches -------------------------------------------------------------------
    for et in [True, False, None, 0, 1, "true", "", [], {}]:
        add(f"enable_thinking {et!r}", {"messages": [S, U], "enable_thinking": et, **G})
        add(f"enable_thinking {et!r} canonicalized", {"messages": [U], "enable_thinking": et}, True)
    for eff in ["low", "medium", "high", "xhigh", "off", "none", "minimal", "max", " high ", "HIGH", "", "bogus", 0, 0.5, 1, True, False, None]:
        add(f"effort {eff!r}", {"messages": [S, U], "reasoning_effort": eff, **G})
        add(f"effort {eff!r} no system", {"messages": [U], "reasoning_effort": eff, **G})
        add(f"effort {eff!r} canonicalized", {"messages": [U], "reasoning_effort": eff}, True)
        add(f"effort {eff!r} thinking off", {"messages": [U], "reasoning_effort": eff, "enable_thinking": False, **G})
        add(f"effort {eff!r} thinking on", {"messages": [U], "reasoning_effort": eff, "enable_thinking": True, **G})
        add(f"effort {eff!r} thinking on/off canonicalized", {"messages": [U], "reasoning_effort": eff, "enable_thinking": eff != "none"}, True)
        add(f"effort {eff!r} with tools", {"messages": [S, U], "reasoning_effort": eff, "tools": [WEATHER], **G})
    add("effort list", {"messages": [U], "reasoning_effort": ["low"]})
    add("effort dict", {"messages": [U], "reasoning_effort": {"a": 1}})
    add("effort nested repr", {"messages": [U], "reasoning_effort": [None, True, 1.5, -0.0, 1e22, "it's", 'say "hi"', "both ' and \"", "tab\t nl\n \\ \u0001 \u007f é 日本 \U0001F600 nbsp\u00a0 wide\u3000 zw\u200b", {"k": [], "": {}}]})
    add("enable_thinking list", {"messages": [U], "enable_thinking": ["x", 1]})
    add("preserve_thinking dict", {"messages": [U], "preserve_thinking": {"a": "b"}})
    add("thinking off + effort off + tools", {"messages": [U], "enable_thinking": False, "reasoning_effort": "off", "tools": [WEATHER], **G})
    add("effort off, no generation prompt", {"messages": [U, A], "reasoning_effort": "off"})
    add("thinking disabled object + effort high", {"messages": [U], "thinking": {"type": "disabled"}, "reasoning_effort": "high"}, True)
    add("thinking disabled object + effort none", {"messages": [U], "thinking": {"type": "disabled"}, "reasoning_effort": "none"}, True)
    add("kwargs effort medium", {"messages": [U], "chat_template_kwargs": {"reasoning_effort": "medium", "enable_thinking": True}}, True)
    add("effort none + explicit enable_thinking", {"messages": [U], "reasoning_effort": "none", "enable_thinking": True}, True)
    add("effort via chat_template_kwargs", {"messages": [U], "chat_template_kwargs": {"reasoning_effort": "low"}}, True)
    add("effort top-level beats kwargs", {"messages": [U], "reasoning_effort": "medium", "chat_template_kwargs": {"reasoning_effort": "low"}}, True)
    add("enable_thinking via kwargs", {"messages": [U], "chat_template_kwargs": {"enable_thinking": False}}, True)
    add("enable_thinking top-level beats kwargs", {"messages": [U], "enable_thinking": True, "chat_template_kwargs": {"enable_thinking": False}}, True)
    add("thinking disabled object", {"messages": [U], "thinking": {"type": "disabled"}}, True)
    add("thinking enabled object", {"messages": [U], "thinking": {"type": "enabled", "budget_tokens": 5}, "reasoning_effort": "none"}, True)
    add("thinking object loses to enable_thinking", {"messages": [U], "thinking": {"type": "disabled"}, "enable_thinking": True}, True)
    add("add_generation_prompt false canonicalized", {"messages": [U], "add_generation_prompt": False}, True)
    for agp in [None, 0, 1, "yes", "", []]:
        add(f"add_generation_prompt {agp!r}", {"messages": [U], "add_generation_prompt": agp})
        add(f"add_generation_prompt {agp!r} canonicalized", {"messages": [U], "add_generation_prompt": agp}, True)

    # --- reasoning in history ----------------------------------------------------------------
    hist = [U, {"role": "assistant", "reasoning_content": " Hmm. \n", "content": "Answer."}, {"role": "user", "content": "more"},
            {"role": "assistant", "reasoning_content": "Second thought", "content": "Second answer"},
            {"role": "tool", "content": "late tool"}, {"role": "assistant", "reasoning_content": "after tool", "content": "done"}]
    for pt in ["absent", True, False, None, 0, 1, "x"]:
        req = {"messages": copy.deepcopy(hist), **G}
        if pt != "absent":
            req["preserve_thinking"] = pt
        add(f"history reasoning, preserve_thinking {pt!r}", req)
    add("preserve_thinking false, tool-response user turns", {"preserve_thinking": False, **G, "messages": [
        {"role": "user", "content": "q"}, {"role": "assistant", "reasoning_content": "r1", "content": "", "tool_calls": [call("f", {"a": 1})]},
        {"role": "user", "content": " <tool_response>\nres\n</tool_response> "},
        {"role": "assistant", "reasoning_content": "r2", "content": "c2"},
        {"role": "user", "content": [{"type": "text", "text": "<tool_response>"}, {"type": "text", "text": "x</tool_response>"}]},
        {"role": "assistant", "reasoning_content": "r3", "content": "c3"}]})
    add("preserve_thinking false, no user at all", {"preserve_thinking": False, "messages": [A, {"role": "assistant", "reasoning_content": "r", "content": "c"}]})
    add("preserve_thinking false, only tool-response users", {"preserve_thinking": False, "messages": [
        {"role": "user", "content": "<tool_response>a</tool_response>"}, {"role": "assistant", "reasoning_content": "r", "content": "c"}]})
    add("preserve via kwargs", {"messages": copy.deepcopy(hist), "chat_template_kwargs": {"preserve_thinking": False}}, True)
    add("assistant reasoning, empty content", {"messages": [U, {"role": "assistant", "reasoning_content": "Hmm.", "content": ""}]})
    add("assistant reasoning, null content", {"messages": [U, {"role": "assistant", "reasoning_content": "Hmm.", "content": None}]})
    add("assistant reasoning only", {"messages": [U, {"role": "assistant", "reasoning_content": "Hmm."}]})
    add("assistant empty reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": "", "content": "A"}]})
    add("assistant null reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": None, "content": "A"}]})
    add("assistant numeric reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": 1.5, "content": "A"}]})
    add("assistant list reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": ["x"], "content": "A"}]})
    add("user reasoning ignored", {"messages": [{"role": "user", "reasoning_content": "x", "content": "A"}]})
    add("assistant 'reasoning' key", {"messages": [U, {"role": "assistant", "reasoning": " via reasoning \n", "content": "A"}]})
    add("reasoning_content wins over reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": "rc", "reasoning": "r", "content": "A"}]})
    add("null reasoning_content hides reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": None, "reasoning": "r", "content": "A"}]})
    add("reasoning parts", {"messages": [U, {"role": "assistant", "content": "A", "reasoning": [
        " lead", {"type": "text", "text": "one"}, {"text": "untyped"}, {"type": None, "text": 5}, {"type": "text", "text": None}, {"type": "text"},
        {"type": "summary", "text": "other type"}, {"type": "text", "text": ["l", 1]}, {"type": "x", "b": 1, "a": [1.0, None]}, "trail \n"]}]})
    for bad in (5, None, True, ["x"], []):
        add(f"reasoning part {bad!r}", {"messages": [U, {"role": "assistant", "content": "A", "reasoning_content": ["ok", bad]}]})
    for r in ({"k": "v", "a": 1}, {}, 0, 7, 2.5, True, False, []):
        add(f"reasoning {r!r}", {"messages": [U, {"role": "assistant", "content": "A", "reasoning_content": r}]})
    add("bad reasoning not rendered when dropped", {"preserve_thinking": False, "messages": [
        {"role": "assistant", "content": "A", "reasoning_content": [5]}, U, {"role": "assistant", "content": "B", "reasoning": "kept"}]})
    add("reasoning error precedes content error", {"messages": [{"role": "assistant", "content": [{"type": "bogus"}], "reasoning_content": [5]}]})
    add("content error precedes tool call error", {"messages": [{"role": "assistant", "content": [{"type": "bogus"}], "tool_calls": [call("f", "x")]}]})

    # --- tools -------------------------------------------------------------------------------
    add("one tool", {"messages": [U], "tools": [WEATHER], **G})
    add("one tool + system", {"messages": [S, U], "tools": [WEATHER], **G})
    add("tools, thinking off", {"messages": [S, U], "tools": [WEATHER], "enable_thinking": False, **G})
    add("tools, medium effort", {"messages": [S, U], "tools": [WEATHER], "reasoning_effort": "medium", **G})
    add("nested unicode tool", {"messages": [S, U], "tools": [NESTED, WEATHER], **G})
    add("tool without function wrapper", {"messages": [U], "tools": [{"name": "bare", "description": "d", "parameters": {"type": "object"}}]})
    add("tools of odd values", {"messages": [U], "tools": ["f", 5, None, True, 1.5, [], {}, [1, "a", {"b": None}]]})
    add("tools empty list", {"messages": [U], "tools": []})
    add("tools null", {"messages": [U], "tools": None})
    add("tools string", {"messages": [U], "tools": "aé\"\n"})
    add("tools empty string", {"messages": [S, U], "tools": ""})
    add("tools dict", {"messages": [S, U], "tools": {"a": 1}})
    add("tools number", {"messages": [S, U], "tools": 7})
    add("tools dict canonicalized", {"messages": [S, U], "tools": {"a": 1}}, True)
    add("tools with no messages", {"messages": [], "tools": [WEATHER]})
    add("tool_choice none drops tools", {"messages": [U], "tools": [WEATHER], "tool_choice": "none"}, True)
    add("tool_choice auto keeps tools", {"messages": [U], "tools": [WEATHER], "tool_choice": "auto"}, True)
    add("tool key ordering", {"messages": [U], "tools": [{"function": {"name": "k", "parameters": {"b": 1, "a": 2, "B": 3, "A": 4, "_": 5, "é": 6, "z": {"y": 1, "x": 2}, "1": 0, "10": 0, "9": 0}}}]})
    add("tool control chars", {"messages": [U], "tools": [{"function": {"name": "c", "description": "a\u0000b\u0001\u001f\u007f\u0080\b\f\r/ </tools> <|im_end|>"}}]})

    # --- assistant tool calls ----------------------------------------------------------------
    tc_msgs = [
        U,
        {"role": "assistant", "content": None, "tool_calls": [call("get_weather", {"city": "Paris", "unit": "c"}, "call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 21}"},
        {"role": "assistant", "content": "It is 21C."},
    ]
    add("tool call roundtrip", {"messages": tc_msgs, "tools": [WEATHER], **G})
    add("tool call roundtrip, pending result", {"messages": tc_msgs[:3], "tools": [WEATHER], **G})
    add("string arguments (canonicalized)", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "{\"b\": 1, \"a\": [1, 2.0, {\"z\": null, \"y\": \"é\"}]}", "c1")]}]}, True)
    add("string arguments (not canonicalized)", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "{\"b\": 1}", "c1")]}]})
    add("empty string arguments", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "")]}]})
    add("blank string arguments", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", " \n ")]}]})
    add("empty string arguments canonicalized", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "  ")]}]}, True)
    add("invalid JSON arguments", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "{oops")]}]}, True)
    add("string args that parse to a list", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "[1,2]")]}]}, True)
    add("string args that parse to a number", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "42")]}]}, True)
    add("string args that parse to null", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "null")]}]}, True)
    add("string args that parse to a string", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", "\"x\"")]}]}, True)
    add("bare call with string arguments canonicalized", {"messages": [U, {"role": "assistant", "tool_calls": [{"name": "f", "arguments": "{\"a\": 1}"}]}]}, True)
    add("bare call", {"messages": [U, {"role": "assistant", "tool_calls": [{"name": "f", "arguments": {"a": 1}}]}]})
    for bad in ([1], 5, 0, 1.5, True, False):
        add(f"arguments {bad!r}", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", bad)]}]})
    add("arguments null", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", None)]}]})
    add("arguments missing", {"messages": [U, {"role": "assistant", "tool_calls": [{"function": {"name": "f"}}]}]})
    add("arguments empty object", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", {})]}]})
    add("argument ordering and values", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", {
        "zeta": {"b": 1, "a": {"d": [3, {"k": 1, "j": 2}], "c": 2.0}}, "Alpha": 1, "alpha": 1.0, "_x": None, "été": "ü \"q\" \\ \n",
        "10": True, "9": False, "big": 12345678901234567890, "neg": -7, "f": 1e-07, "g": 1e+22, "h": 0.1, "i": 123456789.125, "empty": [], "eo": {}, "s": "",
        "multi": "line one\nline two\n", "ws": "  padded  ", "tag": "</parameter>", "": "empty key"})]}]})
    add("tool call with content", {"messages": [U, {"role": "assistant", "content": "Let me check.", "tool_calls": [call("get_weather", {"city": "Rome"}, "x")]}]})
    add("tool call with blank content", {"messages": [U, {"role": "assistant", "content": " \n", "tool_calls": [call("get_weather", {"city": "Rome"}, "x")]}]})
    add("tool call with reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": "Need weather.", "content": "", "tool_calls": [call("get_weather", {"city": "Rome"}, "x")]}]})
    add("tool call with reasoning and content", {"messages": [U, {"role": "assistant", "reasoning_content": "Think.", "content": "Checking", "tool_calls": [call("get_weather", {"city": "Rome"}, "x")]}]})
    add("parallel tool calls + results", {"messages": [
        U,
        {"role": "assistant", "tool_calls": [call("a", {"x": 1}, "1"), call("b", {"y": [1, 2]}, "2"), call("c", {}, "3")]},
        {"role": "tool", "tool_call_id": "2", "content": "B"},
        {"role": "tool", "tool_call_id": "1", "content": " A \n"},
        {"role": "tool", "content": [{"type": "text", "text": "C1"}, {"type": "text", "text": "C2"}]},
        U,
    ], **G})
    par = {"role": "assistant", "tool_calls": [call("a", {"x": 1}, "1"), call("b", {}, "2"), call("c", {}, "3")]}

    def tr(cid, content="res", **extra):
        m = {"role": "tool", "content": content, **extra}
        if cid != "absent":
            m["tool_call_id"] = cid
        return m

    add("tool results reordered", {"messages": [U, par, tr("3", "C"), tr("1", "A"), tr("2", "B"), U], **G})
    add("tool results reordered, text parts", {"messages": [U, par, tr("3", [{"type": "text", "text": "C"}, "c2"]), tr("1", "A"), tr("2", None), tr("2", "B again")]})
    add("tool results: duplicate ids keep their order", {"messages": [U, par, tr("2", "B1"), tr("1", "A1"), tr("2", "B2"), tr("1", "A2")]})
    add("tool results: unknown id keeps input order", {"messages": [U, par, tr("3", "C"), tr("9", "?"), tr("1", "A")]})
    add("tool results: missing id keeps input order", {"messages": [U, par, tr("3", "C"), tr("absent", "?"), tr("1", "A")]})
    add("tool results: null id keeps input order", {"messages": [U, par, tr("3", "C"), tr(None, "?"), tr("1", "A")]})
    add("tool results: media keeps input order", {"messages": [U, par, tr("3", "C"), tr("1", [{"type": "image"}])]})
    add("tool results: non-text part keeps input order", {"messages": [U, par, tr("3", "C"), tr("1", [{"text": "untyped"}])]})
    add("tool results: dict content keeps input order", {"messages": [U, par, tr("3", "C"), tr("1", {"a": 1})]})
    add("tool results: number content keeps input order", {"messages": [U, par, tr("3", "C"), tr("1", 0)]})
    add("tool results: runs are sorted separately", {"messages": [U, par, tr("3", "C"), tr("1", "A"), U, tr("2", "B"), tr("1", "A'"), None, tr("3", "C'"), tr("2", "B'"),
                                                                   {"role": "system", "content": "s"}, tr("3", "x"), tr("9", "y"), tr("1", "z")]})
    add("tool results: ids reset by the next assistant", {"messages": [U, par, tr("2"), tr("1"), A, tr("2", "late"), tr("1", "late")]})
    add("tool results: numeric ids", {"messages": [U, {"role": "assistant", "tool_calls": [call("a", {}, 1), call("b", {}, "2"), call("c", {}, 2.5), call("d", {}, True), call("e", {}, [1, "x"])]},
                                                   tr([1, "x"], "E"), tr(True, "D"), tr(2.5, "C"), tr(2, "B"), tr("1", "A")]})
    add("tool results: first matching id wins", {"messages": [U, {"role": "assistant", "tool_calls": [call("a", {}, "1"), call("b", {}, "1"), call("c", {}, "0")]}, tr("0"), tr("1", "one")]})
    add("tool results: calls without id or not dicts", {"messages": [U, {"role": "assistant", "tool_calls": [call("a", {}), call("b", {}, None), call("c", {}, "3")]}, tr("3", "C"), tr("3", "C2")]})
    add("tool results: string tool_calls in ordering", {"messages": [U, {"role": "assistant", "tool_calls": "abc"}, tr("a")]})
    add("null messages are skipped", {"messages": [None, U, None, A, None], **G})
    add("only null messages", {"messages": [None, None], **G})
    add("tool first", {"messages": [{"role": "tool", "content": "r"}, U]})
    add("tool after system", {"messages": [S, {"role": "tool", "content": "r"}]})
    add("tool after user", {"messages": [U, {"role": "tool", "content": "r"}, {"role": "tool", "content": "r2"}, A]})
    add("tool then bad message", {"messages": [U, {"role": "tool", "content": "r"}, "oops"]})
    add("tool empty content", {"messages": [U, {"role": "tool", "name": "t", "content": ""}], **G})
    add("tool call name not string", {"messages": [U, {"role": "assistant", "tool_calls": [call(5, {})]}]})
    add("tool call name empty", {"messages": [U, {"role": "assistant", "tool_calls": [call("", {"a": 1})]}]})
    add("tool call name null", {"messages": [U, {"role": "assistant", "tool_calls": [call(None, {})]}]})
    add("tool call name missing", {"messages": [U, {"role": "assistant", "tool_calls": [{"function": {"arguments": {}}}]}]})
    add("tool call function missing", {"messages": [U, {"role": "assistant", "tool_calls": [{"id": "1"}]}]})
    add("tool call function null", {"messages": [U, {"role": "assistant", "tool_calls": [{"id": "1", "function": None, "name": "outer"}]}]})
    add("tool call function string", {"messages": [U, {"role": "assistant", "tool_calls": [{"id": "1", "function": "f"}]}]})
    add("tool call is a string", {"messages": [U, {"role": "assistant", "tool_calls": ["f"]}]})
    add("tool call is null", {"messages": [U, {"role": "assistant", "tool_calls": [None]}]})
    add("tool_calls empty list", {"messages": [U, {"role": "assistant", "content": "", "tool_calls": []}]})
    add("tool_calls null", {"messages": [U, {"role": "assistant", "content": "", "tool_calls": None}]})
    add("tool_calls number", {"messages": [U, {"role": "assistant", "tool_calls": 3}]})
    add("tool_calls string", {"messages": [U, {"role": "assistant", "tool_calls": "abc"}]})
    add("tool_calls empty string", {"messages": [U, {"role": "assistant", "tool_calls": ""}]})
    add("tool_calls dict", {"messages": [U, {"role": "assistant", "tool_calls": {"name": "f"}}]})
    add("tool_calls on user ignored", {"messages": [{"role": "user", "content": "x", "tool_calls": [call("f", {})]}]})
    add("tool name special chars", {"messages": [U, {"role": "assistant", "tool_calls": [call("we\"ird\\né\n>", {"k\"\n>": "v"})]}]})
    add("second call bad after first good", {"messages": [U, {"role": "assistant", "tool_calls": [call("f", {"a": 1}), call("g", "{\"x\": 1}")]}]})

    # --- content shapes ----------------------------------------------------------------------
    add("assistant empty content", {"messages": [U, {"role": "assistant", "content": ""}]})
    add("assistant null content", {"messages": [U, {"role": "assistant", "content": None}]})
    add("assistant no content key", {"messages": [U, {"role": "assistant"}]})
    add("user empty content", {"messages": [{"role": "user", "content": ""}], **G})
    add("user null content", {"messages": [{"role": "user", "content": None}]})
    add("user no content", {"messages": [{"role": "user"}]})
    add("system empty content", {"messages": [{"role": "system", "content": ""}, U]})
    add("content parts text", {"messages": [{"role": "user", "content": [{"type": "text", "text": " one"}, {"type": "text", "text": "two "}]}]})
    add("content parts text values", {"messages": [{"role": "user", "content": [
        {"text": "untyped"}, {"type": "text", "text": 5}, {"type": "text", "text": None}, {"type": "text", "text": 2.5}, {"type": "text", "text": True},
        {"type": "other", "text": "typed other"}, "a text string", "context", ["text"], ["text", 1]]}]})
    add("content part text list", {"messages": [{"role": "user", "content": [{"type": "text", "text": ["a"]}]}]})
    add("content part text dict", {"messages": [{"role": "user", "content": [{"type": "text", "text": {"a": 1}}]}]})
    add("content part falsy texts", {"messages": [{"role": "user", "content": [{"type": "text", "text": t} for t in (0, 0.0, False, "", [], {}, None, 7, -1.5, True, " ")]}]})
    add("audio parts", {"messages": [{"role": "user", "content": [{"type": "audio", "audio": "a"}, {"type": "audio_url"}, {"type": "video_url"}, {"type": "image_url"}]}]})
    add("part type list", {"messages": [{"role": "user", "content": [{"type": ["text"]}]}]})
    add("part type number", {"messages": [{"role": "user", "content": [{"type": 1.0, "text": "x"}]}]})
    add("system and developer anywhere", {"messages": [U, {"role": "developer", "content": " dev "}, A, {"role": "system", "content": [{"type": "text", "text": "late"}]}, U], **G})
    add("system only, empty", {"messages": [{"role": "system", "content": ""}], **G})
    add("role list", {"messages": [{"role": ["user", 1], "content": "x"}]})
    add("role dict", {"messages": [{"role": {"a": None}, "content": "x"}]})
    add("tool spec variants", {"messages": [U], "tools": [WEATHER, {"function": {"name": "nofn"}}, {"type": "function", "name": "flat"}, {"type": "other", "function": {"name": "o"}},
                                                           {"type": "function", "function": None, "x": 1}, {}]})
    for bad in ("f", 5, None, True, 1.5, [], [1, "a", {"b": None}], "it's"):
        add(f"tool spec {bad!r}", {"messages": [U], "tools": [WEATHER, bad]})
    add("tool call name values", {"messages": [U, {"role": "assistant", "tool_calls": [call(5, {}), call(None, {}), call(1.5, {}), call(True, {}), call(["n"], {}), call({"n": 1}, {}),
                                                                                         {"function": {"arguments": {}}}, {"id": "1"}, {"function": None, "name": "outer", "arguments": {"o": 1}},
                                                                                         {"function": "f", "name": "outer2"}]}]})
    add("content part without text", {"messages": [{"role": "user", "content": [{"type": "text"}]}]})
    add("content part empty dict", {"messages": [{"role": "user", "content": [{}]}]})
    add("content part plain string", {"messages": [{"role": "user", "content": ["hello"]}]})
    add("content part number", {"messages": [{"role": "user", "content": [7]}]})
    add("content part null", {"messages": [{"role": "user", "content": [None]}]})
    add("content part bool", {"messages": [{"role": "user", "content": [True]}]})
    add("content part empty list", {"messages": [{"role": "user", "content": [[]]}]})
    add("content parts for system and tool", {"messages": [
        {"role": "system", "content": [{"type": "text", "text": "sys"}]}, U, {"role": "tool", "name": "t", "content": [{"type": "text", "text": "res"}, {"text": "more"}]}]})
    add("content parts for assistant with tools", {"messages": [U, {"role": "assistant", "content": [{"type": "text", "text": "a"}], "tool_calls": [call("f", {})]}]})
    add("content empty list", {"messages": [{"role": "user", "content": []}]})
    for c in [{"k1": 1}, {}, 5, 0, True, False, 1.5]:
        add(f"content {c!r}", {"messages": [{"role": "user", "content": c}]})
        add(f"system content {c!r}", {"messages": [{"role": "system", "content": c}, U]})
    vision = [{"type": "text", "text": "look "}, {"type": "image", "image": "x"}, {"type": "image_url", "image_url": {"url": "data:x"}}, {"image": "y"},
              {"type": "image"}, {"type": "video", "video": "v"}, {"video": "w"}, {"type": "video"}, "an image string", "a video string"]
    add("vision parts", {"messages": [{"role": "user", "content": vision[:3] + vision[4:6] + vision[7:]}, A, {"role": "user", "content": vision[:3] + vision[5:6]}], **G})
    add("vision parts without type", {"messages": [{"role": "user", "content": vision}], **G})
    add("image in system", {"messages": [{"role": "system", "content": [{"type": "image"}]}, U]})
    add("video in system", {"messages": [{"role": "system", "content": [{"type": "video"}]}, U]})
    add("image in second system", {"messages": [S, {"role": "developer", "content": [{"text": "ok"}, {"image_url": 1}]}, U]})
    add("image for assistant and tool", {"messages": [U, {"role": "assistant", "content": [{"type": "image"}]}, {"role": "tool", "content": [{"type": "video"}]}]})
    add("unknown part type", {"messages": [{"role": "user", "content": [{"type": "audio"}]}]})

    # --- role errors and error precedence ----------------------------------------------------
    for role in ["function", "", "User", 5, 1.5, None, True, ["user"]]:
        add(f"role {role!r}", {"messages": [U, {"role": role, "content": "x"}]})
    add("role missing", {"messages": [{"content": "x"}]})
    add("message is a string", {"messages": ["hello"]})
    add("message is null", {"messages": [None]})
    add("message is a list", {"messages": [["user"]]})
    add("message is empty dict before tool", {"messages": [{}, {"role": "tool", "content": "x"}]})
    add("error after valid output", {"messages": [S, U, A, {"role": "nope"}]})
    add("effort error precedes role error", {"messages": [U, {"role": "nope"}], "reasoning_effort": "bogus"})
    add("system content error precedes effort error", {"messages": [{"role": "system", "content": 5}], "reasoning_effort": "bogus"})
    add("content error precedes role error", {"messages": [{"role": "nope", "content": 5}]})
    add("last-query scan error precedes main loop error", {"messages": [{"role": "nope"}, {"role": "user", "content": [{}]}]})
    add("scan stops at the last real query", {"messages": [{"role": "user", "content": 5}, {"role": "nope"}, U]})
    return cases


def fuzz(n, seed):
    rnd = random.Random(seed)
    strings = ["", "x", "Hello", " spaced ", "éè 日本 \U0001F600", "a\"b\\c\nd\te", "<|im_end|>", "0", "user", "f", "g", "\n\nlead", "trail\n\n",
               "<tool_response>\nr\n</tool_response>", " <tool_response>x", "some text", "an image", "video", " nbsp　"]
    scalars = strings + [None, True, False, 0, 1, -3, 0.0, 0.5, 1.0, 2.5e-07, 1e+30, 12345678901234]

    def value(depth=0):
        r = rnd.random()
        if depth > 2 or r < 0.55:
            return rnd.choice(scalars)
        if r < 0.78:
            return [value(depth + 1) for _ in range(rnd.randint(0, 3))]
        return {rnd.choice(["a", "b", "B", "_", "é", "k1", "zz", "10", "9", ""]): value(depth + 1) for _ in range(rnd.randint(0, 4))}

    def maybe(d, key, gen, p=0.5):
        if rnd.random() < p:
            d[key] = gen()

    def tool():
        r = rnd.random()
        if r < 0.1:
            return value()
        fn = {}
        maybe(fn, "name", lambda: rnd.choice(["f", "g", "hé", 1]), 0.93)
        maybe(fn, "description", lambda: rnd.choice(strings + [None, 0, 2]))
        maybe(fn, "parameters", lambda: rnd.choice([value(), {"type": "object", "properties": value(1)}]))
        t = {"function": fn} if rnd.random() < 0.75 else fn
        maybe(t, "type", lambda: rnd.choice(["function", "", None, "custom"]))
        return t

    def tool_call():
        r = rnd.random()
        if r < 0.04:
            return rnd.choice(["f", None, 3, [], {}])
        fn = {}
        maybe(fn, "name", lambda: rnd.choice(["f", "g", "get_weather", "über", "", 3, None]), 0.95)
        maybe(fn, "arguments", lambda: rnd.choice([{}, value(), {"q": value(), "A": value(), "a": value()}, "{\"a\": 1}", "", " ", None, [], [1], 0]), 0.85)
        if rnd.random() < 0.1:
            return fn
        tc = {}
        maybe(tc, "function", lambda: rnd.choice([fn, fn, fn, fn, fn, fn, fn, fn, None, "f"]), 0.96)
        maybe(tc, "id", lambda: rnd.choice(["1", "2", "3", 1, None]), 0.8)
        return tc

    def part():
        r = rnd.random()
        if r < 0.15:
            return rnd.choice(strings)
        if r < 0.19:
            return rnd.choice([None, 3, True, [], ["text"], ["image", 1], {}])
        p = {}
        maybe(p, "type", lambda: rnd.choice(["text", "text", "text", "text", "text", "image", "image_url", "video", "video_url", "audio", "", None, 1]), 0.85)
        maybe(p, "text", lambda: rnd.choice(strings + [None, 4, 1.5, False, 0, ["a", 1], {"k": "it's"}]), 0.8)
        maybe(p, rnd.choice(["image", "image_url", "video"]), lambda: rnd.choice(["u", None, {"url": "x"}]), 0.07)
        return p

    def content():
        r = rnd.random()
        if r < 0.6:
            return rnd.choice(strings)
        if r < 0.7:
            return None
        if r < 0.95:
            return [part() for _ in range(rnd.randint(0, 3))]
        return rnd.choice([0, 1, True, False, {}, {"k": 1}])

    def message(role=None):
        if role is None:
            role = rnd.choices(["user", "assistant", "system", "developer", "tool", "other", None], weights=[30, 30, 5, 2, 25, 2, 1])[0]
        m = {"role": role}
        if rnd.random() < 0.01:
            return rnd.choice(["str", None, [], {}, 5])
        maybe(m, "content", content, 0.9)
        if role == "assistant":
            maybe(m, "reasoning_content", lambda: rnd.choice(strings + [None, 3, [part() for _ in range(rnd.randint(0, 3))], {"a": 1}]), 0.4)
            maybe(m, "reasoning", lambda: rnd.choice(strings + [None, [part() for _ in range(rnd.randint(0, 2))]]), 0.3)
            maybe(m, "tool_calls", lambda: rnd.choice([[tool_call() for _ in range(rnd.randint(0, 3))], None, [], "x", 2, {"a": 1}]), 0.5)
        elif role == "tool":
            maybe(m, "name", lambda: rnd.choice(["f", "g", "", None]), 0.4)
            maybe(m, "tool_call_id", lambda: rnd.choice(["1", "2", "3", 1, "", None]), 0.7)
        return m

    # --- well-formed conversations (most of these render) --------------------------------------
    texts = [x for x in strings if x] + ["Line one.\nLine two.", "Why?", "{\"a\": 1}", "done.", "  indented\n"]

    def clean_content(allow_empty=False):
        r = rnd.random()
        if r < 0.75:
            return rnd.choice(texts + ([""] if allow_empty else []))
        if r < 0.8 and allow_empty:
            return None
        return [{"type": "text", "text": rnd.choice(texts)} for _ in range(rnd.randint(1, 3))]

    def clean_args():
        return {rnd.choice(["city", "n", "q", "opts", "flag", "é", "x_1"]): value(1) for _ in range(rnd.randint(0, 4))}

    def clean_tool():
        props = {k: {"type": rnd.choice(["string", "integer", "number", "boolean", "object", "array"]), "description": rnd.choice(texts)}
                 for k in rnd.sample(["city", "n", "q", "opts", "flag"], rnd.randint(0, 4))}
        return {"type": "function", "function": {"name": rnd.choice(["get_weather", "search", "run", "f"]), "description": rnd.choice(texts),
                                                 "parameters": {"type": "object", "properties": props, "required": list(props)[:1]}}}

    def clean_conversation():
        msgs = [{"role": rnd.choice(["system", "system", "developer"]), "content": clean_content()} for _ in range(rnd.choice([0, 1, 1, 2]))]
        for _ in range(rnd.randint(1, 4)):
            msgs.append({"role": "user", "content": clean_content()})
            if rnd.random() < 0.15:
                break
            for _ in range(rnd.choice([0, 0, 1, 2])):   # tool rounds
                m = {"role": "assistant", "content": clean_content(True),
                     "tool_calls": [call(rnd.choice(["get_weather", "search", "run"]), rnd.choice([clean_args(), json.dumps(clean_args())]), f"c{k}")
                                    for k in range(rnd.randint(1, 3))]}
                maybe(m, rnd.choice(["reasoning_content", "reasoning"]), lambda: rnd.choice(texts))
                msgs.append(m)
                results = [{"role": "tool", "tool_call_id": tc["id"], "content": clean_content(True)} for tc in m["tool_calls"]]
                if rnd.random() < 0.5:
                    rnd.shuffle(results)       # the template puts them back in call order ...
                if rnd.random() < 0.1:
                    del rnd.choice(results)["tool_call_id"]   # ... unless one cannot be matched
                msgs += results
                if rnd.random() < 0.2:
                    msgs.append({"role": "user", "content": "<tool_response>\n" + rnd.choice(texts) + "\n</tool_response>"})
            m = {"role": "assistant", "content": clean_content(True)}
            maybe(m, rnd.choice(["reasoning_content", "reasoning"]), lambda: rnd.choice(texts))
            msgs.append(m)
        if rnd.random() < 0.6:
            while msgs and msgs[-1]["role"] == "assistant":
                msgs.pop()
        return msgs

    cases = []
    for i in range(n):
        if i % 2 == 0:
            req = {"messages": clean_conversation()}
            maybe(req, "tools", lambda: [clean_tool() for _ in range(rnd.randint(1, 3))], 0.5)
            maybe(req, "reasoning_effort", lambda: rnd.choice(["none", "off", "minimal", "low", "medium", "high", "xhigh", "max"]), 0.4)
            maybe(req, "enable_thinking", lambda: rnd.choice([True, True, True, False]), 0.3)
            maybe(req, "preserve_thinking", lambda: rnd.choice([True, False, False]), 0.4)
            maybe(req, "add_generation_prompt", lambda: rnd.choice([True, True, False]), 0.5)
            maybe(req, "tool_choice", lambda: rnd.choice(["none", "auto"]), 0.1)
            maybe(req, "chat_template_kwargs", lambda: rnd.choice([{"enable_thinking": False}, {"reasoning_effort": "low", "preserve_thinking": False}]), 0.1)
            cases.append({"name": f"fuzz {i} (well-formed)", "request": req, "canonicalize": True})
            continue
        msgs = [message(rnd.choice(["system", "developer"])) for _ in range(rnd.choice([0, 0, 0, 1, 1, 2]))]
        msgs += [message() for _ in range(rnd.randint(0, 6))]
        req = {"messages": msgs}
        maybe(req, "tools", lambda: rnd.choice([[tool() for _ in range(rnd.randint(0, 3))]] * 8 + [None, "s", {"a": 1}, 3]), 0.4)
        maybe(req, "reasoning_effort", lambda: rnd.choice(["none", "off", "off", "minimal", "low", "low", "medium", "high", "high", "xhigh", "max", "x", 0, 0.3, 1, None, True]), 0.4)
        maybe(req, "enable_thinking", lambda: rnd.choice([True, True, False, False, None, 0, 1, "true"]), 0.4)
        maybe(req, "preserve_thinking", lambda: rnd.choice([True, False, False, False, None, 0, 1]), 0.4)
        maybe(req, "add_generation_prompt", lambda: rnd.choice([True, True, True, False, None, 1, 0]), 0.7)
        maybe(req, "tool_choice", lambda: rnd.choice(["none", "auto"]), 0.2)
        maybe(req, "thinking", lambda: rnd.choice([{"type": "disabled"}, {"type": "enabled"}, {"type": "x"}, None, "disabled"]), 0.1)
        maybe(req, "chat_template_kwargs", lambda: rnd.choice([{"enable_thinking": False}, {"reasoning_effort": "low", "preserve_thinking": False}, {}, None, 5]), 0.15)
        cases.append({"name": f"fuzz {i}", "request": req, "canonicalize": rnd.random() < 0.6})
    return cases


def build():
    srcs = [os.path.join(HERE, "chat_test.cpp"), os.path.join(ROOT, "src", "chat.cpp")]
    if os.path.exists(BIN) and all(os.path.getmtime(BIN) > os.path.getmtime(s) for s in srcs + [os.path.join(ROOT, "src", "chat.h")]):
        return
    os.makedirs(os.path.dirname(BIN), exist_ok=True)
    # chat.cpp references qw::Tokenizer only from the output parser; a stub translation unit is not
    # needed because chat_test.cpp never instantiates the parser (dead-stripped).
    cmd = ["clang++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-I" + os.path.join(ROOT, "vendor"), "-Wl,-dead_strip",
           "-Wl,-undefined,dynamic_lookup", "-o", BIN] + srcs
    subprocess.check_call(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuzz", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--verbose-fuzz", action="store_true", help="with -v: also print the fuzz cases")
    args = ap.parse_args()

    build()
    cases = handwritten() + fuzz(args.fuzz, args.seed)
    cases_path = os.path.join(HERE, "bin", "chat_cases.json")
    with open(cases_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False)

    ref = json.loads(subprocess.check_output([sys.executable, os.path.join(HERE, "chat_ref.py"), cases_path]))
    got = json.loads(subprocess.check_output([BIN, cases_path]))
    assert len(ref) == len(got) == len(cases)

    bad = n_ok = n_raised = n_other = 0
    for c, r, g in zip(cases, ref, got):
        same = r["ok"] == g["ok"]
        if same and r["ok"]:
            same = r["text"] == g["text"]
            n_ok += 1
        elif same:
            same = r["raised"] == g["raised"] and (not r["raised"] or r["message"] == g["message"])
            n_raised += r["raised"]
            n_other += not r["raised"]
        if args.verbose and same and (not c["name"].startswith("fuzz") or args.verbose_fuzz):
            print(f"ok   {c['name']}: {(r.get('text') or r.get('message'))!r}")
        if not same:
            bad += 1
            if bad <= 15:
                print(f"MISMATCH {c['name']}\n  request: {json.dumps(c['request'], ensure_ascii=False)}\n  canon:   {c['canonicalize']}\n  jinja:   {r}\n  c++:     {g}")
    print(f"{len(cases)} cases ({len(cases) - args.fuzz} hand-written, {args.fuzz} fuzz): {n_ok} rendered, "
          f"{n_raised} raise_exception, {n_other} other errors; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
