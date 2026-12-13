#include "chat.h"

#include "tokenizer.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include <nlohmann/json.hpp>

namespace qw {

// ---------------------------------------------------------------------------------------------
// Python-compatible formatting
// ---------------------------------------------------------------------------------------------

std::string py_float_repr(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
    if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";

    // shortest round-trip digits, as "[-]d[.ddd]e[+-]XX"
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
    std::string_view s(buf, (size_t) (res.ptr - buf));
    std::string out;
    if (s[0] == '-') {
        out += '-';
        s.remove_prefix(1);
    }
    size_t epos = s.find('e');
    std::string digits;
    for (char c : s.substr(0, epos)) {
        if (c != '.') digits += c;
    }
    int exp10 = 0;
    {
        std::string_view e = s.substr(epos + 1);
        if (!e.empty() && e[0] == '+') e.remove_prefix(1);
        std::from_chars(e.data(), e.data() + e.size(), exp10);
    }
    int nd = (int) digits.size();
    int decpt = exp10 + 1;   // value = 0.DIGITS * 10^decpt
    if (decpt > -4 && decpt <= 16) {
        if (decpt <= 0) {
            out += "0.";
            out.append((size_t) -decpt, '0');
            out += digits;
        } else if (decpt >= nd) {
            out += digits;
            out.append((size_t) (decpt - nd), '0');
            out += ".0";
        } else {
            out.append(digits, 0, (size_t) decpt);
            out += '.';
            out.append(digits, (size_t) decpt, std::string::npos);
        }
    } else {
        out += digits[0];
        if (nd > 1) {
            out += '.';
            out.append(digits, 1, std::string::npos);
        }
        out += 'e';
        out += exp10 < 0 ? '-' : '+';
        int a = std::abs(exp10);
        if (a < 10) out += '0';
        out += std::to_string(a);
    }
    return out;
}

namespace {

void py_json_string(const std::string & s, std::string & out) {
    static const char * hex = "0123456789abcdef";
    out += '"';
    size_t run = 0;
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char) s[i];
        const char * esc = nullptr;
        char ubuf[7];
        switch (c) {
            case '"': esc = "\\\""; break;
            case '\\': esc = "\\\\"; break;
            case '\n': esc = "\\n"; break;
            case '\r': esc = "\\r"; break;
            case '\t': esc = "\\t"; break;
            case '\b': esc = "\\b"; break;
            case '\f': esc = "\\f"; break;
            default:
                if (c < 0x20) {
                    ubuf[0] = '\\'; ubuf[1] = 'u'; ubuf[2] = '0'; ubuf[3] = '0';
                    ubuf[4] = hex[c >> 4]; ubuf[5] = hex[c & 15]; ubuf[6] = 0;
                    esc = ubuf;
                }
        }
        if (esc) {
            out.append(s, run, i - run);
            out += esc;
            run = i + 1;
        }
    }
    out.append(s, run, std::string::npos);
    out += '"';
}

void py_json_number(const ojson & v, std::string & out) {
    if (v.is_number_unsigned()) out += std::to_string(v.get<uint64_t>());
    else if (v.is_number_integer()) out += std::to_string(v.get<int64_t>());
    else out += py_float_repr(v.get<double>());
}

void py_json_write(const ojson & v, bool sort_keys, const char * item_sep, const char * key_sep, std::string & out) {
    switch (v.type()) {
        case ojson::value_t::null: out += "null"; break;
        case ojson::value_t::boolean: out += v.get<bool>() ? "true" : "false"; break;
        case ojson::value_t::string: py_json_string(v.get_ref<const std::string &>(), out); break;
        case ojson::value_t::number_integer:
        case ojson::value_t::number_unsigned:
        case ojson::value_t::number_float: py_json_number(v, out); break;
        case ojson::value_t::array: {
            out += '[';
            bool first = true;
            for (const auto & e : v) {
                if (!first) out += item_sep;
                first = false;
                py_json_write(e, sort_keys, item_sep, key_sep, out);
            }
            out += ']';
            break;
        }
        case ojson::value_t::object: {
            out += '{';
            bool first = true;
            auto put = [&](const std::string & k, const ojson & val) {
                if (!first) out += item_sep;
                first = false;
                py_json_string(k, out);
                out += key_sep;
                py_json_write(val, sort_keys, item_sep, key_sep, out);
            };
            if (sort_keys) {
                // Python compares str by code point, which is byte order in UTF-8.
                std::vector<std::pair<const std::string *, const ojson *>> items;
                items.reserve(v.size());
                for (auto it = v.begin(); it != v.end(); ++it) items.emplace_back(&it.key(), &it.value());
                std::stable_sort(items.begin(), items.end(), [](const auto & a, const auto & b) { return *a.first < *b.first; });
                for (const auto & kv : items) put(*kv.first, *kv.second);
            } else {
                for (auto it = v.begin(); it != v.end(); ++it) put(it.key(), it.value());
            }
            out += '}';
            break;
        }
        default: throw ChatError("value is not JSON serializable", false);
    }
}

// --- Jinja value model: a `const ojson *` where nullptr means Undefined --------------------------

using Val = const ojson *;

Val attr(Val v, const char * key) {
    if (!v || !v->is_object()) return nullptr;
    auto it = v->find(key);
    return it == v->end() ? nullptr : &*it;
}

bool truthy(Val v) {
    if (!v) return false;
    switch (v->type()) {
        case ojson::value_t::null: return false;
        case ojson::value_t::boolean: return v->get<bool>();
        case ojson::value_t::number_integer: return v->get<int64_t>() != 0;
        case ojson::value_t::number_unsigned: return v->get<uint64_t>() != 0;
        case ojson::value_t::number_float: return v->get<double>() != 0.0;
        case ojson::value_t::string: return !v->get_ref<const std::string &>().empty();
        case ojson::value_t::array:
        case ojson::value_t::object: return !v->empty();
        default: return false;
    }
}

bool is_str(Val v) { return v && v->is_string(); }

bool str_eq(Val v, std::string_view s) { return is_str(v) && v->get_ref<const std::string &>() == s; }

// Iterate like Jinja's `for x in v`: lists yield items, dicts yield keys, strings yield characters.
template <typename F> void for_each_item(Val v, F && f) {
    if (!v) return;   // iterating Undefined yields nothing
    if (v->is_array()) {
        for (const auto & e : *v) f(e);
    } else if (v->is_object()) {
        for (auto it = v->begin(); it != v->end(); ++it) {
            ojson k = it.key();
            f(k);
        }
    } else if (v->is_string()) {
        const std::string & s = v->get_ref<const std::string &>();
        for (size_t i = 0; i < s.size();) {
            size_t n = 1;
            while (i + n < s.size() && ((unsigned char) s[i + n] & 0xC0) == 0x80) n++;
            ojson ch = s.substr(i, n);
            f(ch);
            i += n;
        }
    } else {
        throw ChatError("value is not iterable", false);
    }
}

// Python str.strip(): whitespace per str.isspace()
std::string py_strip(const std::string & s) {
    auto ws_len_at = [&](size_t i) -> size_t {   // length of a whitespace char starting at i, or 0
        unsigned char c = (unsigned char) s[i];
        if (c == ' ' || (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x1F)) return 1;
        if (c == 0xC2 && i + 1 < s.size()) {
            unsigned char d = (unsigned char) s[i + 1];
            return (d == 0x85 || d == 0xA0) ? 2 : 0;
        }
        if (i + 2 < s.size()) {
            unsigned char d = (unsigned char) s[i + 1], e = (unsigned char) s[i + 2];
            uint32_t cp = 0;
            if ((c & 0xF0) == 0xE0) cp = ((uint32_t) (c & 0x0F) << 12) | ((uint32_t) (d & 0x3F) << 6) | (e & 0x3F);
            if (cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
                cp == 0x205F || cp == 0x3000)
                return 3;
        }
        return 0;
    };
    size_t b = 0;
    while (b < s.size()) {
        size_t n = ws_len_at(b);
        if (!n) break;
        b += n;
    }
    size_t e = s.size();
    while (e > b) {
        // step back one code point
        size_t p = e - 1;
        while (p > b && ((unsigned char) s[p] & 0xC0) == 0x80) p--;
        size_t n = ws_len_at(p);
        if (!n || p + n != e) break;
        e = p;
    }
    return s.substr(b, e - b);
}

struct Out {
    std::vector<PromptPart> parts;
    void add(std::string_view s, bool is_input) {
        if (s.empty()) return;
        if (!parts.empty() && !parts.back().image && parts.back().is_input == is_input) parts.back().text.append(s);
        else parts.push_back({std::string(s), is_input, nullptr});
    }
    void image(const ojson * item) { parts.push_back({"<|image_pad|>", false, item}); }
    void lit(std::string_view s) { add(s, false); }
    void in(std::string_view s) { add(s, true); }
    void append(Out && o) {
        for (auto & p : o.parts) {
            if (p.image) parts.push_back(std::move(p));
            else add(p.text, p.is_input);
        }
    }
};

// str.isprintable() for one code point, approximately: the control, format, separator, surrogate, private-use
// and non-character ranges are listed; unassigned code points are treated as printable (Python needs the full
// Unicode database for those).  Only used for Python repr() text in error messages and odd request shapes.
bool py_isprintable(uint32_t cp) {
    if (cp < 0x20) return false;
    if (cp < 0x7F) return true;
    static const uint32_t ranges[][2] = {
        {0x7F, 0xA0},       {0xAD, 0xAD},       {0x600, 0x605},     {0x61C, 0x61C},     {0x6DD, 0x6DD},     {0x70F, 0x70F},
        {0x890, 0x891},     {0x8E2, 0x8E2},     {0x1680, 0x1680},   {0x180E, 0x180E},   {0x2000, 0x200F},   {0x2028, 0x202F},
        {0x205F, 0x2064},   {0x2066, 0x206F},   {0x3000, 0x3000},   {0xD800, 0xF8FF},   {0xFDD0, 0xFDEF},   {0xFEFF, 0xFEFF},
        {0xFFF9, 0xFFFB},   {0xFFFE, 0xFFFF},   {0x110BD, 0x110BD}, {0x110CD, 0x110CD}, {0x13430, 0x1343F}, {0x1BCA0, 0x1BCA3},
        {0x1D173, 0x1D17A}, {0xE0001, 0xE0001}, {0xE0020, 0xE007F}, {0xF0000, 0x10FFFF},
    };
    for (const auto & r : ranges) {
        if (cp >= r[0] && cp <= r[1]) return false;
    }
    return (cp & 0xFFFE) != 0xFFFE;
}

// repr() of a Python value built from JSON.
void py_repr_write(const ojson & v, std::string & out) {
    switch (v.type()) {
        case ojson::value_t::null: out += "None"; break;
        case ojson::value_t::boolean: out += v.get<bool>() ? "True" : "False"; break;
        case ojson::value_t::number_integer:
        case ojson::value_t::number_unsigned:
        case ojson::value_t::number_float: py_json_number(v, out); break;
        case ojson::value_t::string: {
            const std::string & s = v.get_ref<const std::string &>();
            const char quote = (s.find('\'') != std::string::npos && s.find('"') == std::string::npos) ? '"' : '\'';
            out += quote;
            for (size_t i = 0; i < s.size();) {
                const unsigned char c = (unsigned char) s[i];
                size_t n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
                if (i + n > s.size()) n = 1;
                uint32_t cp = c;
                if (n == 2) cp = ((uint32_t) (c & 0x1F) << 6) | ((unsigned char) s[i + 1] & 0x3F);
                else if (n == 3) cp = ((uint32_t) (c & 0x0F) << 12) | ((uint32_t) ((unsigned char) s[i + 1] & 0x3F) << 6) | ((unsigned char) s[i + 2] & 0x3F);
                else if (n == 4)
                    cp = ((uint32_t) (c & 0x07) << 18) | ((uint32_t) ((unsigned char) s[i + 1] & 0x3F) << 12) |
                         ((uint32_t) ((unsigned char) s[i + 2] & 0x3F) << 6) | ((unsigned char) s[i + 3] & 0x3F);
                char buf[12];
                if (cp == (unsigned char) quote || cp == '\\') {
                    out += '\\';
                    out += (char) cp;
                } else if (cp == '\n') {
                    out += "\\n";
                } else if (cp == '\r') {
                    out += "\\r";
                } else if (cp == '\t') {
                    out += "\\t";
                } else if (py_isprintable(cp)) {
                    out.append(s, i, n);
                } else {
                    if (cp < 0x100) snprintf(buf, sizeof(buf), "\\x%02x", cp);
                    else if (cp < 0x10000) snprintf(buf, sizeof(buf), "\\u%04x", cp);
                    else snprintf(buf, sizeof(buf), "\\U%08x", cp);
                    out += buf;
                }
                i += n;
            }
            out += quote;
            break;
        }
        case ojson::value_t::array: {
            out += '[';
            bool first = true;
            for (const auto & e : v) {
                if (!first) out += ", ";
                first = false;
                py_repr_write(e, out);
            }
            out += ']';
            break;
        }
        case ojson::value_t::object: {
            out += '{';
            bool first = true;
            for (auto it = v.begin(); it != v.end(); ++it) {
                if (!first) out += ", ";
                first = false;
                py_repr_write(ojson(it.key()), out);
                out += ": ";
                py_repr_write(it.value(), out);
            }
            out += '}';
            break;
        }
        default: throw ChatError("value has no Python representation", false);
    }
}

// str(x), as used by `~`, `| string` and `{{ x }}`: strings as they are, everything else as repr().
// Undefined and (for convenience: `.get()` of a missing key) nullptr render as "None".
std::string py_str(Val v) {
    if (!v) return "None";
    if (v->is_string()) return v->get<std::string>();
    std::string s;
    py_repr_write(*v, s);
    return s;
}

bool is_none(Val v) { return !v || v->is_null(); }   // `.get(key)` of a missing key is None as well

const char * const kImage = "<|vision_start|><|image_pad|><|vision_end|>";
const char * const kVideo = "<|vision_start|><|video_pad|><|vision_end|>";
const char * const kAudio = "<|audio_start|><|audio_pad|><|audio_end|>";

// Calling `.get()` on something that is not a dict: Jinja raises UndefinedError.
const ojson & as_mapping(const ojson & v, const char * what) {
    if (!v.is_object()) throw ChatError(std::string(what) + " must be an object", false);
    return v;
}

// an image placeholder in rendered content: its byte offset and the content part it stands for
struct MediaRef {
    size_t off;
    const ojson * item;
};
struct Media {
    std::vector<MediaRef> images;   // of the content rendered last
    bool has_av = false;            // a video or audio placeholder was rendered
    bool stray_image = false;
};

// {%- macro render_content(content) -%}
std::string render_content(Val content, Media & media) {
    media.images.clear();
    std::string out;
    if (is_none(content)) return out;
    if (content->is_string()) return content->get<std::string>();
    if (!content->is_array()) return py_json_dumps(*content, false, false);   // {{- content | tojson -}}
    for (const auto & item : *content) {
        if (item.is_string()) {
            out += item.get_ref<const std::string &>();
            continue;
        }
        Val type = attr(&as_mapping(item, "content part"), "type");
        if (str_eq(type, "text")) {
            // {{- item.get('text', '') | default('', true) -}}: nothing for a falsy value, else str() of it
            Val text = attr(&item, "text");
            if (truthy(text)) out += py_str(text);
        } else if (str_eq(type, "image") || str_eq(type, "image_url")) {
            media.images.push_back({out.size(), &item});
            out += kImage;
        } else if (str_eq(type, "video") || str_eq(type, "video_url")) {
            out += kVideo;
            media.has_av = true;
        } else if (str_eq(type, "audio") || str_eq(type, "audio_url")) {
            out += kAudio;
            media.has_av = true;
        } else {
            throw ChatError("Unexpected content part type " + py_str(type) +
                            ". Supported types are text, image, image_url, video, video_url, audio and audio_url.");
        }
    }
    return out;
}

// {%- macro render_reasoning(reasoning) -%}
std::string render_reasoning(Val reasoning) {
    std::string out;
    if (is_none(reasoning)) return out;
    if (reasoning->is_string()) return reasoning->get<std::string>();
    if (!reasoning->is_array()) return py_json_dumps(*reasoning, false, false);
    for (const auto & item : *reasoning) {
        if (item.is_string()) {
            out += item.get_ref<const std::string &>();
            continue;
        }
        Val type = attr(&as_mapping(item, "reasoning part"), "type");
        if (is_none(type) || str_eq(type, "text")) {
            Val text = attr(&item, "text");
            if (truthy(text)) out += py_str(text);
        } else {
            out += py_json_dumps(item, false, false);
        }
    }
    return out;
}

const char * const kToolsHead =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const char * const kToolsTail =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

// {%- macro render_tools(tools) -%}; `tools` is truthy
void render_tools(Val tools, Out & out) {
    out.lit(kToolsHead);
    auto bad_spec = [](Val tool) {
        throw ChatError("Unexpected tool spec " + py_str(tool) + ". Expected a function schema dict.");
    };
    if (!tools->is_array()) {
        // a string iterates as characters and a dict as keys, none of which is a mapping; anything else does not iterate
        for_each_item(tools, [&](const ojson & item) { bad_spec(&item); });
        return;
    }
    for (const auto & tool : *tools) {
        if (!tool.is_object()) bad_spec(&tool);
        Val fn = attr(&tool, "function");
        if (str_eq(attr(&tool, "type"), "function") && fn) {
            out.in(py_json_dumps(tool, /*sort_keys=*/false, /*compact=*/false));   // {{- tool | tojson -}}
        } else {
            ojson wrapped = ojson::object();
            wrapped["type"] = "function";
            wrapped["function"] = fn ? *fn : tool;
            out.in(py_json_dumps(wrapped, false, false));
        }
        out.lit("\n");
    }
    out.lit(kToolsTail);
}

// {%- macro render_tool_calls(tool_calls) -%}; `tool_calls` is truthy
void render_tool_calls(Val tool_calls, Out & out) {
    // iterating a string or a dict yields strings, which have no .get(); other values do not iterate
    if (!tool_calls->is_array()) throw ChatError("'tool_calls' must be an array", false);
    for (const auto & tool_call : *tool_calls) {
        Val fn = attr(&tool_call, "function");
        const ojson & call = (fn && fn->is_object()) ? *fn : as_mapping(tool_call, "tool call");
        auto name = call.find("name");
        Val arguments = attr(&call, "arguments");
        out.lit("<tool_call>\n<function=");
        if (name != call.end()) out.in(py_str(&*name));   // .get('name', '')
        out.lit(">\n");
        if (arguments && arguments->is_object()) {
            for (auto it = arguments->begin(); it != arguments->end(); ++it) {
                out.lit("<parameter=");
                out.in(it.key());
                out.lit(">\n");
                // strings verbatim, everything else as JSON
                if (it.value().is_string()) out.in(it.value().get_ref<const std::string &>());
                else out.in(py_json_dumps(it.value(), false, false));
                out.lit("\n</parameter>\n");
            }
        } else if (!is_none(arguments) && (!arguments->is_string() || !py_strip(arguments->get_ref<const std::string &>()).empty())) {
            throw ChatError("Unexpected argument types. Expected dict.");
        }
        out.lit("</function>\n</tool_call>");
    }
}

}  // namespace

std::string py_json_dumps(const ojson & v, bool sort_keys, bool compact) {
    std::string out;
    py_json_write(v, sort_keys, compact ? "," : ", ", compact ? ":" : ": ", out);
    return out;
}

// ---------------------------------------------------------------------------------------------
// Template port.  Comments quote the corresponding template lines.
// ---------------------------------------------------------------------------------------------

std::vector<PromptPart> render_chat_parts(const ojson & request, RenderInfo * info) {
    if (!request.is_object()) throw ChatError("request must be a JSON object", false);
    Val messages = attr(&request, "messages");
    Val tools = attr(&request, "tools");
    Val add_generation_prompt = attr(&request, "add_generation_prompt");
    Val enable_thinking = attr(&request, "enable_thinking");
    Val reasoning_effort = attr(&request, "reasoning_effort");
    Val preserve_thinking = attr(&request, "preserve_thinking");
    Out out;
    Media media;
    // message content: request text, except for the image placeholders the template wrote (the same characters
    // typed by the user stay text)
    auto emit_content = [&out, &media](const std::string & content) {
        const std::string_view c = content;
        size_t cur = 0;
        for (const MediaRef & m : media.images) {
            out.in(c.substr(cur, m.off - cur));
            out.lit("<|vision_start|>");
            out.image(m.item);
            out.lit("<|vision_end|>");
            cur = m.off + strlen(kImage);
        }
        out.in(c.substr(cur));
    };

    // {%- set enable_thinking = enable_thinking | default(none) -%}
    if (!is_none(enable_thinking) && !enable_thinking->is_boolean())
        throw ChatError("Unexpected enable_thinking " + py_str(enable_thinking) + ". Expected true, false or none.");
    // {%- set reasoning_effort = reasoning_effort | default(none) -%}
    std::string effort = "high";
    if (!is_none(reasoning_effort)) {
        if (reasoning_effort->is_string()) effort = reasoning_effort->get<std::string>();
        if (!reasoning_effort->is_string() || (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off"))
            throw ChatError("Unexpected reasoning effort " + py_str(reasoning_effort) + ". Supported efforts are xhigh, high, low and off.");
    }
    if (is_none(enable_thinking)) {
        // effort as given, 'high' by default
    } else if (enable_thinking->get<bool>()) {
        if (effort == "off") throw ChatError("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
    } else {
        if (!is_none(reasoning_effort) && effort != "off")
            throw ChatError("Conflicting thinking settings: enable_thinking=false with reasoning_effort=" + effort + ".");
        effort = "off";
    }
    // {%- set preserve_thinking = preserve_thinking | default(true) -%}; none also means true
    if (!is_none(preserve_thinking) && !preserve_thinking->is_boolean())
        throw ChatError("Unexpected preserve_thinking " + py_str(preserve_thinking) + ". Expected true, false or none.");
    const bool preserve = is_none(preserve_thinking) || preserve_thinking->get<bool>();

    // the system turn is always there: {{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}
    out.lit("<|im_start|>system\nReasoning effort is set to " + effort + ".");
    if (truthy(tools)) {
        out.lit("\n\n");
        render_tools(tools, out);
    }
    out.lit("<|im_end|>\n");

    // {%- for message in messages + [none] -%}: `messages` must be a list (an empty one is fine)
    if (!messages || !messages->is_array()) throw ChatError("'messages' must be an array", false);

    // "Sort text-only tool-result runs only when every explicit tool_call_id resolves": a run of consecutive tool
    // messages is put in the order of the preceding assistant message's tool_calls when all of them are text-only
    // and name a known call id; otherwise the run keeps its input order.  A null message ends a run and is dropped.
    struct Pending {
        long position;
        const ojson * message;
    };
    std::vector<const ojson *> ordered;
    std::vector<std::string> call_ids;
    std::vector<Pending> pending;
    bool unresolved = false;
    auto flush = [&]() {
        if (!unresolved) std::stable_sort(pending.begin(), pending.end(), [](const Pending & a, const Pending & b) { return a.position < b.position; });
        for (const Pending & p : pending) ordered.push_back(p.message);
        pending.clear();
        unresolved = false;
    };
    for (const auto & message : *messages) {
        if (message.is_null()) {
            flush();
            continue;
        }
        Val role = attr(&as_mapping(message, "message"), "role");
        if (!str_eq(role, "tool")) {
            flush();
            if (str_eq(role, "assistant")) {
                call_ids.clear();
                Val calls = attr(&message, "tool_calls");   // {%- for call in message.get('tool_calls') or [] -%}
                if (truthy(calls)) {
                    if (calls->is_array()) {
                        for (const auto & call : *calls) {
                            Val id = attr(&call, "id");
                            if (!is_none(id)) call_ids.push_back(py_str(id));   // call.id | string
                        }
                    } else if (!calls->is_string() && !calls->is_object()) {
                        throw ChatError("'tool_calls' must be an array", false);   // a number or true does not iterate
                    }
                }
            }
            ordered.push_back(&message);
        } else {
            // "Do not reorder media independently of the processor's already-collected inputs."
            Val content = attr(&message, "content");
            if (content && content->is_array()) {
                for (const auto & part : *content) {
                    if (!part.is_string() && !str_eq(attr(&part, "type"), "text")) unresolved = true;
                }
            } else if (!is_none(content) && !content->is_string()) {
                unresolved = true;
            }
            Val cid = attr(&message, "tool_call_id");
            long position = -1;
            if (!is_none(cid)) {
                const std::string id = py_str(cid);
                for (size_t k = 0; k < call_ids.size() && position < 0; k++) {
                    if (call_ids[k] == id) position = (long) k;
                }
            }
            if (position < 0) unresolved = true;
            pending.push_back({position, &message});
        }
    }
    flush();

    // "with preserve_thinking=false, reasoning survives only on and after the last user turn"
    long last_user = -1;
    if (!preserve) {
        for (size_t i = 0; i < ordered.size(); i++) {
            if (str_eq(attr(ordered[i], "role"), "user")) last_user = (long) i;
        }
    }

    for (size_t i = 0; i < ordered.size(); i++) {
        const ojson & message = *ordered[i];
        Val role = attr(&message, "role");
        const bool system = str_eq(role, "system") || str_eq(role, "developer");
        if (system || str_eq(role, "user")) {
            std::string content = render_content(attr(&message, "content"), media);
            out.lit(system ? "<|im_start|>system\n" : "<|im_start|>user\n");
            if (system) {
                if (!media.images.empty()) media.stray_image = true;
                out.in(content);
            } else {
                emit_content(content);
            }
            out.lit("<|im_end|>\n");
        } else if (str_eq(role, "assistant")) {
            std::string reasoning;
            if (!preserve && (long) i < last_user) {
                // dropped
            } else if (Val r = attr(&message, "reasoning_content")) {
                reasoning = py_strip(render_reasoning(r));
            } else if (Val r2 = attr(&message, "reasoning")) {
                reasoning = py_strip(render_reasoning(r2));
            }
            std::string content = py_strip(render_content(attr(&message, "content"), media));
            if (!media.images.empty()) media.stray_image = true;
            out.lit("<|im_start|>assistant\n<think>");
            out.in(reasoning);
            out.lit("</think>");
            out.in(content);
            Val tool_calls = attr(&message, "tool_calls");
            if (truthy(tool_calls)) render_tool_calls(tool_calls, out);
            out.lit("<|im_end|>\n");
        } else if (str_eq(role, "tool")) {
            std::string content = render_content(attr(&message, "content"), media);
            out.lit("<|im_start|>tool\n");
            emit_content(content);
            out.lit("\n<|im_end|>\n");
        } else {
            throw ChatError("Unexpected message role " + py_str(role) + ". Supported roles are system, developer, user, assistant and tool.");
        }
    }

    bool thinking_open = false;
    if (truthy(add_generation_prompt)) {
        out.lit("<|im_start|>assistant\n<think>");
        if (effort == "off") out.lit("</think>");
        else thinking_open = true;
    }
    if (info) {
        info->thinking_open = thinking_open;
        info->has_av = media.has_av;
        info->stray_image = media.stray_image;
    }
    return std::move(out.parts);
}

std::string render_chat(const ojson & request) {
    std::string s;
    for (const auto & p : render_chat_parts(request)) s += p.text;
    return s;
}

bool canonicalize_chat_request(ojson & request) {
    if (!request.is_object()) throw ChatError("request body must be a JSON object", false);

    auto msgs = request.find("messages");
    if (msgs != request.end() && msgs->is_array()) {
        for (auto & m : *msgs) {
            if (!m.is_object()) continue;
            auto tcs = m.find("tool_calls");
            if (tcs == m.end() || !tcs->is_array()) continue;
            for (auto & tc : *tcs) {
                if (!tc.is_object()) continue;
                ojson * fn = &tc;   // the template also accepts {name, arguments} without the "function" wrapper
                auto f = tc.find("function");
                if (f != tc.end()) {
                    if (!f->is_object()) continue;
                    fn = &*f;
                }
                auto args = fn->find("arguments");
                if (args == fn->end() || !args->is_string()) continue;
                const std::string & text = args->get_ref<const std::string &>();
                if (text.find_first_not_of(" \t\r\n") == std::string::npos) {
                    *args = ojson::object();
                    continue;
                }
                ojson parsed = ojson::parse(text, nullptr, /*allow_exceptions=*/false);
                if (parsed.is_discarded()) {
                    auto nm = fn->find("name");
                    std::string name = nm != fn->end() && nm->is_string() ? nm->get<std::string>() : std::string();
                    throw ChatError("tool call arguments for '" + name + "' are not valid JSON", false);
                }
                if (parsed.is_string()) throw ChatError("tool call arguments must be an object", false);
                *args = std::move(parsed);
            }
        }
    }

    // template variables may also arrive in chat_template_kwargs (llama.cpp / vLLM convention)
    auto kw = request.find("chat_template_kwargs");
    if (kw != request.end() && kw->is_object()) {
        const ojson kwargs = *kw;   // a copy: inserting into `request` invalidates iterators into it
        for (const char * key : {"enable_thinking", "reasoning_effort", "preserve_thinking"}) {
            auto v = kwargs.find(key);
            if (v != kwargs.end() && !request.contains(key)) request[key] = *v;
        }
    }

    // booleans: null means "not given"
    for (const char * key : {"enable_thinking", "preserve_thinking", "add_generation_prompt"}) {
        auto v = request.find(key);
        if (v == request.end()) continue;
        if (v->is_null()) request.erase(key);
        else if (!v->is_boolean()) throw ChatError(std::string("'") + key + "' must be a boolean", false);
    }
    if (!request.contains("add_generation_prompt")) request["add_generation_prompt"] = true;

    // Anthropic-style switch
    if (!request.contains("enable_thinking")) {
        auto th = request.find("thinking");
        if (th != request.end() && th->is_object()) {
            auto type = th->find("type");
            if (type != th->end() && type->is_string()) {
                const std::string t = type->get<std::string>();
                if (t == "disabled") request["enable_thinking"] = false;
                else if (t == "enabled") request["enable_thinking"] = true;
            }
        }
    }

    auto eff = request.find("reasoning_effort");
    if (eff != request.end()) {
        if (eff->is_null()) {
            request.erase("reasoning_effort");
        } else if (!eff->is_string()) {
            throw ChatError("'reasoning_effort' must be a string", false);
        } else {
            // OpenAI names -> the template's four levels (xhigh, high, low, off)
            const std::string e = eff->get<std::string>();
            if (e == "none") *eff = "off";
            else if (e == "minimal") *eff = "low";
            else if (e == "medium") *eff = "high";
            else if (e == "max") *eff = "xhigh";
        }
    }

    auto tc = request.find("tool_choice");
    if (tc != request.end() && tc->is_string() && tc->get_ref<const std::string &>() == "none") request.erase("tools");

    auto tools = request.find("tools");
    if (tools == request.end()) return false;
    if (tools->is_null()) return false;
    if (!tools->is_array()) throw ChatError("'tools' must be an array", false);
    return !tools->empty();
}

ToolParamKinds tool_param_kinds(const ojson & request) {
    ToolParamKinds kinds;
    Val tools = attr(&request, "tools");
    if (!tools || !tools->is_array()) return kinds;
    for (const auto & tool : *tools) {
        Val fn = attr(&tool, "function");
        if (!fn || !fn->is_object()) fn = &tool;
        Val name = attr(fn, "name");
        if (!is_str(name)) continue;
        auto & params = kinds[name->get_ref<const std::string &>()];
        Val props = attr(attr(fn, "parameters"), "properties");
        if (!props || !props->is_object()) continue;
        for (auto it = props->begin(); it != props->end(); ++it) {
            Val type = attr(&it.value(), "type");
            ParamKind kind = ParamKind::Unknown;
            if (is_str(type)) {
                kind = type->get_ref<const std::string &>() == "string" ? ParamKind::String : ParamKind::NonString;
            } else if (type && type->is_array() && !type->empty()) {
                bool any_string = false;
                for (const auto & t : *type) any_string = any_string || (t.is_string() && t.get_ref<const std::string &>() == "string");
                kind = !any_string ? ParamKind::NonString : type->size() == 1 ? ParamKind::String : ParamKind::Unknown;
            }
            params[it.key()] = kind;
        }
    }
    return kinds;
}

// ---------------------------------------------------------------------------------------------
// Output parser
// ---------------------------------------------------------------------------------------------

size_t utf8_complete_len(std::string_view s) {
    size_t n = s.size();
    // look at up to the last 3 bytes for the lead byte of an unfinished sequence
    for (size_t back = 1; back <= 3 && back <= n; back++) {
        unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) continue;   // continuation byte, keep looking for the lead
        size_t need = (c & 0x80) == 0 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        return need > back ? n - back : n;
    }
    return n;
}

namespace {

std::string random_call_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static const char alphabet[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string id = "call_";
    for (int i = 0; i < 24; i++) id += alphabet[rng() % 62];
    return id;
}

inline bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

std::string_view strip_ws(std::string_view s) {
    while (!s.empty() && is_ws(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_ws(s.back())) s.remove_suffix(1);
    return s;
}

struct ParsedCall {
    std::string name;
    ojson args;
};

ojson arg_value(std::string_view raw, ParamKind kind) {
    if (kind == ParamKind::String) return std::string(raw);
    ojson parsed = ojson::parse(raw.begin(), raw.end(), nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded()) return std::string(raw);
    if (parsed.is_string() && kind != ParamKind::NonString) return std::string(raw);   // a string is written verbatim: keep the quotes
    return parsed;
}

// Parses the text between <tool_call> and </tool_call>.  `terminated` is false when the output
// ended before </tool_call>; then only calls closed by </function> are accepted.
bool parse_tool_body(std::string_view buf, bool terminated, const ToolParamKinds & kinds, std::vector<ParsedCall> & calls) {
    static const std::string_view F_OPEN = "<function=", F_CLOSE = "</function>", P_OPEN = "<parameter=", P_CLOSE = "</parameter>";
    size_t pos = 0;
    while (true) {
        size_t f = buf.find(F_OPEN, pos);
        if (f == std::string_view::npos) break;
        size_t gt = buf.find('>', f + F_OPEN.size());
        if (gt == std::string_view::npos) return false;
        std::string name(strip_ws(buf.substr(f + F_OPEN.size(), gt - f - F_OPEN.size())));
        if (name.empty()) return false;
        size_t fend = buf.find(F_CLOSE, gt + 1);
        if (fend == std::string_view::npos && !terminated) return false;
        std::string_view body = buf.substr(gt + 1, fend == std::string_view::npos ? std::string_view::npos : fend - gt - 1);
        pos = fend == std::string_view::npos ? buf.size() : fend + F_CLOSE.size();

        const std::map<std::string, ParamKind> * pk = nullptr;
        auto kit = kinds.find(name);
        if (kit != kinds.end()) pk = &kit->second;

        ojson args = ojson::object();
        size_t p = 0;
        while (true) {
            size_t ps = body.find(P_OPEN, p);
            if (ps == std::string_view::npos) break;
            size_t pg = body.find('>', ps + P_OPEN.size());
            if (pg == std::string_view::npos) return false;
            std::string key(strip_ws(body.substr(ps + P_OPEN.size(), pg - ps - P_OPEN.size())));
            size_t vstart = pg + 1;
            size_t vend = body.find(P_CLOSE, vstart);
            if (vend != std::string_view::npos) {
                p = vend + P_CLOSE.size();
            } else {   // unclosed value: runs to the next parameter or the end of the function
                vend = body.find(P_OPEN, vstart);
                if (vend == std::string_view::npos) vend = body.size();
                p = vend;
            }
            std::string_view value = body.substr(vstart, vend - vstart);
            // the format puts one newline after the opening tag and one before the closing tag
            if (!value.empty() && value.front() == '\n') value.remove_prefix(1);
            if (!value.empty() && value.back() == '\n') value.remove_suffix(1);
            ParamKind kind = ParamKind::Unknown;
            if (pk) {
                auto it = pk->find(key);
                if (it != pk->end()) kind = it->second;
            }
            args[key] = arg_value(value, kind);
        }
        calls.push_back({std::move(name), std::move(args)});
    }
    if (!calls.empty()) return true;

    // not the taught format; accept the common JSON form {"name": ..., "arguments": {...}}
    std::string_view t = strip_ws(buf);
    ojson j = ojson::parse(t.begin(), t.end(), nullptr, false);
    if (!j.is_object()) return false;
    auto nm = j.find("name");
    if (nm == j.end() || !nm->is_string() || nm->get_ref<const std::string &>().empty()) return false;
    ojson args = ojson::object();
    for (const char * key : {"arguments", "parameters", "args"}) {
        auto a = j.find(key);
        if (a == j.end()) continue;
        if (a->is_object()) {
            args = *a;
        } else if (a->is_string()) {
            ojson inner = ojson::parse(a->get_ref<const std::string &>(), nullptr, false);
            if (!inner.is_object()) return false;
            args = std::move(inner);
        } else if (!a->is_null()) {
            return false;
        }
        break;
    }
    calls.push_back({nm->get<std::string>(), std::move(args)});
    return true;
}

}  // namespace

ChatOutputParser::ChatOutputParser(const Tokenizer & tok, bool parse_tool_calls, bool thinking_open, ToolParamKinds kinds)
    : tok_(tok), parse_tools_(parse_tool_calls), kinds_(std::move(kinds)), state_(thinking_open ? State::Thinking : State::Content) {
    id_think_ = tok.token_id("<think>");
    id_think_end_ = tok.token_id("</think>");
    id_tool_ = tok.token_id("<tool_call>");
    id_tool_end_ = tok.token_id("</tool_call>");
    id_im_start_ = tok.token_id("<|im_start|>");
    id_im_end_ = tok.token_id("<|im_end|>");
    id_eot_ = tok.token_id("<|endoftext|>");
    id_eos_ = tok.eos_id();
    int n = 0;
    for (const char * text : kEndOfGenerationExtra) id_eog_extra_[n++] = tok.token_id(text);
}

void ChatOutputParser::emit(State channel, std::string_view bytes, ChatDelta & out) {
    Channel & c = channel == State::Thinking ? think_ : content_;
    std::string & dst = channel == State::Thinking ? out.reasoning : out.content;
    c.hold.append(bytes);
    const size_t n = utf8_complete_len(c.hold);
    size_t end = n;
    while (end > 0 && is_ws(c.hold[end - 1])) end--;   // trailing whitespace stays held until something follows it
    size_t begin = 0;
    if (!c.started) {
        while (begin < end && is_ws(c.hold[begin])) begin++;   // leading whitespace is dropped
        if (begin == end) {
            c.hold.erase(0, n);
            return;
        }
        c.started = true;
    }
    dst.append(c.hold, begin, end - begin);
    c.hold.erase(0, end);
}

void ChatOutputParser::close_channel(State channel, ChatDelta & out) {
    if (channel == State::Tool) return;
    Channel & c = channel == State::Thinking ? think_ : content_;
    std::string & dst = channel == State::Thinking ? out.reasoning : out.content;
    // held: whitespace (dropped) and possibly an unfinished code point (replaced by U+FFFD)
    size_t ws = 0;
    while (ws < c.hold.size() && is_ws(c.hold[ws])) ws++;
    if (ws < c.hold.size()) {
        if (c.started) dst.append(c.hold, 0, ws);
        dst += "\xEF\xBF\xBD";
    }
    c.hold.clear();
    c.started = false;
}

void ChatOutputParser::close_tool(ChatDelta & out, bool terminated) {
    std::vector<ParsedCall> calls;
    if (parse_tool_body(tool_buf_, terminated, kinds_, calls)) {
        for (auto & call : calls) {
            ToolCallDelta tc;
            tc.index = n_tool_calls_++;
            tc.id = random_call_id();
            tc.name = std::move(call.name);
            tc.arguments = call.args.dump(-1, ' ', false, ojson::error_handler_t::replace);
            out.tool_calls.push_back(std::move(tc));
        }
    } else {
        // malformed or truncated call: surface it as text rather than lose it
        std::string raw = "<tool_call>" + tool_buf_;
        if (terminated) raw += "</tool_call>";
        emit(State::Content, raw, out);
    }
    tool_buf_.clear();
    state_ = return_state_;
}

bool ChatOutputParser::feed(int32_t id, ChatDelta & out) {
    if (id == id_eos_ || id == id_im_end_ || id == id_eot_ || id == id_im_start_) return false;
    for (int32_t eog : id_eog_extra_) {
        if (id == eog && eog >= 0) return false;
    }

    if (id == id_think_) {
        if (state_ == State::Content) {
            close_channel(State::Content, out);
            state_ = State::Thinking;
        }
        return true;
    }
    if (id == id_think_end_) {
        if (state_ == State::Thinking) {
            close_channel(State::Thinking, out);
            state_ = State::Content;
        }
        return true;
    }
    if (parse_tools_ && id == id_tool_) {
        if (state_ == State::Tool) {
            close_tool(out, false);   // a new call starts before the previous one was closed
        } else {
            close_channel(state_, out);
            return_state_ = state_;
        }
        state_ = State::Tool;
        tool_buf_.clear();
        return true;
    }
    if (parse_tools_ && id == id_tool_end_) {
        if (state_ == State::Tool) close_tool(out, true);
        return true;
    }

    // tools were not offered: the call markup is ordinary text of the answer (the two tags are control tokens
    // in this vocabulary, so they would otherwise be dropped below)
    const bool tool_tag = id == id_tool_ || id == id_tool_end_;
    if (tok_.is_control(id) && !tool_tag) return true;   // stray control token: drop

    const std::string & piece = tok_.piece(id);
    if (state_ == State::Tool) tool_buf_ += piece;
    else emit(state_, piece, out);
    return true;
}

void ChatOutputParser::finish(ChatDelta & out) {
    if (state_ == State::Tool) close_tool(out, false);
    close_channel(State::Thinking, out);
    close_channel(State::Content, out);
}

}  // namespace qw
