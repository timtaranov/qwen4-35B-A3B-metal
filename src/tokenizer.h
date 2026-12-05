// Byte-level BPE tokenizer for Qwen4 (GGUF tokenizer.ggml.model = "gpt2", pre = "qwen4"; "qwen35" also accepted).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace qw {

class GGUF;

class Tokenizer {
public:
    explicit Tokenizer(const GGUF & gguf);   // throws std::runtime_error on unsupported vocab
    ~Tokenizer();

    // Text -> ids.  With parse_special, literal special-token text such as "<|im_end|>" maps to
    // its single id; otherwise it is tokenized as plain text (except user-defined
    // tokens, which the reference always matches; the Qwen4 vocabulary has none: <think> / <tool_call> are control).  No BOS/EOS is ever added.
    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const;

    // Tokenizes the concatenation of `spans` as ONE text, so words and merges cross span boundaries exactly as
    // they would for the joined string, but control tokens (<|im_start|>, <|im_end|>, ...) are only recognised
    // where they lie entirely inside trusted spans.  With every span trusted this equals encode(joined, true).
    struct Span {
        std::string_view text;
        bool trusted;
    };
    std::vector<int32_t> encode_spans(const std::vector<Span> & spans) const;

    // ids -> bytes.  Special (control) tokens are rendered as their literal text when render_special,
    // otherwise skipped.  The result may end in an incomplete UTF-8 sequence if the ids do.
    std::string decode(const std::vector<int32_t> & ids, bool render_special = true) const;

    // Raw bytes of one token (for special tokens: the literal text).
    const std::string & piece(int32_t id) const;

    bool is_special(int32_t id) const;                    // token_type != normal
    bool is_control(int32_t id) const;                    // control/unknown/unused: never part of visible text
    int32_t token_id(std::string_view text) const;        // exact vocabulary lookup, -1 if absent
    int n_vocab() const;
    int32_t eos_id() const;                               // tokenizer.ggml.eos_token_id

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qw
