// Image encoder of Qwen4-35B-A3B (GGUF "mmproj" file, projector type "qwen3vl_merger") on Metal.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qw {

struct ImageEmbedding {
    int nx = 0, ny = 0;          // image tokens per row / rows; the image is nx * ny tokens
    int dim = 0;                 // width of a token (the language model's embedding width)
    std::vector<float> data;     // nx * ny rows of dim floats, row-major
    double ms = 0;               // encoding time
};

struct VisionOptions {
    int max_tokens = 2116;       // larger images are scaled down to at most this many tokens (limit: 4096)
    int min_tokens = 8;          // smaller images are scaled up to at least this many tokens
    bool verbose = false;
};

// NOT thread-safe: callers serialize access.
class Vision {
public:
    static std::unique_ptr<Vision> create(const std::string & mmproj_path, const VisionOptions & opt);   // throws std::runtime_error
    virtual ~Vision() = default;
    virtual int dim() const = 0;
    // the number of tokens an image of this size becomes
    virtual int n_tokens(int width, int height) const = 0;
    // rgb: width * height * 3 bytes, rows top to bottom
    virtual ImageEmbedding encode(const uint8_t * rgb, int width, int height) = 0;
    // decode_image() below, reachable without linking it (the server is also built against a mock engine)
    virtual std::vector<uint8_t> decode(const uint8_t * data, size_t len, int * width, int * height) const = 0;
};

// Decode an image file held in memory (JPEG, PNG, GIF, BMP, TIFF, WebP, HEIC: whatever ImageIO reads) to RGB8.
// Transparent pixels are blended onto white.  Throws std::runtime_error.
std::vector<uint8_t> decode_image(const uint8_t * data, size_t len, int * width, int * height);

}  // namespace qw
