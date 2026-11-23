#include "image.hpp"

#include <charconv>
#include <cctype>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace {
std::string headerToken(std::istream& stream) {
    for (;;) {
        const int next = stream.peek();
        if (next == '#') {
            stream.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        } else if (next != EOF && std::isspace(next)) {
            stream.get();
        } else {
            break;
        }
    }

    std::string token;
    for (int next = stream.peek(); next != EOF && next != '#' && !std::isspace(next);
         next = stream.peek()) {
        if (token.size() == 32) {
            throw std::runtime_error("PGM header token is too long");
        }
        token.push_back(static_cast<char>(stream.get()));
    }
    return token;
}

int positiveNumber(const std::string& token) {
    int value = 0;
    const auto end = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value <= 0) {
        throw std::runtime_error("Invalid PGM dimensions or maximum value");
    }
    return value;
}
}  // namespace

std::size_t pixelCount(int width, int height) {
    if (width <= 0 || height <= 0 ||
        static_cast<std::size_t>(height) >
            std::vector<Pixel>().max_size() / static_cast<std::size_t>(width)) {
        throw std::runtime_error("Invalid or unsupported image dimensions");
    }
    return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
}

Image loadPgm(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Cannot open input: " + path);
    }
    if (headerToken(stream) != "P5") {
        throw std::runtime_error("Input must be binary PGM (P5)");
    }
    const int width = positiveNumber(headerToken(stream));
    const int height = positiveNumber(headerToken(stream));
    if (positiveNumber(headerToken(stream)) != 255) {
        throw std::runtime_error("PGM maximum value must be 255");
    }
    const int delimiter = stream.get();
    if (delimiter == EOF || !std::isspace(delimiter)) {
        throw std::runtime_error("PGM header requires a raster delimiter");
    }
    const auto count = pixelCount(width, height);
    if (count > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("PGM raster is too large");
    }

    // Check the raster length before allocating. Recognize a CRLF header
    // delimiter only when its extra byte accounts for the length difference.
    auto rasterStart = stream.tellg();
    stream.seekg(0, std::ios::end);
    const auto available = stream.tellg() - rasterStart;
    const auto expected = static_cast<std::streamoff>(count);
    if (delimiter == '\r' && available > expected && available - expected == 1) {
        stream.seekg(rasterStart);
        if (stream.get() == '\n') {
            rasterStart = stream.tellg();
        }
    }
    stream.seekg(0, std::ios::end);
    if (!stream || stream.tellg() - rasterStart != expected) {
        throw std::runtime_error("PGM raster size does not match the image dimensions");
    }

    stream.seekg(rasterStart);
    Image image{width, height, std::vector<Pixel>(count)};
    if (!stream.read(reinterpret_cast<char*>(image.pixels.data()),
                     static_cast<std::streamsize>(count))) {
        throw std::runtime_error("Cannot read PGM raster: " + path);
    }
    return image;
}

void savePgm(const std::string& path, const Image& image) {
    std::ofstream stream(path, std::ios::binary);
    stream << "P5\n" << image.width << ' ' << image.height << "\n255\n";
    stream.write(reinterpret_cast<const char*>(image.pixels.data()),
                 static_cast<std::streamsize>(image.pixels.size()));
    stream.close();
    if (!stream) {
        throw std::runtime_error("Cannot write output: " + path);
    }
}
