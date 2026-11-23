#pragma once

#include <cstddef>
#include <string>
#include <vector>

using Pixel = unsigned char;

struct Image {
    int width;
    int height;
    std::vector<Pixel> pixels;
};

enum class Filter { blur, edge, sharpen };

std::size_t pixelCount(int width, int height);
Image loadPgm(const std::string& path);
void savePgm(const std::string& path, const Image& image);

// firstRow and rowCount describe the output rows in input coordinates.
// The hybrid input includes halo rows before and after the owned rows.
int filterRows(const Pixel* input, int width, int height, int firstRow,
               int rowCount, Pixel* output, Filter filter, int requestedThreads,
               bool parallel);
