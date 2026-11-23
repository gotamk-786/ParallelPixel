#include "image.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <omp.h>

namespace {
using Kernel = std::array<int, 9>;

Kernel weights(Filter filter) {
    switch (filter) {
        case Filter::blur: return {1, 1, 1, 1, 1, 1, 1, 1, 1};
        case Filter::edge: return {0, -1, 0, -1, 4, -1, 0, -1, 0};
        case Filter::sharpen: return {0, -1, 0, -1, 5, -1, 0, -1, 0};
    }
    std::abort();
}

void filterRow(const Pixel* input, int width, int height, int y, Pixel* dest,
               const Kernel& k, Filter filter) {
    const auto* above = input + static_cast<std::size_t>(std::max(y - 1, 0)) * width;
    const auto* current = input + static_cast<std::size_t>(y) * width;
    const auto* below = input + static_cast<std::size_t>(std::min(y + 1, height - 1)) * width;

    for (int x = 0; x < width; ++x) {
        const int left = std::max(x - 1, 0);
        const int right = std::min(x + 1, width - 1);
        int value = k[0] * above[left] + k[1] * above[x] + k[2] * above[right] +
                    k[3] * current[left] + k[4] * current[x] + k[5] * current[right] +
                    k[6] * below[left] + k[7] * below[x] + k[8] * below[right];

        if (filter == Filter::blur) {
            value = (value + 4) / 9;
        } else if (filter == Filter::edge) {
            value = std::abs(value);
        }
        dest[x] = static_cast<Pixel>(std::clamp(value, 0, 255));
    }
}
}  // namespace

int filterRows(const Pixel* input, int width, int height, int firstRow,
               int rowCount, Pixel* output, Filter filter, int requestedThreads,
               bool parallel) {
    const auto kernel = weights(filter);
    if (!parallel) {
        for (int y = 0; y < rowCount; ++y) {
            filterRow(input, width, height, firstRow + y,
                      output + static_cast<std::size_t>(y) * width, kernel, filter);
        }
        return 1;
    }

    int actualThreads = 1;
    const int teamSize = requestedThreads > 0 ? requestedThreads : omp_get_max_threads();
    #pragma omp parallel num_threads(teamSize) default(none) \
        shared(actualThreads, input, width, height, firstRow, rowCount, output, filter, kernel)
    {
        #pragma omp single nowait
        actualThreads = omp_get_num_threads();

        #pragma omp for schedule(static)
        for (int y = 0; y < rowCount; ++y) {
            filterRow(input, width, height, firstRow + y,
                      output + static_cast<std::size_t>(y) * width, kernel, filter);
        }
    }
    return actualThreads;
}
