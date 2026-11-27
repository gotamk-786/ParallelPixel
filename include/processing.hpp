#pragma once

#include "image.hpp"

#include <array>

struct Options {
    std::string input;
    std::string output;
    std::string filterName;
    Filter filter = Filter::blur;
    int threads = 0;
    bool hybrid = false;
};

struct HybridTiming {
    int rank;
    std::array<double, 5> phaseSeconds;
};

void printTiming(const Options& options, const Image& output, double seconds,
                 int ranks, int minThreads, int maxThreads, const HybridTiming* hybridTiming = nullptr);
int runHybrid(const Options& options, int& argc, char**& argv);
