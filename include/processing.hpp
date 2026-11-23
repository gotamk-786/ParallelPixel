#pragma once

#include "image.hpp"

struct Options {
    std::string input;
    std::string output;
    std::string filterName;
    Filter filter = Filter::blur;
    int threads = 0;
    bool hybrid = false;
};

void printTiming(const Options& options, const Image& output, double seconds,
                 int ranks, int minThreads, int maxThreads);
int runHybrid(const Options& options, int& argc, char**& argv);
