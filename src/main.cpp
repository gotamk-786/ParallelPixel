#include "processing.hpp"

#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
constexpr auto usage =
    "Usage: pdc_image --mode sequential|hybrid --input IMAGE.pgm\n"
    "                 --filter blur|edge|sharpen [--output IMAGE.pgm]\n"
    "                 [--threads N]\n"
    "Input is 8-bit binary PGM. Without --output, only timing is printed.\n"
    "In hybrid mode, --threads overrides the OpenMP default.\n";

int parseThreads(std::string_view text) {
    int threads = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, threads);
    if (result.ec != std::errc{} || result.ptr != end || threads <= 0) {
        throw std::runtime_error("--threads requires a positive integer");
    }
    return threads;
}

Options parseOptions(int argc, char** argv) {
    Options options;
    std::string_view mode;
    for (int i = 1; i < argc; i += 2) {
        const std::string_view key = argv[i];
        if (i + 1 == argc || std::string_view(argv[i + 1]).substr(0, 2) == "--") {
            throw std::runtime_error("Missing value for " + std::string(key));
        }
        const std::string_view value = argv[i + 1];
        if (key == "--mode") {
            mode = value;
        } else if (key == "--input") {
            options.input = value;
        } else if (key == "--output") {
            options.output = value;
        } else if (key == "--threads") {
            options.threads = parseThreads(value);
        } else if (key == "--filter") {
            options.filterName = value;
        } else {
            throw std::runtime_error("Unknown option: " + std::string(key));
        }
    }

    if (mode != "sequential" && mode != "hybrid") {
        throw std::runtime_error("--mode must be sequential or hybrid");
    }
    options.hybrid = mode == "hybrid";
    if (options.input.empty()) {
        throw std::runtime_error("--input is required");
    }
    if (options.filterName == "blur") {
        options.filter = Filter::blur;
    } else if (options.filterName == "edge") {
        options.filter = Filter::edge;
    } else if (options.filterName == "sharpen") {
        options.filter = Filter::sharpen;
    } else {
        throw std::runtime_error("--filter must be blur, edge or sharpen");
    }
    if (!options.hybrid && options.threads > 1) {
        throw std::runtime_error("Sequential mode uses one thread");
    }
    return options;
}

int runSequential(const Options& options) {
    const auto input = loadPgm(options.input);
    const auto start = std::chrono::steady_clock::now();
    Image output{input.width, input.height, std::vector<Pixel>(input.pixels.size())};
    filterRows(input.pixels.data(), input.width, input.height, 0, input.height,
               output.pixels.data(), options.filter, 1, false);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;

    if (!options.output.empty()) {
        savePgm(options.output, output);
    }
    printTiming(options, output, elapsed.count(), 1, 1, 1);
    return 0;
}
}  // namespace

void printTiming(const Options& options, const Image& output, double seconds,
                 int ranks, int minThreads, int maxThreads, const HybridTiming* hybridTiming) {
    std::cout << std::setprecision(12)
              << "{\"mode\":\"" << (options.hybrid ? "hybrid" : "sequential")
              << "\",\"filter\":\"" << options.filterName
              << "\",\"width\":" << output.width << ",\"height\":" << output.height
              << ",\"ranks\":" << ranks << ",\"threads_min\":" << minThreads
              << ",\"threads_max\":" << maxThreads
              << ",\"scope\":\"in_memory\",\"elapsed_sec\":" << seconds;
    if (hybridTiming) {
        const auto& [setup, scatter, halo, filter, gather] = hybridTiming->phaseSeconds;
        std::cout << ",\"phase_rank\":" << hybridTiming->rank
                  << ",\"phases_sec\":{\"setup\":" << setup << ",\"scatter\":" << scatter
                  << ",\"halo\":" << halo << ",\"filter\":" << filter
                  << ",\"gather\":" << gather << "}";
    }
    std::cout << "}\n";
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    try {
        const auto options = parseOptions(argc, argv);
        return options.hybrid ? runHybrid(options, argc, argv) : runSequential(options);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
