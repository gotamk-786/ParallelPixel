#include "processing.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <mpi.h>
#include <stdexcept>

namespace {
struct MpiSession {
    ~MpiSession() { MPI_Finalize(); }
};

struct Partition {
    std::vector<int> counts;
    std::vector<int> displacements;
};

Partition partitionRows(int width, int height, int ranks) {
    if (ranks > height) {
        throw std::runtime_error("MPI ranks cannot exceed image height");
    }

    constexpr auto maxCount = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const int baseRows = height / ranks;
    const int remainder = height % ranks;
    Partition layout{std::vector<int>(ranks), std::vector<int>(ranks)};
    int firstRow = 0;
    for (int rank = 0; rank < ranks; ++rank) {
        const int rows = baseRows + (rank < remainder ? 1 : 0);
        const auto count = static_cast<std::size_t>(rows) * width;
        const auto displacement = static_cast<std::size_t>(firstRow) * width;
        if (count > maxCount || displacement > maxCount ||
            rows > std::numeric_limits<int>::max() - 2) {
            throw std::runtime_error("Image exceeds supported MPI count, displacement or halo dimensions");
        }
        layout.counts[rank] = static_cast<int>(count);
        layout.displacements[rank] = static_cast<int>(displacement);
        firstRow += rows;
    }
    return layout;
}

void exchangeHalos(Pixel* input, int width, int rows, int rank, int ranks) {
    const int previous = rank == 0 ? MPI_PROC_NULL : rank - 1;
    const int next = rank + 1 == ranks ? MPI_PROC_NULL : rank + 1;
    Pixel* first = input + width;
    Pixel* last = input + static_cast<std::size_t>(rows) * width;
    Pixel* bottomHalo = last + width;

    // First send upwards and receive from below, then reverse direction.
    MPI_Sendrecv(first, width, MPI_UNSIGNED_CHAR, previous, 0,
                 bottomHalo, width, MPI_UNSIGNED_CHAR, next, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(last, width, MPI_UNSIGNED_CHAR, next, 1,
                 input, width, MPI_UNSIGNED_CHAR, previous, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    if (previous == MPI_PROC_NULL) {
        std::copy_n(first, width, input);
    }
    if (next == MPI_PROC_NULL) {
        std::copy_n(last, width, bottomHalo);
    }
}
}  // namespace

int runHybrid(const Options& options, int& argc, char**& argv) {
    int provided = MPI_THREAD_SINGLE;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
        std::cerr << "Error: MPI initialization failed\n";
        return 1;
    }
    const MpiSession session;
    int rank = 0;
    int ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    const int insufficientSupport = provided < MPI_THREAD_FUNNELED;
    int anyFailure = 0;
    MPI_Allreduce(&insufficientSupport, &anyFailure, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (anyFailure) {
        if (rank == 0) {
            std::cerr << "Error: MPI_THREAD_FUNNELED support is required\n";
        }
        return 1;
    }

    Image original{};
    Image result{};
    int inputFailed = 0;
    if (rank == 0) {
        try {
            original = loadPgm(options.input);
        } catch (const std::exception& error) {
            std::cerr << "Error: " << error.what() << '\n';
            inputFailed = 1;
        }
    }
    MPI_Bcast(&inputFailed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (inputFailed) {
        return 1;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    int dimensions[] = {original.width, original.height};
    MPI_Bcast(dimensions, 2, MPI_INT, 0, MPI_COMM_WORLD);
    const int width = dimensions[0];
    const int height = dimensions[1];

    Partition layout;
    std::vector<Pixel> localInput;
    std::vector<Pixel> localOutput;
    int ownedRows = 0;
    int failed = 0;
    try {
        pixelCount(width, height);
        layout = partitionRows(width, height, ranks);
        ownedRows = layout.counts[rank] / width;
        localInput.resize(pixelCount(width, ownedRows + 2));
        localOutput.resize(static_cast<std::size_t>(layout.counts[rank]));
        if (rank == 0) {
            result = Image{width, height, std::vector<Pixel>(original.pixels.size())};
        }
    } catch (const std::exception& error) {
        std::cerr << "Error: rank " << rank << ": " << error.what() << '\n';
        failed = 1;
    }
    MPI_Allreduce(&failed, &anyFailure, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (anyFailure) {
        return 1;
    }

    const double scatterStart = MPI_Wtime();
    MPI_Scatterv(original.pixels.data(), layout.counts.data(), layout.displacements.data(),
                 MPI_UNSIGNED_CHAR, localInput.data() + width, layout.counts[rank],
                 MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    const double haloStart = MPI_Wtime();
    exchangeHalos(localInput.data(), width, ownedRows, rank, ranks);
    const double filterStart = MPI_Wtime();
    const int actualThreads = filterRows(localInput.data(), width, ownedRows + 2, 1,
                                         ownedRows, localOutput.data(), options.filter,
                                         options.threads, true);
    const double gatherStart = MPI_Wtime();
    MPI_Gatherv(localOutput.data(), layout.counts[rank], MPI_UNSIGNED_CHAR,
                result.pixels.data(), layout.counts.data(), layout.displacements.data(),
                MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    const double finish = MPI_Wtime();

    // Use one rank's complete timeline so the stages add up to the reported total.
    struct {
        double seconds;
        int rank;
    } localTime{finish - start, rank}, longestTime{};
    MPI_Allreduce(&localTime, &longestTime, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    HybridTiming timing{longestTime.rank, {
        scatterStart - start, haloStart - scatterStart, filterStart - haloStart,
        gatherStart - filterStart, finish - gatherStart,
    }};
    MPI_Bcast(timing.phaseSeconds.data(), static_cast<int>(timing.phaseSeconds.size()),
              MPI_DOUBLE, timing.rank, MPI_COMM_WORLD);
    int minThreads = 0;
    int maxThreads = 0;
    MPI_Reduce(&actualThreads, &minThreads, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&actualThreads, &maxThreads, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        try {
            if (!options.output.empty()) {
                savePgm(options.output, result);
            }
            printTiming(options, result, longestTime.seconds, ranks, minThreads, maxThreads, &timing);
        } catch (const std::exception& error) {
            std::cerr << "Error: " << error.what() << '\n';
            failed = 1;
        }
    }
    MPI_Bcast(&failed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return failed;
}
