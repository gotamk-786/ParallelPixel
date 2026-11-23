# Parallel Large-Scale Image Processing Using MPI and OpenMP

## Abstract

This project implements three convolution operations on high-resolution grayscale images and compares sequential execution with a hybrid MPI and OpenMP implementation. MPI distributes horizontal bands of the image, while OpenMP distributes the local work among threads. Numerical verification checks the results across rank boundaries and under different process and thread counts.

## Workload and filters

Inputs are single-image, 8-bit binary PGM files with a maximum value of 255. The benchmark generator creates seeded, reproducible images with sharp and smooth features. This project supports a high-resolution single-image workload under the selected proposal.

| Filter | Kernel rows | Output conversion |
| --- | --- | --- |
| Box blur | `1 1 1` / `1 1 1` / `1 1 1` | Divide by 9 and round to the nearest integer |
| Laplacian edge detection | `0 -1 0` / `-1 4 -1` / `0 -1 0` | Take the absolute response |
| Sharpen | `0 -1 0` / `-1 5 -1` / `0 -1 0` | Use the signed response |

Every result is clamped to 0–255. At physical image edges, the nearest valid pixel is repeated. Source and destination buffers are separate so each convolution reads only original input data.

## Implementation

For an image of height *H* and *P* ranks, each rank gets `H / P` rows, with one extra row for the first `H % P` ranks. Scatter and gather use pixel counts and displacements derived from those rows. A radius-one convolution needs one additional source row above and below each local region. Two `MPI_Sendrecv` calls exchange these halos with adjacent ranks. The outer ranks populate their missing halos by copying their own physical edge rows.

```text
Rank 0 loads image
    → broadcast dimensions
    → scatter owned rows
    → exchange halo rows with neighboring ranks
    → OpenMP static scheduling over local output rows
    → gather completed rows on rank 0
```

The sequential mode runs the same convolution row routine in a serial loop and does not initialize MPI. Hybrid mode requests `MPI_THREAD_FUNNELED` and performs all MPI calls on the initiating thread. Each OpenMP loop writes a distinct destination row. A configuration with more ranks than image rows is rejected coherently. MPI counts and displacements are checked before conversion to the MPI integer count type.

## Validation

The release build passed the full CTest correctness suite in Ubuntu WSL. A separate smoke test confirmed that the sequential and 2-rank × 2-thread outputs were byte-identical for all three filters on a 2048×2048 image. The integration suite computes expected pixels using a separate reference and compares all output bytes. Fixtures include an impulse image, a constant image and a non-square patterned image of height 11 partitioned across two, three and four ranks. One-row and one-column images exercise physical borders. Failure tests cover missing files, inconsistent raster size, excessive rank count and unwritable output. Benchmark warmup outputs are additionally checked using SHA-256 for every input, filter and configuration.

## Performance methodology

Both modes measure in-memory processing from a loaded input until output is ready. The hybrid interval includes metadata broadcast, allocation, scatter, halo exchange, local filtering and gather. A barrier precedes the timer, and the reported time is the maximum elapsed time across ranks. Input loading, output writing, output verification and MPI initialization are outside the interval.

Sequential blur pilot times were 0.62 s at 4096×4096, 2.46 s at 8192×8192 and 4.36 s at 12000×12000. The measured comparison uses 4096×4096 and 8192×8192. The latter gave a multisecond sequential baseline at a manageable memory cost. These pilot timings are separate from the repeated experiment.

The benchmark uses one warmup per configuration and reports the median, mean and standard deviation of three repetitions by default. Within each repetition, order is shuffled deterministically. Speedup is `T_seq / T_parallel`. Parallel efficiency is `100 × speedup / (ranks × threads)`. The P×T matrix includes fixed-rank and fixed-thread comparisons, including a genuine multi-rank, multi-thread configuration.

## Measured results

The release benchmark ran on Ubuntu 24.04 under WSL2 with GCC 13.3.0, Open MPI 4.1.6 and OpenMP 4.5. WSL exposed one physical core and two logical CPUs. The 2×2 configuration placed four workers on those two logical CPUs and is marked as oversubscribed in the CSV and graphs. Each of the 30 workload and configuration combinations passed the warmup output check. The experiment produced 90 timed runs. [Machine and launcher details](../results/machine.json)

| Image | Filter | Sequential median (s) | Fastest MPI/OpenMP setting P×T | Median (s) | Speedup | Efficiency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4096×4096 | blur | 0.492 | 1×2 | 0.443 | 1.11× | 55.6% |
| 4096×4096 | edge | 0.504 | 1×2 | 0.386 | 1.31× | 65.3% |
| 4096×4096 | sharpen | 0.434 | 2×1 | 0.361 | 1.20× | 60.1% |
| 8192×8192 | blur | 2.372 | 2×1 | 2.008 | 1.18× | 59.1% |
| 8192×8192 | edge | 1.867 | 2×1 | 1.282 | 1.46× | 72.8% |
| 8192×8192 | sharpen | 1.685 | 2×1 | 1.307 | 1.29× | 64.5% |

At 8192×8192, two MPI ranks with one thread each gave the shortest median for all three filters. Edge detection showed the largest improvement, from 1.867 s to 1.282 s (1.46× speedup and 72.8% efficiency). The 2×2 runs confirmed concurrent MPI and OpenMP execution and gave 1.03×, 1.22× and 1.16× speedups for large blur, edge detection and sharpening respectively.

Every 1×1 run through the MPI/OpenMP path took longer than the sequential median. The extra allocation and distribution in that path can account for some of the overhead. Adding a second thread to each of two MPI ranks increased median runtime on the larger image relative to the 2×1 setting. Four workers shared two logical CPUs, which limits the interpretation of that thread sweep. The timings include the combined effect of allocation, communication and compute. They do not isolate the contribution of each.

[Raw timings](../results/raw_timings.csv) · [Summary statistics](../results/summary.csv)

![Runtime across image sizes and configurations](../results/runtime.png)

![Speedup relative to the sequential median](../results/speedup.png)

![Parallel efficiency across configurations](../results/efficiency.png)

## Limitations and interpretation

Rank 0 keeps the full input and output in memory, while ranks also keep local input, output and halos. Communication and allocation overhead can dominate on smaller workloads. On a single machine, MPI ranks and OpenMP threads share memory bandwidth, and a placement that improves one filter may behave differently for another. These runs measure single-machine scaling. Testing across multiple physical nodes would require separately documenting the network and rank placement.

## Conclusion

The sequential and hybrid paths produced identical images for all validated workloads. On this WSL2 setup, the best MPI/OpenMP configuration depended on input size and filter. The large-image results favored two ranks with one thread per rank. The 2×2 configuration demonstrated the proposed hybrid computation and its sensitivity to available CPU resources.

## Reproduction

Follow the [build, test and benchmark commands](../README.md). The original course brief and proposal are available locally in `project_proposal/`. Record the team's actual division of work before submission.
