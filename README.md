# Parallel Large-Scale Image Processing

A C++17 PDC semester project that applies blur, Laplacian edge detection and sharpening to high-resolution grayscale images. It compares a single-threaded sequential implementation with a hybrid implementation that splits image rows across MPI ranks and filters each rank's rows with OpenMP.

## How it works

1. Rank 0 loads an 8-bit binary PGM (P5) image.
2. MPI divides the image into balanced horizontal bands using `MPI_Scatterv`.
3. Each rank exchanges one boundary row with its neighbors using `MPI_Sendrecv`. These halo rows provide each convolution with the original pixels it needs across rank boundaries.
4. OpenMP threads filter independent rows. `MPI_Gatherv` assembles the result on rank 0.

## Build and test

Run these commands in Ubuntu or Ubuntu on WSL, from the project folder. Four available logical CPUs are preferred for the default benchmark. A two- or three-CPU machine can run a labeled oversubscribed 2×2 configuration.

```bash
sudo apt update
sudo apt install build-essential cmake openmpi-bin libopenmpi-dev python3 python3-matplotlib

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
OMPI_MCA_hwloc_base_binding_policy=none OMPI_MCA_rmaps_base_oversubscribe=1 \
  ctest --test-dir build --output-on-failure
```

The tests cover the three filters, uneven MPI partitions, internal halo boundaries, one-row and one-column images, and coordinated failures. Each expected image comes from an independent reference calculation.

## Filter an image

```bash
mkdir -p outputs
python3 scripts/generate_input.py --width 2048 --height 2048 --output data/demo.pgm

./build/pdc_image --mode sequential --input data/demo.pgm --filter blur \
  --output outputs/blur-sequential.pgm

OMP_DYNAMIC=FALSE mpirun --use-hwthread-cpus --bind-to none -np 2 ./build/pdc_image --mode hybrid \
  --threads 2 --input data/demo.pgm --filter blur --output outputs/blur-hybrid.pgm

cmp outputs/blur-sequential.pgm outputs/blur-hybrid.pgm
```

Use `--filter edge` or `--filter sharpen` for the other operations. Open the input and output PGM files in any viewer that supports PGM. The CLI reports in-memory processing time and the observed minimum and maximum OpenMP team size across ranks. Omitting `--output` skips writing the image.

## Reproduce the benchmarks

```bash
python3 scripts/generate_input.py --seed 42 --width 4096 --height 4096 --output data/4096.pgm
python3 scripts/generate_input.py --seed 42 --width 8192 --height 8192 --output data/8192.pgm
python3 scripts/benchmark.py data/4096.pgm data/8192.pgm \
  --mpi-arg=--use-hwthread-cpus --mpi-arg=--bind-to --mpi-arg=none
python3 scripts/plot_results.py
```

On a machine with two or three available logical CPUs, add `--allow-oversubscribed-hybrid` to the benchmark command. The CSV and plots label any configuration with more workers than available logical CPUs.

The script runs a verified warmup and three timed repetitions per configuration. It checks each warmup output byte-for-byte via SHA-256 against the sequential output. In-memory timing includes output allocation and, for hybrid runs, MPI distribution, halo exchange and gathering. File I/O, process startup and output validation are excluded. The graphs use median time. Speedup is sequential median time divided by parallel median time. Efficiency is speedup divided by ranks × threads, shown as a percentage.

## Measured results

The Ubuntu WSL run recorded 90 timings across two image sizes and all three filters. The largest speedup was **1.46×** on 8192×8192 edge detection, from **1.867 s** sequentially to **1.282 s** with two MPI ranks and one thread per rank. The 2×2 hybrid configuration gave **1.22×** on the same workload while sharing two logical CPUs. All validation runs matched the sequential output. [Runtime](results/runtime.png) · [Speedup](results/speedup.png) · [Efficiency](results/efficiency.png) · [Full results](results/)

## Project files

| Path | Purpose |
| --- | --- |
| `include/`, `src/` | Image I/O, filter loops, CLI and MPI implementation |
| `tests/correctness.py` | Sequential and hybrid output checks and failure cases |
| `scripts/` | Deterministic input generation, benchmark and plotting |
| [results](results/) | Timing data, run environment and graphs |
| [docs/REPORT.md](docs/REPORT.md) | Project report and measured performance |
| [docs/VIVA.md](docs/VIVA.md) | Viva preparation in Roman Urdu |
| `project_proposal/` | Original proposal and course brief in the local coursework folder |

Generated images, build output and the original course attachments are kept out of version control.
