# Parallel Large-Scale Image Processing

A C++17 PDC semester project that applies blur, Laplacian edge detection and sharpening to high-resolution grayscale images. It compares a single-threaded sequential implementation with a hybrid implementation that splits image rows across MPI ranks and filters each rank's rows with OpenMP.

## How it works

**Viva introduction:** “ParallelPixel is a C++ image processing project. It applies the same Blur, Edge Detection, or Sharpen filter in two modes. The sequential mode uses one thread. The hybrid mode uses MPI to divide the image into horizontal bands and OpenMP to split each rank's work among threads. Neighboring ranks exchange one row of pixels so the filter works across band boundaries. We check that both modes produce identical pixels, then compare their processing speed.”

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

## Run the local demo UI

After building the C++ executable, run this from the same Ubuntu or WSL project terminal:

```bash
sudo apt install python3-pil
python3 ui/server.py
```

Open [http://localhost:8765](http://localhost:8765) in your browser. Upload a JPG or PNG, or select a preset under **Demo images**. Choose a filter, MPI ranks and OpenMP threads per rank, then select **Run comparison**. The app shows the input and processed image, timings for both modes, speedup and an exact output comparison. Switch between Hybrid and Sequential to view or download each result. The server runs both commands on your machine. Uploaded images are processed in temporary directories.

The presets pair an astronaut portrait with Blur, a brick wall with Edge detection, and a rocket launch with Sharpen. Each preset selects its suggested filter automatically. The original files are in [ui/samples](ui/samples/) and can also be uploaded manually. The UI accepts images up to 16 MiB and 16,777,216 pixels. Its timing is a single live run. Use the repeated benchmark results below for performance claims. On WSL, available logical CPUs can be fewer than requested workers, which the UI indicates. Press Ctrl+C in the terminal to stop the server.

After a comparison, **MPI row partition** shows the exact rows owned by each rank and the neighboring halo rows it receives. Row numbers start at zero. Select **Run 5-trial benchmark** to compare 1 × 2, 2 × 1, and 2 × 2 MPI ranks × OpenMP threads on the selected image and filter. Each configuration has a verified warmup and five timed runs. The table reports median in-memory time, speedup against the sequential median, worker efficiency, and output equality. It labels configurations that request more workers than available logical CPUs.

**Hybrid timing breakdown** shows buffer setup, image distribution, halo exchange and edge handling, OpenMP filtering, and result gathering for the rank with the longest in-memory runtime. All five values come from the same rank and add up to the reported total before rounding. MPI stages can include waiting for other ranks. The comparison excludes file loading and saving. Rebuild the C++ executable after updating the source to get the new phase timings.

### Live demo

1. Select an image and filter, choose two MPI ranks and one thread per rank, then click **Run comparison**. Show the processed image and **Outputs match**.
2. Show **MPI row partition**. Explain that each color is a band containing many complete rows. A dashed line marks where neighbors exchange the rows their filter needs.
3. Show **Hybrid timing breakdown** and point to the longest measured stage. Switch to two threads per rank and run again to see how the time changes.
4. Run the five-trial benchmark and compare the medians. If four workers share two logical CPUs, point out that extra workers can contend for time. For larger workloads, show the saved runtime, speedup, and efficiency graphs.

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
| `ui/` | Local browser demo for image upload and side-by-side comparison |
| [results](results/) | Timing data, run environment and graphs |
| [docs/REPORT.md](docs/REPORT.md) | Project report and measured performance |
| [docs/VIVA.md](docs/VIVA.md) | Viva preparation in Roman Urdu |
| `project_proposal/` | Original proposal and course brief in the local coursework folder |

Generated images, build output and the original course attachments are kept out of version control.
