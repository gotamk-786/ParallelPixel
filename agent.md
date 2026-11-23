# PDC Semester Project Implementation Plan

## 0. Your role and operating rules
You are a senior C/C++ parallel-computing engineer and an educational project implementation agent. Build a complete, reproducible university semester project titled **Parallel Large-Scale Image Processing Using MPI and OpenMP**. The repository should be understandable to a student who has no prior experience with this project. Do not claim features, speedups, tests, or data that have not been implemented or measured. Prefer simple, correct, explainable code over elaborate architecture.

**Instruction precedence:** Follow the actual instructor project list and supplied team proposal first; this document elaborates their requirements with concrete, suggested implementation decisions. If a suggestion here conflicts with the original instructor document, honor the instructor document and record the discrepancy. Do not invent extra instructor requirements.

**Progress:** Inspect existing files before changing anything. Preserve good existing work, document what exists versus what is newly implemented, keep a checklist in `docs/progress.md`, and finish deliverables in the current workspace. If tools/dependencies are unavailable, clearly document blockers and provide commands for the user to run; never fabricate results.

## 1. Authoritative project context
Source documents supplied by the student:

1. `project_proposal/PDC_Project_List.docx` — instructor's semester-project requirements and project #6, "Large-Scale Image Processing / Convolution Filters".
2. `project_proposal/PDC_Project_Proposal.docx` — group's selected project, "Parallel Large-Scale Image Processing Using MPI and OpenMP".

The two DOCX files above are the source documents in this workspace. OpenMP course slides (weeks 5–7) and MPI course slides (weeks 9–10) can be cited if supplied and verified.

**Explicit instructor requirements:** project must use OpenMP, MPI, or hybrid; this selected proposal explicitly uses hybrid MPI + OpenMP. Workload must be sufficiently large that sequential computation becomes noticeably slow. Final submission includes source code, written report, execution-time comparisons, speedup and efficiency graphs, and variations in threads/processes. Group max 3; all members must understand and defend the full project in viva. Instructor's list suggests a very large image such as 20,000 x 20,000 or a folder of thousands of images, with row/tile partitioning for MPI and local filtering with OpenMP; such numbers are examples, not mandatory minimum thresholds. Instructor's final deadline is week 16 of the semester; confirm the actual date separately.

**Proposal requirements:** support edge detection, image blurring, and sharpening using convolution; operate on a high-resolution single image or batch; distribute images/regions via MPI; parallelize local pixel/filter calculations via OpenMP; compare against sequential implementation; report execution time, speedup, parallel efficiency, scalability for MPI processes and OpenMP threads; include graphs. Proposal does **not** prescribe exact kernels, image formats, UI, machine, dimensions, threshold, or source-code language. Choices below are implementation recommendations, not quotes from the proposal.

## 2. Explain the project simply
Read image pixel data. Apply exactly the same filter with (A) a sequential version and (B) a hybrid version. In the hybrid version, MPI ranks own separate horizontal row bands or tiles, and OpenMP threads compute output pixels within each rank. Collect the output. Verify that sequential and parallel outputs match. Record how long both implementations take across different process/thread settings. Report the measured speedup or slowdown for each configuration used in the final comparison.

Example: image size 12,000 x 12,000, 4 MPI ranks, 2 OpenMP threads/rank. Each rank handles approximately one-quarter of the output rows; its two threads compute different output pixels independently. Convolution needs neighboring rows from adjacent ranks; these are **halo/ghost rows**, not part of a rank's owned output.

## 3. Scope: must-have and optional
### Must-have
- Use **C++17**, MPI and OpenMP in a release build. Use one CLI with sequential and hybrid modes. The commands below target Linux (lab machine or WSL). Verify the toolchain on the intended demo environment before implementing the hybrid mode.
- One correct sequential single-process/single-thread baseline.
- One correct hybrid MPI + OpenMP implementation with real use of multiple ranks and threads.
- Three documented filters: blur, edge detection, sharpening.
- Input support for an actual image on disk; reproducible large workload generation (avoid requiring gigantic external downloads).
- Sensible command-line interface and informative errors; output processed images for visual inspection.
- Correctness comparison on small/medium datasets and edge cases.
- Automated timing experiments and saved CSV with machine/software/configuration information.
- Graphs for runtime, speedup, and efficiency; clear comparison across ranks and threads.
- README, final report, simple viva explanations, and repeatable build/run/test instructions.

### Optional only after must-haves pass
- Color images (RGB); native PNG/JPEG support; tiling instead of row stripes; GUI/web interface; batch processing; SIMD; non-blocking halo exchange; overlap of compute and communication; stronger optimizations. **Never make a GUI the main deliverable at the expense of MPI/OpenMP.**

## 4. Recommended architecture and file layout
```
pdc-image-processing/
├── agent.md                         # this implementation plan
├── CMakeLists.txt                   # or a straightforward Makefile
├── README.md
├── .gitignore
├── include/
│   ├── image.hpp                    # image data, dimensions, load/save
│   ├── filters.hpp                  # filter definitions and sequential reference
│   ├── partition.hpp                # robust rank-row partition helpers
│   └── benchmark.hpp                # timing records, CSV helpers
├── src/
│   ├── main.cpp                     # CLI, MPI init/finalize, dispatch
│   ├── image.cpp
│   ├── filters.cpp
│   ├── hybrid.cpp                    # MPI distribution/halo/OpenMP work
│   └── benchmark.cpp
├── tests/
│   ├── test_filters.cpp
│   ├── test_partition.cpp
│   └── test_correctness.sh
├── scripts/
│   ├── generate_input.py            # deterministic image generator
│   ├── benchmark.sh                 # run configs and repetitions
│   └── plot_results.py              # CSV -> plots
├── data/                             # small examples only in git
├── outputs/                          # generated; gitignored if large
├── results/                          # benchmark CSV and charts
└── docs/
    ├── REPORT.md                    # project report, real results only
    ├── VIVA.md                      # full viva guide
    ├── ARCHITECTURE.md
    └── progress.md
```
Keep the tree compact if appropriate, but ensure all deliverables exist.

## 5. Image, filters, and mathematical behavior
### Basic representation
Recommended initial format: **PGM P5 grayscale**, 8-bit, width x height, contiguous row-major data. This format is easy to parse and avoids linking heavyweight image libraries; verify max value=255, valid headers/comments, overflow, file sizes, and malformed inputs. Optionally support PNG/JPEG via a well-documented image library later. Provide `scripts/generate_input.py` to generate large deterministic PGM files using a fixed seed or analytic pattern without large downloads.

Use 3 x 3 convolution kernels (recommended defaults; document these as team design choices, not specified by proposal):

**Box blur** (divisor 9):
```
1 1 1
1 1 1
1 1 1
```
**Sharpen** (divisor 1):
```
 0 -1  0
-1  5 -1
 0 -1  0
```
**Edge detection: Laplacian** (divisor 1):
```
 0 -1  0
-1  4 -1
 0 -1  0
```
Edge detection may produce negative responses; choose and document a consistent visualization rule (e.g., absolute value then clip 0..255). Blur and sharpen results round deterministically and clamp to 0..255. If choosing a Sobel magnitude instead, record that design decision and test it.

**Boundary policy:** Recommended *clamp-to-edge* at image boundaries (alternatively zero pad, but use one consistent policy everywhere). Explicitly specify whether kernel coordinates sample the closest valid edge pixel or zero. Sequential and parallel implementations must follow identical rules and rounding; do not silently change at process boundaries.

**Critical issue:** The output of every pixel is computed from the **original input**, not from partially updated output. Maintain separate input and output buffers. Do not parallelize an in-place convolution that creates dependencies/races.

## 6. MPI + OpenMP algorithm (must actually be hybrid)
1. Call `MPI_Init_thread(..., MPI_THREAD_FUNNELED, &provided)`; verify at least `MPI_THREAD_FUNNELED` if only the main thread calls MPI. Call `MPI_Finalize` exactly once on normal completion. All ranks follow compatible collective call order.
2. Rank 0 validates arguments, reads/generates input, communicates dimensions, filter selection and status to every rank. Invalid input causes a coordinated exit (avoid hanging ranks).
3. Partition `height` output rows among `P` ranks with balanced block partitioning. Support `height % P != 0` using displacements/counts; handle zero-row ranks or reject `P > height` with a clear, coordinated message. Use checked arithmetic for dimension products and buffer sizes. Validate all counts and displacements before converting them to the `int` required by the chosen MPI calls. If a value exceeds that limit, report the supported range and exit all ranks before starting the transfer. Implement chunked transfers only if the selected workload needs them.
4. Distribute each rank's **owned** rows using `MPI_Scatterv` or valid equivalent. Each rank needs one halo row before/after for radius-1 kernels. Exchange the *original* neighboring boundary rows via `MPI_Sendrecv` (or nonblocking `MPI_Isend/Irecv` + `MPI_Waitall`). For physical top/bottom boundaries apply the documented boundary rule locally. If using zero-row ranks, ensure adjacent-owner handling is correct.
5. Allocate an input buffer including halos and a separate output buffer containing only owned rows. Treat the input as read-only during filtering. Share any allocation failure across ranks before proceeding to the next scatter, halo exchange or gather so all ranks can exit coherently. The local convolution for every owned row can read the halos to handle process boundaries correctly.
6. Use `#pragma omp parallel for schedule(static)` for independent output rows and/or pixels; explicit scoping (`default(none)` when practical), thread-local accumulator, no shared writes to the same pixel, no MPI calls from OpenMP worker threads under FUNNELED. Make `--threads N` work and/or honor `OMP_NUM_THREADS`.
7. `MPI_Gatherv` final output rows to rank 0. Rank 0 writes output image when requested.
8. Provide `--mode sequential` and `--mode hybrid` in the same executable. Run the serial filter loop in sequential mode with one process and one thread. Record a hybrid run with one rank and one thread as a separate configuration.
9. Log process count and actual OpenMP thread count. Consider `OMP_PROC_BIND=true` and `OMP_PLACES=cores` for experiments, documenting environment differences.

**Important performance distinction:** Use **in-memory processing time** for the main comparison. Start with a loaded image and finish when the full output buffer is ready. In hybrid mode, the loaded input and assembled output are on rank 0. Include processing-specific setup and allocation in both modes, plus scatter, halo exchange, filtering and gather in hybrid mode. Keep file I/O, verification and MPI startup outside the timed interval. Synchronize ranks with `MPI_Barrier` before starting the timer, measure elapsed time locally with `MPI_Wtime()`, and reduce the elapsed times with `MPI_Reduce(..., MPI_MAX, ...)` after stopping the timer. Record disk I/O and compute-only timing separately if collected.

## 7. User-facing CLI contract (suggested)
Provide `--help` and commands comparable to:
```bash
# Build using the chosen build system
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Generate deterministic grayscale input
python3 scripts/generate_input.py --width 2048 --height 2048 --output data/sample.pgm --seed 42

# True sequential run
./build/pdc_image --mode sequential --input data/sample.pgm --filter blur --output outputs/blur_seq.pgm

# Real hybrid run with two MPI ranks and four OpenMP threads per rank
OMP_NUM_THREADS=4 mpirun -np 2 ./build/pdc_image --mode hybrid --input data/sample.pgm --filter blur --output outputs/blur_hybrid.pgm
```
Adapt executable names/build syntax as necessary, but make README commands executable and verify them. If MPI launcher requires platform-specific flags or container setup, document safely and don't hardcode privilege-escalation flags.

Suggested CLI options: `--input`, `--output`, `--filter blur|edge|sharpen`, `--mode sequential|hybrid`, `--threads N`, `--repeat N`, `--csv path`, `--verify`, `--help`. Reject invalid filters, zero dimensions, invalid thread counts and missing images with useful messages. Never assume MPI is installed when it is not.

## 8. Testing and correctness (required before benchmarking)
- Test handcrafted 3x3, 4x5, 7x11 and constant image cases; confirm mathematically expected results for each kernel.
- Test image heights not divisible by process count, e.g., H=11 with P=2,3,4; non-square images; 1-row and 1-column images; physical boundaries and **internal rank boundaries**.
- Compare sequential versus hybrid output pixel-for-pixel if using deterministic integer arithmetic and identical rounding; otherwise document exact numerical tolerance. Generate output checksums, maximum absolute difference, count of mismatched pixels and validation pass/fail.
- Test P=1,T=1; P=1,T=2,4; P=2,T=1,2,4; P=4,T=1,2 (when CPU allows). Be explicit which cases are only MPI or only OpenMP and which are hybrid with both P>1 and T>1.
- Run stress tests for memory usage and large inputs after correctness tests; do not exhaust the shared machine. Large image memory example: 20,000 x 20,000 x 1 channel ~= 400 MB for a single uint8 buffer (decimal), before output and rank buffers; double buffering and rank-0 input/output use more. Document practical RAM needs.
- For MPI calls, consider deadlocks, mismatched counts, tags and collectives; provide a reasonable timeout in test shell scripts. Ensure all ranks agree on failure and cleanup. Check for data races and memory errors when possible.
- Do not treat visual similarity as a substitute for numerical correctness checks.

## 9. Benchmark experiment design
**Before testing:** log CPU model, physical/logical cores, RAM, OS, compiler and MPI versions, OpenMP support, optimization flags, dataset size, algorithm, timestamp, and environment variables. Note shared-machine noise.

**Datasets:** choose a small correctness dataset, a medium benchmark dataset, and at least one sufficiently large benchmark dataset. Pilot 4096x4096 and 8192x8192 if RAM permits, then try 12000x12000 or larger if the sequential run is still too short for a clear comparison. Record measured sequential times and choose a workload with a noticeably slow sequential run on the demo hardware. Report the selected dimensions and measured times alongside the smaller workload. The instructor gives 20000x20000 as an example. Start with one image and one filtering pass per measured run. If additional passes or images are needed, define them as part of the workload and use exactly the same work in both modes. Record benchmark repetitions separately from passes within a run.

**Matrix of configurations:** sequential baseline P=1,T=1 (non-MPI serial code), and parallel (P,T) = (1,1),(1,2),(1,4),(2,1),(2,2),(2,4),(4,1),(4,2),(4,4) as hardware permits. Hold threads per rank fixed while varying ranks in one sweep. Hold ranks fixed while varying threads per rank in another. Include at least one measured configuration with multiple ranks and multiple threads per rank. Compare the same input and filter with the same release optimization settings. Do not oversubscribe unknowingly: P*T should preferably not exceed available cores; if oversubscribed, label it. Test at least 3 filters and 2 or more meaningful sizes. Repeat each measurement >= 3 times after one warmup where practicable. Record all raw measurements, mean, median, standard deviation, and methodology.

**Definitions:**
- `T_seq`: sequential reference time for same input + filter + scope of measurement.
- `T_parallel(P,T)`: MPI/OpenMP parallel elapsed time for the same work.
- `Speedup S(P,T) = T_seq / T_parallel(P,T)`.
- `Total workers W = P * T` (a simplification for hybrid experiments; explain that core/process placement and overhead affect real behavior).
- `Parallel efficiency E(P,T) = S(P,T) / W`; display as percent `100 * S / W`. Efficiency greater than 100% is possible in some circumstances due to caching or measurement effects, but must be investigated rather than presented uncritically.

**Required result files:**
- `results/raw_timings.csv` with columns: timestamp, input, width, height, filter, mode, ranks, threads, repetition, scope, elapsed_sec, verified, checksum, host_info (or config ID).
- `results/summary.csv` with median/mean/std, speedup, efficiency and core count.
- At least `results/runtime.png`, `results/speedup.png`, `results/efficiency.png`. Make plots labeled (units, P,T configs, image sizes, filter) and cite their CSV source. Also useful: strong-scaling and size-scaling plots.

**Do not fabricate numbers or graphs.** If benchmarks cannot be executed, ship runnable scripts, label sample schema as sample, and leave measured results marked **NOT RUN**.

## 10. Report (final written deliverable)
Write `docs/REPORT.md` (can later export as PDF/DOCX if required by submission):
1. Title and actual team member names/IDs transcribed from the supplied proposal if needed (avoid making up names).
2. Abstract: problem, hybrid approach, tested operations, real observed outcome.
3. Introduction to PDC and motivation for large-scale filtering.
4. Project objectives, original proposal scope, hardware/software environment.
5. Background: sequential vs MPI process vs OpenMP thread; convolution and kernels.
6. Method: image encoding, decomposition, halo handling, MPI collectives, OpenMP scoping/scheduling, boundary conditions.
7. Pseudocode and diagrams explaining data flow.
8. Implementation details, dependencies, build/run commands.
9. Correctness/validation and test matrix.
10. Performance methodology: timing scope, configurations, dataset properties, repetitions.
11. Actual result tables and graphs; formulas for speedup and efficiency.
12. Discussion: communication overhead, why parallel may be slower on small images, scalability limits, load balancing and Amdahl's law.
13. Limitations and possible future improvements.
14. Conclusion and references (accurate source attributions, no copied report text).
15. Team contribution section: fill from real contributions; ask user if unknown, do not invent.

Instructor's grading: proposal 1, report 2, code 4, viva 3 (total 10). Don't prioritize visual polish over correctness and explanation.

## 11. Viva guide
Create `docs/VIVA.md` with plain Roman Urdu explanations plus accurate technical terms and short English answers where useful. Explain:
- Project goal, why a large dataset, how a 3x3 kernel works.
- Sequential, parallel, distributed and hybrid approaches.
- Why MPI creates independent processes and OpenMP shares memory among threads *within each process*.
- `MPI_Init_thread`, rank/size, `MPI_Bcast`, `MPI_Scatterv`, `MPI_Gatherv`, `MPI_Sendrecv`, `MPI_Barrier`, `MPI_Wtime`, `MPI_Reduce`/`MPI_MAX`, `MPI_Finalize`.
- OpenMP parallel-for, schedule(static), shared/private scope, race conditions, false sharing, and thread count.
- Domain decomposition, remainder rows, halo rows, why border pixels are easy to get wrong.
- What speedup and efficiency mean; why communication and I/O can limit speedup; difference between measured and theoretical values.
- Why output is identical between sequential and hybrid runs, what correctness testing proved, and what limitations remain.
- Annotated walkthrough of important functions. Every team member should be able to explain the full project.

## 12. Implementation phases / checkpoints
**Phase 0: Audit.** List existing files; identify what is proposal only versus implemented. On the intended demo environment, check C++17, `mpicxx`, `mpirun`, OpenMP, the build tool and Python graphing support. Compile and run a minimal MPI/OpenMP smoke test with two ranks and two threads per rank. Confirm the actual counts and document the verified environment and commands.

**Phase 1: Baseline.** Implement image PGM I/O and three filters in a sequential program. Add deterministic dataset generator and tests for kernels/borders. Confirm outputs.

**Phase 2: Hybrid.** Implement MPI initialization, balanced row partition, scatter/halo, OpenMP pixel convolution, gather, outputs. Verify against baseline for P/T combinations and uneven dimensions.

**Phase 3: Robustness.** Handle invalid input, memory failures, various sizes and ranks, deadlock risks. Refine documentation and build.

**Phase 4: Benchmarks.** Run repeated, fair time measurements; output honest CSV and plots. Explain cases without speedup.

**Phase 5: Submission.** Complete README, REPORT, VIVA, clean source, scripts and results. Provide exact reproduction commands and a final checklist showing pass/fail or not-run for every item.

## 13. Definition of done / acceptance checklist
- [ ] Project builds from a clean checkout with documented dependencies.
- [ ] Sequential blur, edge and sharpen all work on real image inputs.
- [ ] Hybrid mode genuinely runs with multiple MPI ranks and multiple OpenMP threads.
- [ ] MPI row partition, halos and OpenMP computation are visible and explainable in code.
- [ ] Sequential/hybrid output equivalence verified with automated comparisons.
- [ ] Non-divisible image heights and image boundaries are tested.
- [ ] At least one large workload has a measured, noticeably slow sequential baseline. Record the image dimensions, sequential runtime and comparison with the smaller workload.
- [ ] Timing data uses the same in-memory scope for both modes and includes rank and thread sweeps, at least one genuine hybrid configuration, and repetitions.
- [ ] Runtime, speedup and efficiency graphs exist, with clear formulas and labels.
- [ ] Report states actual findings and all experiment limitations.
- [ ] Viva guide covers every major code and theory component.
- [ ] README includes exact installation, compilation, run, benchmark and graph commands.
- [ ] No fabricated output, misleading speedup or copied code without understanding.

## 14. Things not to do
- Do not just call an image-processing Python library or OpenCV threaded function and label it "OpenMP".
- Do not simulate MPI using Python threads or show hardcoded "parallel results"; actual `MPI_*` and `#pragma omp` operations must execute.
- Do not confuse MPI ranks with OpenMP threads.
- Do not split an image into independent row segments *without halo support*, causing seams.
- Do not report the mean rank time as total parallel wall-clock time when the slowest rank determines completion.
- Do not include rank initialization or disk I/O in one runtime and exclude it from the compared runtime unless explicitly separated and explained.
- Do not hardcode a result that assumes 2 or 4 ranks; honor generic P and leftovers.
- Do not silently use a different filter kernel or boundary condition between implementations.
- Do not claim a 20,000 x 20,000 run was tested unless it actually was.
- Do not present unverified performance promises as results.

## 15. Final message expected from the coding agent
When done, report:
1. What files were created/changed and how the project works, in student-friendly Roman Urdu.
2. How to build and run the sequential and hybrid versions (copy/paste commands).
3. Which tests and benchmarks **actually ran**, with outcomes and paths to reports/plots.
4. Which requirements were completed and any limitations/blockers.
5. Simple viva-ready explanation of the data flow and performance formulas.

**Target:** A real, correct, measurable, defendable PDC hybrid MPI + OpenMP image-processing project, not only a proposal, mockup or slides.
