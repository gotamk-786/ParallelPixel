# Viva Guide

## Project ko ek minute mein kaise explain karein

Hum ek high-resolution grayscale image par blur, edge detection aur sharpening apply karte hain. Sequential run mein ek process aur ek thread saare pixels calculate karta hai. Hybrid run mein MPI image ki rows processes mein baantta hai, aur har process ke andar OpenMP threads local rows filter karte hain. Result ko rank 0 par gather karte hain aur sequential output se exact match check karte hain.

## Technical questions

**Halo row kyun chahiye?** 3×3 filter ko ek row upar aur ek row neeche chahiye. Rank ki boundary par woh row neighboring rank ke paas hoti hai. `MPI_Sendrecv` se original input ki boundary rows exchange hoti hain. Puri image ke outer border par closest valid row repeat hoti hai.

**Height evenly divide na ho to?** Har rank ko `height / ranks` rows milti hain. Pehle `height % ranks` ranks ko ek extra row milti hai. `MPI_Scatterv` aur `MPI_Gatherv` har rank ke different counts aur displacements support karte hain.

**Race condition kaise avoid ki?** Input read-only hai aur output separate buffer mein hai. OpenMP `schedule(static)` ke saath har thread alag output rows likhta hai. MPI calls main thread karta hai, is liye `MPI_THREAD_FUNNELED` kaafi hai.

**MPI aur OpenMP ka role kya hai?** MPI ranks alag processes hain aur explicit messages se data share karte hain. OpenMP threads ek MPI process ke andar memory share karte hain. Ek hi core par multiple workers schedule hone se contention ho sakti hai. Contiguous row chunks shared cache lines par writes ko bhi limited rakhte hain.

**Parallel time kaise measure kiya?** `MPI_Barrier` ke baad har rank `MPI_Wtime` se elapsed time calculate karta hai. `MPI_Reduce` with `MPI_MAX` slowest rank ka time deta hai. Scatter, halo exchange, filtering aur gather included hain. Disk I/O aur output verification alag hain.

**Speedup aur efficiency?** Speedup sequential median divided by parallel median hai. Efficiency speedup divided by total workers hai, jahan workers = ranks × threads. Chhote workload par communication overhead ki wajah se parallel run slow ho sakta hai.

**Proof ke output sahi hain?** Independent reference se expected pixels calculate karte hain. Uneven partitions, rank boundaries, narrow images aur har filter ke output bytes compare hote hain. Benchmark warmup mein SHA-256 comparisons bhi hote hain.

## Measured result ka example

8192×8192 edge detection ka sequential median 1.867 s tha. Do MPI ranks aur har rank mein ek thread ke saath 1.282 s laga, yani 1.46× speedup aur 72.8% efficiency. Do ranks aur har rank mein do threads ke saath 1.22× speedup mila. WSL mein do logical CPUs available thay, is liye us configuration ke chaar workers CPU time share kar rahe thay.

## Code walkthrough

- `src/main.cpp` CLI, serial loop dispatch aur timing output.
- `src/image.cpp` PGM parsing, dimensions aur pixel data validation.
- `src/filters.cpp` shared convolution routine aur OpenMP row scheduling.
- `src/hybrid.cpp` MPI initialization, partition, scatter, halo exchange, gather aur coordinated errors.
- `tests/correctness.py` independent reference aur rank/thread integration tests.
