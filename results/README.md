# Benchmark results

This directory contains 90 in-memory timings and 30 summaries from the Ubuntu WSL run. Each workload and configuration had one checksum-verified warmup and three timed repetitions. Configurations marked with an asterisk in the plots placed more workers than the two available logical CPUs.

- [Raw timings](raw_timings.csv) and [summary statistics](summary.csv)
- [Machine and launcher details](machine.json)
- [Runtime](runtime.png), [speedup](speedup.png) and [parallel efficiency](efficiency.png)

Follow the [project README](../README.md) to reproduce these measurements.
