"""Benchmark validated sequential and MPI/OpenMP runs, then save CSV results."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
from statistics import mean, median, stdev
import subprocess
import tempfile


FILTERS = ("blur", "edge", "sharpen")
SERIAL = ("sequential", 1, 1)
CONFIGS = [SERIAL, *[("hybrid", p, t) for p, t in
                    ((1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (4, 1))]]


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def execute(args, input_path, name, config, environment, output=None):
    mode, ranks, threads = config
    command = [str(args.exe.resolve()), "--mode", mode, "--input", str(input_path),
               "--filter", name, "--threads", str(threads)]
    if output:
        command.extend(("--output", str(output)))
    if mode == "hybrid":
        command = [args.launcher, *args.mpi_arg, args.np_flag, str(ranks), *command]

    run = subprocess.run(command, capture_output=True, text=True, env=environment,
                         timeout=args.timeout)
    if run.returncode:
        raise RuntimeError(f"{command!r} returned {run.returncode}: {run.stderr.strip()}")
    record = json.loads(run.stdout.strip())
    actual = (record["mode"], record["ranks"], record["threads_min"], record["threads_max"])
    if actual != (mode, ranks, threads, threads):
        raise RuntimeError(f"Requested {config}, received {actual}")
    if record["filter"] != name or record["elapsed_sec"] <= 0:
        raise RuntimeError(f"Unexpected timing record: {record}")
    return record


def command_output(command):
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True)
        return run.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def first_match(path, prefix):
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(prefix):
                return line.split(":", 1)[1].strip()
    return None


def machine_info(args, environment, available):
    cpu_info = Path("/proc/cpuinfo")
    lscpu = command_output(["lscpu", "--parse=CORE,SOCKET"])
    flags = first_match(args.exe.resolve().parent / "CMakeCache.txt", "CMAKE_CXX_FLAGS_RELEASE:")
    compiler = first_match(args.exe.resolve().parent / "CMakeCache.txt", "CMAKE_CXX_COMPILER:")
    compiler = compiler.split("=", 1)[-1] if compiler else "c++"
    macros = command_output([compiler, "-dM", "-E", "-fopenmp", "-x", "c++", os.devnull])
    openmp = next((line.split()[-1] for line in (macros or "").splitlines()
                   if line.startswith("#define _OPENMP ")), None)
    return {
        "config_id": "local",
        "os": platform.platform(),
        "cpu": first_match(cpu_info, "model name") or platform.processor(),
        "available_logical_cpus": available,
        "system_logical_cpus": os.cpu_count(),
        "physical_cores_reported_by_os": (
            len({line for line in lscpu.splitlines() if line and not line.startswith("#")})
            if lscpu else None
        ),
        "ram": first_match(Path("/proc/meminfo"), "MemTotal:"),
        "compiler": command_output([compiler, "--version"]),
        "openmp_macro": openmp,
        "mpi": command_output([args.launcher, "--version"]),
        "python": platform.python_version(),
        "release_cxx_flags": flags.split("=", 1)[-1] if flags else None,
        "environment": {key: environment.get(key) for key in
                        ("OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES", "OMP_THREAD_LIMIT")},
        "mpi_launcher_arguments": args.mpi_arg,
        "repetitions": args.repeats,
        "warmups": 1,
        "verification": "SHA-256 of canonical P5 output from one untimed warmup per configuration",
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def benchmark(args):
    allowed_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (
        os.cpu_count() or 1
    )
    worker_limit = min(args.max_workers, allowed_cpus)
    if worker_limit < 2:
        raise ValueError("At least two available logical CPUs are required for the process and thread sweeps")
    configs = [config for config in CONFIGS if config[1] * config[2] <= worker_limit]
    hybrid = ("hybrid", 2, 2)
    if hybrid not in configs:
        if not args.allow_oversubscribed_hybrid:
            raise ValueError("The 2x2 run needs four workers. Pass --allow-oversubscribed-hybrid to include and label it on this machine")
        configs.append(hybrid)

    environment = {**os.environ, "OMP_DYNAMIC": "FALSE"}
    meta = machine_info(args, environment, allowed_cpus)
    meta["input_sha256"] = {str(path): digest(path) for path in args.inputs}
    if len(set(path.name for path in args.inputs)) != len(args.inputs):
        raise ValueError("Input files must have unique names")

    raw = []
    summary = []
    order = random.Random(42)
    with tempfile.TemporaryDirectory(prefix="pdc-benchmark-") as temp:
        check_path = Path(temp) / "check.pgm"
        for path in args.inputs:
            for name in FILTERS:
                print(f"{path.name} / {name}", flush=True)
                checksums = {}
                for config in configs:
                    execute(args, path, name, config, environment, check_path)
                    checksums[config] = digest(check_path)
                    if checksums[config] != checksums[SERIAL]:
                        raise RuntimeError(f"Output mismatch for {path}, {name}, {config}")

                samples = {config: [] for config in configs}
                for repetition in range(1, args.repeats + 1):
                    shuffled = configs.copy()
                    order.shuffle(shuffled)
                    for config in shuffled:
                        timing = execute(args, path, name, config, environment)
                        samples[config].append(timing["elapsed_sec"])
                        raw.append({
                            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "input": path.name,
                            "width": timing["width"], "height": timing["height"],
                            "filter": name, "mode": config[0], "ranks": config[1],
                            "threads": timing["threads_min"], "repetition": repetition,
                            "oversubscribed": config[1] * config[2] > allowed_cpus,
                            "scope": timing["scope"], "elapsed_sec": timing["elapsed_sec"],
                            "verified_warmup": True, "checksum_sha256": checksums[config],
                            "host_config_id": meta["config_id"],
                        })
                baseline = median(samples[SERIAL])
                for config, times in samples.items():
                    mode, ranks, threads = config
                    speedup = baseline / median(times)
                    summary.append({
                        "input": path.name, "filter": name, "scope": timing["scope"],
                        "width": timing["width"], "height": timing["height"],
                        "mode": mode, "ranks": ranks, "threads": threads,
                        "workers": ranks * threads, "available_logical_cpus": allowed_cpus,
                        "oversubscribed": ranks * threads > allowed_cpus,
                        "measurements": len(times),
                        "median_sec": median(times), "mean_sec": mean(times),
                        "std_sec": stdev(times) if len(times) > 1 else 0,
                        "speedup": speedup, "efficiency_percent": 100 * speedup / (ranks * threads),
                    })

    args.results.mkdir(parents=True, exist_ok=True)
    write_csv(args.results / "raw_timings.csv", raw)
    write_csv(args.results / "summary.csv", summary)
    (args.results / "machine.json").write_text(json.dumps(meta, indent=2) + "\n",
                                              encoding="utf-8")
    print(f"Wrote {len(raw)} timings and {len(summary)} summaries to {args.results}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", metavar="PGM", nargs="+", type=Path)
    parser.add_argument("--exe", type=Path, default=Path("build/pdc_image"))
    parser.add_argument("--launcher", default="mpirun")
    parser.add_argument("--np-flag", default="-np")
    parser.add_argument("--mpi-arg", action="append", default=[],
                        help="repeat as --mpi-arg=VALUE for launcher options")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--allow-oversubscribed-hybrid", action="store_true",
                        help="include and label a 2x2 run when fewer than four logical CPUs are available")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout < 1:
        parser.error("--repeats and --timeout must be positive")
    try:
        benchmark(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Benchmark error: {error}\n")
