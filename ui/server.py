"""Serve the local ParallelPixel demo and call the existing C++ program."""

import argparse
import base64
import filecmp
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import signal
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
UI = Path(__file__).resolve().parent
UPLOAD_LIMIT = 16 * 1024 * 1024
PIXEL_LIMIT = 16_777_216
TIMEOUT_SECONDS = 90
WORKERS = {"1", "2", "4"}
RUN_SLOT = BoundedSemaphore(1)
BENCHMARK_CONFIGS = ((1, 2), (2, 1), (2, 2))
BENCHMARK_RUNS = 5

STATIC = {
    "/": (UI / "index.html", "text/html; charset=utf-8"),
    "/styles.css": (UI / "styles.css", "text/css; charset=utf-8"),
    "/app.js": (UI / "app.js", "text/javascript; charset=utf-8"),
    "/samples/astronaut.png": (UI / "samples/astronaut.png", "image/png"),
    "/samples/brick.png": (UI / "samples/brick.png", "image/png"),
    "/samples/rocket.jpg": (UI / "samples/rocket.jpg", "image/jpeg"),
    "/benchmarks/speedup.png": (ROOT / "results/speedup.png", "image/png"),
}


def logical_cpus():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def parse_settings(query):
    values = parse_qs(query)
    choice = values.get("filter", ["blur"])[0]
    ranks = values.get("ranks", ["2"])[0]
    threads = values.get("threads", ["2"])[0]
    if choice not in ("blur", "edge", "sharpen"):
        raise ValueError("Choose blur, edge detection or sharpen.")
    if ranks not in WORKERS or threads not in WORKERS:
        raise ValueError("Ranks and threads must be 1, 2 or 4.")
    return choice, int(ranks), int(threads)


def prepare_input(payload, destination):
    try:
        with Image.open(BytesIO(payload)) as image:
            if image.format not in ("JPEG", "PNG"):
                raise ValueError("Choose a JPG or PNG image.")
            if image.width * image.height > PIXEL_LIMIT:
                raise ValueError("Choose an image with at most 16,777,216 pixels.")
            oriented = ImageOps.exif_transpose(image)
            gray = oriented.convert("L")
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                white = Image.new("L", rgba.size, 255)
                white.paste(gray, mask=rgba.getchannel("A"))
                gray = white
            gray.save(destination, format="PPM")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("The file could not be read as a JPG or PNG image.") from error
    return gray.size


def run_filter(command):
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True,
                          env={**os.environ, "OMP_DYNAMIC": "FALSE"}) as process:
        try:
            out, err = process.communicate(timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as error:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise RuntimeError("Processing timed out. Try a smaller image or fewer workers.") from error

    if process.returncode:
        if err.strip():
            print(err.strip(), flush=True)
        raise RuntimeError("The C++ processor exited with an error. Check the server terminal.")
    try:
        result = json.loads(out.strip())
    except json.JSONDecodeError as error:
        raise RuntimeError("The processor did not return a timing record.") from error
    if not math.isfinite(result["elapsed_sec"]) or result["elapsed_sec"] <= 0:
        raise RuntimeError("The processor returned an invalid timing.")
    return result


def encode_png(path):
    with Image.open(path) as image:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def compare_commands(executable, launcher, source, filter_name, ranks, threads):
    common = [str(executable), "--input", str(source), "--filter", filter_name]
    sequential = [*common, "--mode", "sequential"]
    hybrid = [
        launcher, "--use-hwthread-cpus", "--bind-to", "none", "--oversubscribe",
        "-np", str(ranks), *common, "--mode", "hybrid", "--threads", str(threads),
    ]
    return sequential, hybrid


def row_partitions(height, ranks):
    # Keep this in step with the balanced row partition in src/hybrid.cpp.
    base, remainder = divmod(height, ranks)
    partitions, start = [], 0
    for rank in range(ranks):
        stop = start + base + (rank < remainder)
        partitions.append({
            "rank": rank, "start": start, "end": stop - 1,
            "halo_above": start - 1 if rank > 0 else None,
            "halo_below": stop if rank + 1 < ranks else None,
        })
        start = stop
    return partitions


def compare(payload, settings, executable, launcher):
    filter_name, ranks, threads = settings
    with TemporaryDirectory(prefix="parallelpixel-run-") as directory:
        work = Path(directory)
        source = work / "input.pgm"
        width, height = prepare_input(payload, source)
        if ranks > height:
            raise ValueError("The number of MPI ranks cannot exceed the image height.")

        sequential_path = work / "sequential.pgm"
        hybrid_path = work / "hybrid.pgm"
        sequential_cmd, hybrid_cmd = compare_commands(executable, launcher, source, filter_name, ranks, threads)
        sequential = run_filter([*sequential_cmd, "--output", str(sequential_path)])
        hybrid = run_filter([*hybrid_cmd, "--output", str(hybrid_path)])
        matches = filecmp.cmp(sequential_path, hybrid_path, shallow=False)
        hybrid_png = encode_png(hybrid_path)
        return {
            "width": width, "height": height, "filter": filter_name,
            "matches": matches, "sequential": sequential, "hybrid": hybrid,
            "speedup": sequential["elapsed_sec"] / hybrid["elapsed_sec"],
            "hybrid_png": hybrid_png,
            "sequential_png": None if matches else encode_png(sequential_path),
            "partitions": row_partitions(height, ranks),
        }


def benchmark(payload, filter_name, executable, launcher):
    with TemporaryDirectory(prefix="parallelpixel-benchmark-") as directory:
        work = Path(directory)
        source = work / "input.pgm"
        width, height = prepare_input(payload, source)
        if height < 2:
            raise ValueError("Benchmark Mode needs an image with at least two rows.")
        baseline = work / "baseline.pgm"
        checked = work / "checked.pgm"
        sequential_cmd, _ = compare_commands(executable, launcher, source, filter_name, 1, 1)
        run_filter([*sequential_cmd, "--output", str(baseline)])
        sequential = median(run_filter(sequential_cmd)["elapsed_sec"] for _ in range(BENCHMARK_RUNS))
        configs = []
        cpus = logical_cpus()
        for ranks, threads in BENCHMARK_CONFIGS:
            _, hybrid_cmd = compare_commands(executable, launcher, source, filter_name, ranks, threads)
            run_filter([*hybrid_cmd, "--output", str(checked)])
            matches = filecmp.cmp(baseline, checked, shallow=False)
            samples = [run_filter(hybrid_cmd) for _ in range(BENCHMARK_RUNS)]
            elapsed = median(run["elapsed_sec"] for run in samples)
            speedup = sequential / elapsed
            if any(run["threads_min"] != threads or run["threads_max"] != threads for run in samples):
                raise RuntimeError("OpenMP used a different thread count. Check the runtime environment.")
            configs.append({
                "ranks": ranks, "threads": threads, "elapsed_sec": elapsed,
                "speedup": speedup, "efficiency": speedup / (ranks * threads),
                "oversubscribed": ranks * threads > cpus, "matches": matches,
            })
        return {
            "width": width, "height": height, "filter": filter_name,
            "runs": BENCHMARK_RUNS, "logical_cpus": cpus, "sequential_sec": sequential,
            "configs": configs,
        }


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, executable, launcher, **kwargs):
        self.executable = executable
        self.launcher = launcher
        super().__init__(*args, **kwargs)

    def send_body(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, data):
        self.send_body(status, "application/json; charset=utf-8", json.dumps(data).encode())

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/info":
            self.send_json(200, {"logical_cpus": logical_cpus()})
        elif path in STATIC and STATIC[path][0].is_file():
            file, content_type = STATIC[path]
            self.send_body(200, content_type, file.read_bytes())
        else:
            self.send_json(404, {"error": "Page not found."})

    def do_POST(self):
        request = urlsplit(self.path)
        if request.path not in ("/api/compare", "/api/benchmark"):
            self.send_json(404, {"error": "Page not found."})
            return
        if self.headers.get_content_type() != "application/octet-stream":
            self.send_json(415, {"error": "Expected a binary image upload."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= UPLOAD_LIMIT:
            self.send_json(413, {"error": "Choose an image file up to 16 MiB."})
            return
        if not RUN_SLOT.acquire(blocking=False):
            self.send_json(503, {"error": "Another comparison is running. Try again shortly."})
            return

        try:
            self.connection.settimeout(20)
            payload = self.rfile.read(size)
            settings = parse_settings(request.query)
            if request.path == "/api/benchmark":
                result = benchmark(payload, settings[0], self.executable, self.launcher)
            else:
                result = compare(payload, settings, self.executable, self.launcher)
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
        except TimeoutError:
            self.send_json(408, {"error": "The image upload timed out."})
        except (OSError, RuntimeError, KeyError) as error:
            self.send_json(500, {"error": str(error)})
        else:
            self.send_json(200, result)
        finally:
            RUN_SLOT.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--exe", type=Path, default=ROOT / "build/pdc_image")
    args = parser.parse_args()
    executable = args.exe.resolve()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        parser.error("Build the executable first: cmake --build build --parallel")
    launcher = shutil.which("mpirun")
    if not launcher:
        parser.error("Open MPI is required. Install openmpi-bin in Ubuntu.")
    handler = partial(Handler, executable=executable, launcher=launcher)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"ParallelPixel UI: http://localhost:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
