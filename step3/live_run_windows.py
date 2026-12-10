"""
Full live DDS run on one Windows PC (Python version of live_run_windows.ps1; works from
cmd / Anaconda Prompt as well as PowerShell).:
4 publishers (simulator v2, day 160 from 11:00) + 1 subscriber with the trained
models, tuned QoS, 2,500 panels per message, 1 s ticks, anomaly scoring from tick 180.

Usage:
  set RTI_LICENSE_FILE=C:\\path\\to\\rti_license.dat
  python live_run_windows.py --panels 100000 --mode gpu-pinned
  python live_run_windows.py --panels 100000 --mode cpu
  python live_run_windows.py --panels 1000000 --mode gpu-pinned --py "C:\\path\\to\\python.exe"
"""
import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import time

QUIET_RE = re.compile(r"RTI LICENSE|license limits|Discovering a maximum|evaluations@rti\.com")


def resolve_python(requested_py: str, script_dir: str) -> str | None:
    if requested_py and requested_py.strip():
        cand = requested_py.strip()
        if os.path.isfile(cand):
            return os.path.abspath(cand)
        found = shutil.which(cand)
        return os.path.abspath(found) if found else None

    venv_py = os.path.join(script_dir, ".venv", "Scripts", "python.exe")
    if os.path.isfile(venv_py):
        return os.path.abspath(venv_py)

    if sys.executable and os.path.isfile(sys.executable):
        return os.path.abspath(sys.executable)

    found = shutil.which("python")
    return os.path.abspath(found) if found else None


def terminate_procs(procs):
    for proc in procs:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def read_lines(path: str) -> list[str]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return [line.rstrip("\r\n") for line in fh]


def main():
    ap = argparse.ArgumentParser(description="Run live DDS solar analytics benchmark on Windows.")
    ap.add_argument("--panels", type=int, default=100000)
    ap.add_argument("--mode", choices=["gpu-pinned", "gpu-pageable", "cpu"], default="gpu-pinned")
    ap.add_argument("--duration", type=int, default=480)
    ap.add_argument("--live-port", type=int, default=0,
                    help="also serve the live web view on this port (open http://localhost:PORT/)")
    ap.add_argument("--py", default="", help="Path or command for Python executable (defaults to current/venv Python)")
    args = ap.parse_args()

    license_file = os.environ.get("RTI_LICENSE_FILE", "")
    if not license_file or not os.path.isfile(license_file):
        print(
            "Set RTI_LICENSE_FILE to the license file first, e.g.: "
            "$env:RTI_LICENSE_FILE = 'C:\\...\\rti_license.dat'",
            file=sys.stderr,
        )
        sys.exit(1)

    here = os.path.dirname(os.path.abspath(__file__))
    py_exe = resolve_python(args.py, here)
    if not py_exe:
        print(f"Could not find a valid Python executable for --py '{args.py}'.", file=sys.stderr)
        sys.exit(1)

    env = os.environ.copy()
    env["SOLAR_DOMAIN"] = "49"

    ppg = 2500
    qos = "solar_batch_qos_tuned.xml"
    tag = f"N{args.panels}_{args.mode}_p1_x1_desktop"
    results_dir = os.path.join(here, "results")
    os.makedirs(results_dir, exist_ok=True)

    probe = subprocess.run(
        [
            py_exe,
            "-c",
            "import sys, time, platform; print('python exe:', sys.executable, "
            "'| clock resolution (s):', time.get_clock_info('time').resolution, "
            "'| python', platform.python_version())",
        ],
        cwd=here,
        env=env,
        text=True,
        capture_output=True,
    )
    if probe.returncode != 0:
        print(f"Python probe failed (exit {probe.returncode}):\n{probe.stderr}", file=sys.stderr)
        sys.exit(probe.returncode)
    print(probe.stdout.strip())

    print(f"################ {tag}  (day 160 from 11:00, {args.duration} s) ################")

    sub_out = os.path.join(results_dir, f"{tag}_sub.log")
    sub_err = os.path.join(results_dir, f"{tag}_sub.err")
    out_prefix = os.path.join("results", tag)

    sub_args = [
        py_exe,
        "solar_live_sub.py",
        "--panels", str(args.panels),
        "--ppg", str(ppg),
        "--qos", qos,
        "--mode", args.mode,
        "--models", "models",
        "--period", "1",
        "--duration", str(args.duration + 60),
        "--out", out_prefix,
    ]
    if args.live_port:
        sub_args += ["--live-port", str(args.live_port)]
        print(f"live view: open http://localhost:{args.live_port}/ in a browser (first ticks in ~30 s)")

    pubs = []
    sub_proc = None
    sub_out_fh = open(sub_out, "w", encoding="utf-8")
    sub_err_fh = open(sub_err, "w", encoding="utf-8")
    pub_handles = []

    try:
        sub_proc = subprocess.Popen(
            sub_args,
            cwd=here,
            env=env,
            stdout=sub_out_fh,
            stderr=sub_err_fh,
        )
        time.sleep(15)  # subscriber warms up its kernels first

        start_ts = int(time.time()) + 12  # common first tick for all publishers
        for p in range(4):
            p_out = os.path.join(results_dir, f"{tag}_pub{p}.log")
            p_err = os.path.join(results_dir, f"{tag}_pub{p}.err")
            p_out_fh = open(p_out, "w", encoding="utf-8")
            p_err_fh = open(p_err, "w", encoding="utf-8")
            pub_handles.extend([p_out_fh, p_err_fh])

            pub_args = [
                py_exe,
                "solar_batch_pub.py",
                "--panels", str(args.panels),
                "--ppg", str(ppg),
                "--qos", qos,
                "--nprocs", "4",
                "--proc", str(p),
                "--sim", "v2",
                "--sim-start-day", "160",
                "--sim-start-hour", "11",
                "--period", "1",
                "--time-scale", "1",
                "--duration", str(args.duration),
                "--start-at", str(start_ts),
                "--wait-sub", "30",
            ]
            pubs.append(
                subprocess.Popen(
                    pub_args,
                    cwd=here,
                    env=env,
                    stdout=p_out_fh,
                    stderr=p_err_fh,
                )
            )

        est_min = round((args.duration + 90) / 60)
        print(f"running... (about {est_min} min; the window stays quiet until the end)")
        sub_proc.wait()
    except KeyboardInterrupt:
        print("\nInterrupted; stopping child processes...")
    finally:
        terminate_procs(pubs)
        terminate_procs([sub_proc] if sub_proc is not None else [])
        for fh in [sub_out_fh, sub_err_fh, *pub_handles]:
            try:
                fh.close()
            except Exception:
                pass

    log_lines = read_lines(sub_out)
    summary_idx = next((idx for idx, line in enumerate(log_lines) if "SUMMARY" in line), None)
    if summary_idx is not None:
        start_line = max(0, summary_idx - 1)
        for line in log_lines[start_line:]:
            if line and not QUIET_RE.search(line):
                print(line)
    else:
        print("No SUMMARY in the subscriber log. Last lines:")
        for line in log_lines[-25:]:
            print(line)
        err_lines = read_lines(sub_err)
        for line in err_lines[-25:]:
            print(line, file=sys.stderr)

    for p in range(4):
        pub_log = os.path.join(results_dir, f"{tag}_pub{p}.log")
        for line in read_lines(pub_log):
            if "DONE" in line:
                print(line)


if __name__ == "__main__":
    main()