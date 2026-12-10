"""
Measure the clock difference between two machines over the network (NTP-style),
so latencies measured across machines (publisher on the Jetson, subscriber on the
laptop) can be corrected. Python 3.6+, standard library only.

On the PUBLISHER machine (e.g. the Jetson):
    python3 clock_offset.py serve --port 19999
On the SUBSCRIBER machine (e.g. the laptop):
    python clock_offset.py measure <publisher-ip> --port 19999 --n 300

For each probe:  t0 = client send, t1 = server receive, t2 = server send, t3 = client receive
    offset = ((t1 - t0) + (t2 - t3)) / 2      (server clock minus client clock)
    rtt    = (t3 - t0) - (t2 - t1)
Probes with the smallest round-trip times are the most accurate, so the result is
the median offset over the fastest 20 % of probes. Pass it to the subscriber as
    --clock-offset-ms <offset>
Note: on Windows, Python's wall clock ticks in 15.6 ms steps (Python < 3.13), so a
single probe can be off by up to ~16 ms; the median over many probes is better,
and the remaining uncertainty is reported (spread of the fastest probes).
"""
import argparse
import socket
import statistics
import struct
import time


def serve(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", port))
    print("clock server on UDP port %d (Ctrl+C to stop)" % port, flush=True)
    while True:
        data, addr = s.recvfrom(64)
        t1 = time.time_ns()
        if len(data) >= 8:
            s.sendto(data[:8] + struct.pack("!qq", t1, time.time_ns()), addr)


def measure(host, port, n):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(1.0)
    probes = []
    for _ in range(n):
        t0 = time.time_ns()
        try:
            s.sendto(struct.pack("!q", t0), (host, port))
            data, _ = s.recvfrom(64)
        except socket.timeout:
            continue
        t3 = time.time_ns()
        (e0,), (t1, t2) = struct.unpack("!q", data[:8]), struct.unpack("!qq", data[8:24])
        if e0 != t0:
            continue
        probes.append((((t1 - t0) + (t2 - t3)) / 2e6, ((t3 - t0) - (t2 - t1)) / 1e6))
        time.sleep(0.02)
    if not probes:
        print("no answer from %s:%d (server running? firewall?)" % (host, port))
        return
    probes.sort(key=lambda p: p[1])
    best = probes[:max(5, len(probes) // 5)]
    offs = [p[0] for p in best]
    off = statistics.median(offs)
    print("probes %d   round trip median %.2f ms (fastest %.2f ms)"
          % (len(probes), statistics.median(p[1] for p in probes), probes[0][1]))
    print("clock offset (server - this machine): %.1f ms   spread of fastest probes %.1f .. %.1f ms"
          % (off, min(offs), max(offs)))
    print("use:  --clock-offset-ms %.1f" % off)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("role", choices=["serve", "measure"])
    a.add_argument("host", nargs="?")
    a.add_argument("--port", type=int, default=19999)
    a.add_argument("--n", type=int, default=300)
    args = a.parse_args()
    if args.role == "serve":
        serve(args.port)
    else:
        if not args.host:
            a.error("measure needs the server's IP address")
        measure(args.host, args.port, args.n)


if __name__ == "__main__":
    main()
