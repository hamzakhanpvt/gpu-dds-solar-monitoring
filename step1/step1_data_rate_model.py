"""
Step 1 - Requirements & data-rate model for the DDS solar monitoring system.
(v2: payload sizes now match the real solar.idl / solar_pub.py)

Compares three message designs for N panels sampled every T seconds:
  A  current   : one SolarData per panel, data as a JSON string (solar.idl today)
  B  typed     : one typed, keyed sample per panel (no JSON)
  C  batched   : one struct-of-arrays sample per publisher group per tick

Overhead numbers are planning estimates; Step 2 replaces them with measurements.
Usage:  python step1_data_rate_model.py      (no GPU or DDS needed)
"""

PANEL_COUNTS = [10, 100, 1_000, 10_000, 100_000]
SAMPLING_INTERVALS_S = {"1 s (real-time)": 1.0, "1 min (IEC Class A record)": 60.0}
PANELS_PER_GROUP = 250                     # existing design: 4 groups x 250

# A: CDR of {string panel_id ("P0001"), string payload (JSON, ~148 chars measured)}
BYTES_A = (4 + 6) + (4 + 149)              # length prefixes + chars + NUL
# B: int32 id + 3 x float32 + int32 status + int64 timestamp
BYTES_B = 4 + 3 * 4 + 4 + 8
# C: per panel inside a batch: 3 x float32 + uint8 status (+ id implied by index)
BYTES_C_PER_PANEL = 3 * 4 + 1
BYTES_C_HEADER = 4 + 8 + 4 * 4             # group id, timestamp, sequence lengths

PER_MSG_OVERHEAD_B = 84                    # RTPS + INFO_TS + DATA hdr + UDP/IP (approx.)


def human(bps: float) -> str:
    for unit in ("B/s", "KB/s", "MB/s", "GB/s"):
        if bps < 1000:
            return f"{bps:7.1f} {unit}"
        bps /= 1000
    return f"{bps:7.1f} TB/s"


def main() -> None:
    print(f"Per-panel payload: A={BYTES_A} B (JSON), B={BYTES_B} B (typed), "
          f"C={BYTES_C_PER_PANEL} B (+{BYTES_C_HEADER} B per batch)\n")
    for label, T in SAMPLING_INTERVALS_S.items():
        print(f"=== Sampling interval: {label} ===")
        print(f"{'N':>8} | {'msgs/s A,B':>10} | {'wire A':>12} | {'wire B':>12} | "
              f"{'msgs/s C':>8} | {'wire C':>12}")
        print("-" * 78)
        for n in PANEL_COUNTS:
            r = n / T
            groups = -(-n // PANELS_PER_GROUP)
            rc = groups / T
            wa = r * (BYTES_A + PER_MSG_OVERHEAD_B)
            wb = r * (BYTES_B + PER_MSG_OVERHEAD_B)
            wc = rc * (BYTES_C_HEADER + PER_MSG_OVERHEAD_B) + r * BYTES_C_PER_PANEL
            print(f"{n:>8,} | {r:>10,.1f} | {human(wa):>12} | {human(wb):>12} | "
                  f"{rc:>8,.2f} | {human(wc):>12}")
        print()

    print("=== Raw daily volume at 1 s sampling ===")
    for n in PANEL_COUNTS:
        a, c = n * BYTES_A * 86_400 / 1e9, n * BYTES_C_PER_PANEL * 86_400 / 1e9
        print(f"{n:>8,} panels: A {a:8.2f} GB/day   C {c:8.2f} GB/day")


if __name__ == "__main__":
    main()
