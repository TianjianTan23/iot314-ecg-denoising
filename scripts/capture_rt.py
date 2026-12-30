
#!/usr/bin/env python3
import time, json
from pathlib import Path
import serial

PORT = __import__("os").environ["ESPPORT"]
BAUD = 115200
WD = Path(__file__).resolve().parents[1]
OUT = WD / "scheduling" / "rt_uart.txt"
SUM = WD / "scheduling" / "rt_capture_summary.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

def main():
    ser = serial.Serial(PORT, BAUD, timeout=0.5)
    ser.dtr = False
    ser.rts = True
    time.sleep(0.08)
    ser.rts = False
    time.sleep(0.5)
    ser.reset_input_buffer()
    lines = []
    buf = bytearray()
    t0 = time.time()
    t_end = t0 + 70 * 60
    print("rt capture start", flush=True)
    last_beat = time.time()
    while time.time() < t_end:
        chunk = ser.read(16384)
        if chunk:
            buf.extend(chunk)
            while True:
                nl = buf.find(10)
                if nl < 0:
                    break
                s = bytes(buf[:nl]).decode("ascii", "ignore").strip()
                del buf[:nl + 1]
                if not s:
                    continue
                lines.append(s)
                if s.startswith(("SEG_", "RT_", "Guru", "assert", "E (")):
                    print(s[:300], flush=True)
                if s == "RT_ALL_DONE":
                    time.sleep(1.0)
                    t_end = time.time()
        else:
            time.sleep(0.02)
        if time.time() - last_beat > 30:
            print(f"heartbeat lines={len(lines)} elapsed={int(time.time()-t0)}s", flush=True)
            last_beat = time.time()
            OUT.write_text(chr(10).join(lines) + chr(10))
    ser.close()
    OUT.write_text(chr(10).join(lines) + chr(10))
    summary = {
        "n_lines": len(lines),
        "n_rt_win": sum(1 for s in lines if s.startswith("RT_WIN")),
        "n_method_done": sum(1 for s in lines if s.startswith("RT_METHOD_DONE")),
        "n_round_done": sum(1 for s in lines if s.startswith("RT_ROUND_DONE")),
        "all_done": any(s == "RT_ALL_DONE" for s in lines),
        "elapsed_s": int(time.time() - t0),
        "key_lines": [s for s in lines if s.startswith(("SEG_BOOT", "RT_ARENA", "RT_W8", "RT_ROUND", "RT_METHOD_DONE", "RT_METHOD_TIMING", "RT_WARMUP", "RT_ALL", "RT_FAIL", "RT_ABORT", "RT_MEM", "Guru"))],
    }
    SUM.write_text(json.dumps(summary, indent=2) + chr(10))
    print(json.dumps({k: summary[k] for k in summary if k != "key_lines"}, indent=2), flush=True)
    print("KEY_COUNT", len(summary["key_lines"]), flush=True)

if __name__ == "__main__":
    main()
