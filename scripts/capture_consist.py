
#!/usr/bin/env python3
import time, json, hashlib, re, struct
from pathlib import Path
import numpy as np
import serial

PORT = __import__("os").environ["ESPPORT"]
BAUD = 115200
WD = Path(__file__).resolve().parents[1]
OUTDIR = WD / "consistency"
OUTDIR.mkdir(exist_ok=True)
RAW = OUTDIR / "consist_uart.txt"
SUM = OUTDIR / "consist_capture_summary.json"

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
    t_end = t0 + 25 * 60
    print("consist capture start", flush=True)
    last_beat = time.time()
    done = False
    while time.time() < t_end and not done:
        chunk = ser.read(65536)
        if chunk:
            buf.extend(chunk)
            while True:
                nl = buf.find(10)
                if nl < 0:
                    break
                s = bytes(buf[:nl]).decode("ascii", "ignore").strip()
                del buf[:nl+1]
                if not s:
                    continue
                lines.append(s)
                if s.startswith(("META", "A ", "B ", "SUMA", "SUMB", "DUMP", "WIN_DONE", "END_EXPORT", "ALLOC", "PSRAM", "Guru", "assert")):
                    print(s[:240], flush=True)
                if s == "END_EXPORT":
                    done = True
                    break
        else:
            time.sleep(0.01)
        if time.time() - last_beat > 20:
            print(f"heartbeat lines={len(lines)} elapsed={int(time.time()-t0)}s", flush=True)
            last_beat = time.time()
            RAW.write_text("\n".join(lines) + "\n")
    ser.close()
    RAW.write_text("\n".join(lines) + "\n")

    # parse REC lines
    rec_re = re.compile(r"^REC (IN|OUT|G|Y) (\d+) (\d+) (\d+) (\d+) ([0-9a-fA-F]{8}) ([0-9a-fA-F]+)$")
    parts = {}  # (tag,win) -> {part: bytes, nparts}
    for s in lines:
        m = rec_re.match(s)
        if not m:
            continue
        tag, win, part, nparts, n, crc, hexdata = m.groups()
        win=int(win); part=int(part); nparts=int(nparts); n=int(n)
        data = bytes.fromhex(hexdata)
        if len(data) != n:
            continue
        # verify crc32
        crc_calc = 0xFFFFFFFF
        for b in data:
            crc_calc ^= b
            for _ in range(8):
                mask = -(crc_calc & 1) & 0xFFFFFFFF
                crc_calc = ((crc_calc >> 1) ^ (0xEDB88320 & mask)) & 0xFFFFFFFF
        crc_calc = (~crc_calc) & 0xFFFFFFFF
        if f"{crc_calc:08x}" != crc.lower():
            print("CRC_MISMATCH", tag, win, part, crc, f"{crc_calc:08x}")
            continue
        key = (tag, win)
        parts.setdefault(key, {"nparts": nparts, "chunks": {}})
        parts[key]["chunks"][part] = data

    def assemble(tag, win, expect_len):
        info = parts.get((tag, win))
        if not info:
            return None
        chunks = info["chunks"]
        nparts = info["nparts"]
        if len(chunks) != nparts or any(i not in chunks for i in range(nparts)):
            return None
        data = b"".join(chunks[i] for i in range(nparts))
        if len(data) != expect_len:
            return None
        return data

    in_b, out_b, gs, y_b = {}, {}, {}, {}
    for w in range(40):
        d = assemble("IN", w, 2400)
        if d is not None: in_b[w] = d
        d = assemble("OUT", w, 1200)
        if d is not None: out_b[w] = d
        d = assemble("G", w, 4)
        if d is not None: gs[w] = struct.unpack("<f", d)[0]
        d = assemble("Y", w, 3600*4)
        if d is not None: y_b[w] = d

    summary = {
        "n_lines": len(lines),
        "elapsed_s": int(time.time()-t0),
        "end_export": any(s=="END_EXPORT" for s in lines),
        "n_in": len(in_b), "n_out": len(out_b), "n_g": len(gs), "n_y": len(y_b),
        "missing_in": [i for i in range(40) if i not in in_b],
        "missing_out": [i for i in range(40) if i not in out_b],
        "missing_g": [i for i in range(40) if i not in gs],
        "missing_y": [i for i in range(40) if i not in y_b],
        "key_lines": [s for s in lines if s.startswith(("META","SUMA","SUMB","A ","B ","ALLOC","PSRAM","Guru"))],
    }
    if len(in_b)==40:
        In = np.stack([np.frombuffer(in_b[w], dtype=np.int8) for w in range(40)], 0)
        np.save(OUTDIR/"board_modeB_in_codes.npy", In)
        summary["in_sha"] = hashlib.sha256(In.tobytes(order="C")).hexdigest()
    if len(out_b)==40:
        Out = np.stack([np.frombuffer(out_b[w], dtype=np.int8) for w in range(40)], 0)
        np.save(OUTDIR/"board_modeB_out_codes.npy", Out)
        summary["out_sha"] = hashlib.sha256(Out.tobytes(order="C")).hexdigest()
    if len(gs)==40:
        G = np.array([gs[w] for w in range(40)], np.float32)
        np.save(OUTDIR/"board_modeB_g.npy", G)
        summary["g_sha"] = hashlib.sha256(G.tobytes(order="C")).hexdigest()
    if len(y_b)==40:
        Y = np.stack([np.frombuffer(y_b[w], dtype="<f4") for w in range(40)], 0)
        np.save(OUTDIR/"board_modeB_y.npy", Y)
        summary["y_finite"] = bool(np.isfinite(Y).all())
        summary["y_sha"] = hashlib.sha256(Y.tobytes(order="C")).hexdigest()
    SUM.write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
