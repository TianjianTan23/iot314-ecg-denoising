#!/usr/bin/env python3
"""Accelerated sel32-only TFR7 replay (358 windows)."""
from __future__ import annotations
import json, struct, time, hashlib
from pathlib import Path
import numpy as np
import serial

MAGIC = b"TFR7"
TYPE_IN, TYPE_RESULT, TYPE_PING, TYPE_ABORT = 0x01, 0x02, 0x10, 0x11
TYPE_ACK_IN, TYPE_NACK, TYPE_PONG, TYPE_READY = 0x81, 0x82, 0x90, 0x91
RESULT_N = 2400 + 1200 + 4 + 3600 * 4 + 4 + 4
PORT = __import__("os").environ["ESPPORT"]
BAUD = 115200
WD = Path(__file__).resolve().parents[1]
OUT = WD / "sel32_replay"
OUT.mkdir(parents=True, exist_ok=True)
N = 358

def crc32_ieee(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            mask = (-(crc & 1)) & 0xFFFFFFFF
            crc = ((crc >> 1) ^ (0xEDB88320 & mask)) & 0xFFFFFFFF
    return crc ^ 0xFFFFFFFF

def rolling_csum(data: bytes) -> int:
    c = 0
    for b in data:
        c = ((c * 131) + b) & 0xFFFFFFFF
    return c

def build_frame(typ: int, win: int, payload: bytes = b"") -> bytes:
    hdr = MAGIC + bytes([typ, 1]) + struct.pack("<II", win, len(payload))
    body = hdr + payload
    return body + struct.pack("<I", crc32_ieee(body))

class Tfr7:
    def __init__(self):
        self.ser = None
        self.rx = bytearray()
        self.ready_info = None
        self.stats = {"retries": 0, "nack": 0, "timeouts": 0, "crc_fail": 0, "resync": 0}

    def open(self):
        # CH343: opening may reset; explicit RTS pulse then keep RX so TFR7_READY is not lost.
        self.ser = serial.Serial(PORT, BAUD, timeout=0.05, write_timeout=5)
        self.ser.dtr = False
        self.ser.rts = True
        time.sleep(0.08)
        self.ser.rts = False
        time.sleep(0.2)
        self.rx.clear()

    def close(self):
        if self.ser and self.ser.is_open:
            self.ser.close()

    def _read_more(self, deadline: float):
        while time.time() < deadline:
            chunk = self.ser.read(16384)
            if chunk:
                self.rx.extend(chunk)
                return True
            time.sleep(0.005)
        return False

    def _pop_frame(self, deadline: float):
        while True:
            i = self.rx.find(MAGIC)
            if i < 0:
                if len(self.rx) > 3:
                    self.rx[:] = self.rx[-3:]
                if not self._read_more(deadline):
                    return None
                continue
            if i > 0:
                ascii_side = bytes(self.rx[:i])
                for line in ascii_side.split(b"\n"):
                    if line.startswith(b"TFR7_READY"):
                        self.ready_info = line.decode("utf-8", "replace")
                        print(self.ready_info, flush=True)
                self.rx = self.rx[i:]
                self.stats["resync"] += 1
            if len(self.rx) < 14:
                if not self._read_more(deadline):
                    return None
                continue
            typ = self.rx[4]
            ver = self.rx[5]
            win, nbytes = struct.unpack_from("<II", self.rx, 6)
            total = 14 + nbytes + 4
            # Reject ascii collisions like "TFR7_READY..." (ver/type not a real frame)
            known = {TYPE_IN, TYPE_RESULT, TYPE_PING, TYPE_ABORT, TYPE_ACK_IN, TYPE_NACK, TYPE_PONG, TYPE_READY}
            if ver != 1 or typ not in known or nbytes > 200000:
                self.rx = self.rx[1:]
                self.stats["crc_fail"] += 1
                continue
            while len(self.rx) < total:
                if not self._read_more(deadline):
                    return None
            frame = bytes(self.rx[:total])
            del self.rx[:total]
            body, crc_got = frame[:-4], struct.unpack("<I", frame[-4:])[0]
            if crc_got != crc32_ieee(body):
                self.stats["crc_fail"] += 1
                continue
            return {"type": typ, "win": win, "payload": body[14:]}

    def wait_ready(self, timeout=20.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            fr = self._pop_frame(min(deadline, time.time() + 1.0))
            if fr and fr["type"] == TYPE_READY:
                self.ready_info = fr["payload"].decode("utf-8", "replace")
                print("READY_FRAME", self.ready_info, flush=True)
                return True
            if self.ready_info:
                return True
        return False

    def infer_window(self, win: int, x: np.ndarray, max_attempts=5, timeout=10.0):
        payload = np.asarray(x, dtype="<f4").reshape(-1).tobytes()
        assert len(payload) == 14400
        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                self.stats["retries"] += 1
            self.ser.write(build_frame(TYPE_IN, win, payload))
            self.ser.flush()
            deadline = time.time() + timeout
            got_ack = False
            while time.time() < deadline:
                fr = self._pop_frame(min(deadline, time.time() + 1.0))
                if fr is None:
                    continue
                if fr["type"] == TYPE_ACK_IN and fr["win"] == win:
                    got_ack = True
                    break
                if fr["type"] == TYPE_NACK and fr["win"] == win:
                    self.stats["nack"] += 1
                    break
            if not got_ack:
                self.stats["timeouts"] += 1
                continue
            deadline = time.time() + timeout
            while time.time() < deadline:
                fr = self._pop_frame(min(deadline, time.time() + 1.0))
                if fr is None:
                    continue
                if fr["type"] == TYPE_RESULT and fr["win"] == win and len(fr["payload"]) == RESULT_N:
                    p = fr["payload"]
                    in_codes = np.frombuffer(p[0:2400], dtype=np.int8).copy()
                    out_codes = np.frombuffer(p[2400:3600], dtype=np.int8).copy()
                    g = struct.unpack_from("<f", p, 3600)[0]
                    y = np.frombuffer(p[3604:3604 + 14400], dtype="<f4").copy()
                    csum = struct.unpack_from("<I", p, 3604 + 14400)[0]
                    proc_us = struct.unpack_from("<I", p, 3604 + 14400 + 4)[0]
                    calc = rolling_csum(p[: 3604 + 14400])
                    if calc != csum:
                        self.stats["crc_fail"] += 1
                        continue
                    return {
                        "in_codes": in_codes,
                        "out_codes": out_codes,
                        "g": g,
                        "y": y,
                        "board_csum": csum,
                        "proc_us": proc_us,
                        "attempts": attempt,
                        "finite": bool(np.isfinite(y).all()),
                    }
            self.stats["timeouts"] += 1
        raise RuntimeError(f"infer failed win={win} stats={self.stats}")

def main():
    X = np.load(WD / "data/sel32/X_sel32.npy", mmap_mode="r")
    assert X.shape == (N, 3600)
    progress_path = OUT / "progress.json"
    t = Tfr7()
    t.open()
    if not t.wait_ready(30):
        # dump any leftover ascii for diagnosis
        leftover = bytes(t.rx[:500])
        (OUT / "no_ready_rx_head.bin").write_bytes(leftover)
        raise SystemExit("no READY")
    Y = np.memmap(OUT / "board_y.f32", dtype="<f4", mode="w+", shape=(N, 3600))
    IN = np.memmap(OUT / "board_in.i8", dtype="i1", mode="w+", shape=(N, 2400))
    OUTC = np.memmap(OUT / "board_out.i8", dtype="i1", mode="w+", shape=(N, 1200))
    G = np.memmap(OUT / "board_g.f32", dtype="<f4", mode="w+", shape=(N,))
    CS = np.memmap(OUT / "board_csum.u32", dtype="<u4", mode="w+", shape=(N,))
    PU = np.memmap(OUT / "board_proc_us.u32", dtype="<u4", mode="w+", shape=(N,))
    t0 = time.time()
    confirmed = []
    for i in range(N):
        r = t.infer_window(i, np.asarray(X[i], dtype=np.float32))
        Y[i] = r["y"]; IN[i] = r["in_codes"]; OUTC[i] = r["out_codes"]
        G[i] = r["g"]; CS[i] = r["board_csum"]; PU[i] = r["proc_us"]
        confirmed.append(i)
        if (i + 1) % 10 == 0 or i == N - 1:
            Y.flush(); IN.flush(); OUTC.flush(); G.flush(); CS.flush(); PU.flush()
            rate = (i + 1) / max(1e-6, time.time() - t0)
            eta = (N - i - 1) / max(rate, 1e-6)
            progress = {
                "confirmed": len(confirmed),
                "last": i,
                "rate_per_s": rate,
                "eta_min": eta / 60,
                "wall_s": time.time() - t0,
                "stats": t.stats,
                "ready": t.ready_info,
            }
            progress_path.write_text(json.dumps(progress, indent=2) + "\n")
            print(f"commit n={i+1}/{N} rate={rate:.2f}/s eta={eta/60:.1f}min stats={t.stats}", flush=True)
    summary = {
        "n": N,
        "completed": len(confirmed),
        "wall_s": time.time() - t0,
        "stats": t.stats,
        "ready": t.ready_info,
        "y_finite_all": bool(np.isfinite(np.asarray(Y)).all()),
        "in_sha": hashlib.sha256(np.asarray(IN).tobytes(order="C")).hexdigest(),
        "out_sha": hashlib.sha256(np.asarray(OUTC).tobytes(order="C")).hexdigest(),
        "y_sha": hashlib.sha256(np.asarray(Y).tobytes(order="C")).hexdigest(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # also save npy copies for scoring
    np.save(OUT / "board_y.npy", np.asarray(Y))
    np.save(OUT / "board_in_codes.npy", np.asarray(IN))
    np.save(OUT / "board_out_codes.npy", np.asarray(OUTC))
    np.save(OUT / "board_g.npy", np.asarray(G))
    np.save(OUT / "board_proc_us.npy", np.asarray(PU))
    print("SEL32_DONE", json.dumps(summary), flush=True)
    t.close()

if __name__ == "__main__":
    main()
