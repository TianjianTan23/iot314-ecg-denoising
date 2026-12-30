"""Recompute full-buffer delays and task wait from raw UART timestamps."""
import argparse
from pathlib import Path
import numpy as np


def check(log):
    lines=log.read_text().splitlines()
    def parse(prefix):
        return [dict(field.split("=",1) for field in line.split()[1:])
                for line in lines if line.startswith(prefix+" ")]
    rows=parse("RT_WIN")
    counters=parse("RT_METHOD_DONE")
    if len(counters)!=3 or [int(row["win"]) for row in rows]!=list(range(120)):
        raise ValueError("Incomplete real-time replay")
    for row in counters:
        for key in ("drops","duplicates","disorder","qfull","overwrite","backlog_max","deadline_miss","fatal"):
            if int(row[key]): raise ValueError(f"{key}: {row[key]}")
        if int(row["valid_samples"])!=144000: raise ValueError("Sample count")
    if any(int(r["inv_st"]) or not int(r["finite"]) for r in rows):
        raise ValueError("Inference error")
    stamps=np.array([[int(r[k]) for k in ("t_fill","t0","t1","t2","t3")] for r in rows])
    if np.any(np.diff(stamps,axis=1)<0): raise ValueError("Invalid timestamp order")
    for label,i,j in (("queue",0,1),("analysis",1,2),("invoke",2,3),
                      ("synthesis",3,4),("processing",1,4),("full buffer",0,4)):
        dt=(stamps[:,j]-stamps[:,i])/1000
        print(f"{label:12s} mean={dt.mean():.4f} p95={np.percentile(dt,95):.4f} max={dt.max():.4f} ms")
    print("Sampling rates:",[row["sample_rate_hz"] for row in parse("RT_METHOD_TIMING")])
    print("Arena:",[line for line in lines if line.startswith("RT_W8_ARENA ")])


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("log",type=Path)
    check(parser.parse_args().log)
