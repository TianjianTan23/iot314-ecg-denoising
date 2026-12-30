"""Run the frozen B34 validation and save the floating-point comparison."""
import csv
import numpy as np
import torch
from evaluate import run_fp32, run_w8a8, load_or_make_fir, WORK
from s4_05_run_quant_and_eval import evaluate_pred

if __name__ == "__main__":
    data = WORK/"data"
    x, y, rnd = [np.load(data/f"{k}_val.npy") for k in ("X","y","rnd")]
    with (data/"val_index.csv").open() as fp:
        records = [r["record"] for r in csv.DictReader(fp)]
    h = load_or_make_fir(data/"ref/fir_coeffs_fp32.npy")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    f = run_fp32(x,h,device)
    q, codes, inputs, _ = run_w8a8(x,h)
    for name, pred in (("fp32",f),("w8a8",q)):
        summary, _, _ = evaluate_pred(name,y,x,pred,records,rnd,WORK/"results"/name)
        print(name,summary["mean_ImSNR_record_equal"],summary["F1"])
    np.save(data/"dev_in_codes.npy",inputs)
    np.save(data/"dev_out_codes.npy",codes)
