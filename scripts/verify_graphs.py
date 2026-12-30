"""Verify B34 integer outputs against the original host evaluation and firmware model."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def replay(path, inputs, op_count):
    model = Interpreter(model_path=str(path), num_threads=1,
                        experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    model.allocate_tensors()
    ops = model._get_ops_details()
    if len(ops) != op_count:
        raise ValueError(f"Unexpected operator count {len(ops)}")
    source, target = model.get_input_details()[0], model.get_output_details()[0]
    if (tuple(source["shape"]) != (1, 1, 1200, 2) or
            tuple(target["shape"]) != (1, 1, 1200, 1) or
            source["dtype"] != np.int8 or target["dtype"] != np.int8):
        raise ValueError("Unexpected tensor dimensions or precision")
    result = np.empty((len(inputs), 1200), dtype=np.int8)
    for row, window in enumerate(inputs):
        model.set_tensor(source["index"], window.reshape(source["shape"]))
        model.invoke()
        result[row] = model.get_tensor(target["index"]).ravel()
    return result, (source["quantization"], target["quantization"])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("host", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    host = args.host
    graph = host / "models/w8a8/cnn_w8a8.tflite"
    deployment = host / "firmware/tfc_b34_rt/main/model_w8a8.tflite"
    model_hashes = [sha(p.read_bytes()) for p in (graph, deployment)]
    if model_hashes != [
        "60ce6c6c5c816c99355a651e8776f16fa803ac5ab442ed848d6116168b7ce601",
        "72c716ad5996474b16d567f12c7401a4da889aa1c84e33bbe0ab941c402b44ef",
    ]:
        raise ValueError("Unexpected B34 models")
    inputs = np.load(host / "data/w8a8_in_codes.npy", allow_pickle=False)
    saved = np.load(host / "data/w8a8_out_codes.npy", allow_pickle=False)
    if (inputs.shape != (5012, 2400) or saved.shape != (5012, 1200) or
            inputs.dtype != np.int8 or saved.dtype != np.int8):
        raise ValueError("Unexpected archived codes")
    hashes = [sha(v.tobytes()) for v in (inputs, saved)]
    if hashes != [
        "c4c9d1c5607e5c7ae678e3bed3b9390a537c70c5ab5db149d1c13620dafad88a",
        "caf8f0726dbf49acc13fce88d1c8bb3681599ed406e449348739637e125d33e3",
    ]:
        raise ValueError("Unexpected input or reference codes")
    records = json.loads((host / "data/test_order.json").read_text())
    rows = [{"record": record, "local_index": j, "test_index": i*358+j}
            for i, record in enumerate(records) for j in range(358)]
    counts = Counter(row["record"] for row in rows)
    if ([row["test_index"] for row in rows] != list(range(5012)) or
            len(counts) != 14 or set(counts.values()) != {358}):
        raise ValueError("Invalid test index")
    original, scales = replay(graph, inputs, 51)
    deployed, deployed_scales = replay(deployment, inputs, 17)
    if scales != deployed_scales:
        raise ValueError("Quantisation metadata disagree")
    reference_error = np.abs(original.astype(np.int16) - saved)
    difference = np.abs(deployed.astype(np.int16) - original)
    summary = {
        "checkpoint": "B34", "runtime": "LiteRT BUILTIN_REF, single thread",
        "version": importlib.metadata.version("ai-edge-litert"),
        "records": len(counts), "windows": len(rows), "codes": int(saved.size),
        "graph_sha256_51_17": model_hashes,
        "input_sha256": hashes[0], "archived_output_sha256": hashes[1],
        "output_sha256_51_17": [sha(a.tobytes()) for a in (original, deployed)],
        "original_vs_archive_mismatches": int(np.count_nonzero(reference_error)),
        "graph_mismatches": int(np.count_nonzero(difference)),
        "matched_windows": int(np.sum(~np.any(difference, axis=1))),
        "max_abs_code_difference": int(difference.max()),
    }
    args.out.mkdir(exist_ok=False)
    with (args.out / "per_window.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["test_index", "record", "local_index", "original_vs_archive_mismatches",
                         "deployment_vs_original_mismatches", "max_abs_code_difference"])
        for i, row in enumerate(rows):
            writer.writerow([i, row["record"], row["local_index"], np.count_nonzero(reference_error[i]),
                             np.count_nonzero(difference[i]), difference[i].max()])
    result = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(result + "\n")
    print(result)
    if reference_error.any() or difference.any():
        raise SystemExit(2)


if __name__ == "__main__":
    main()
