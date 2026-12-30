#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate fixed-size W8A8 deploy graph and compare output codes on all 3580 dev windows."""
from __future__ import annotations
import csv, json, hashlib, sys
from pathlib import Path
from collections import Counter
import numpy as np
import flatbuffers
from ai_edge_litert import schema_py_generated as s
from ai_edge_litert.interpreter import Interpreter, OpResolverType

WORK = Path(__file__).resolve().parents[1]
SRC_MODEL = WORK / "models/w8a8/cnn_w8a8.tflite"
OUT_MODEL = WORK / "models/cnn_w8a8_deploy_resize_nn.tflite"
EVID = WORK / "evidence"
EXPECT_ORIG_OUT_SHA = "b20c0e3dea308dc43cd145107c4704c41236acd6bd7c30446969d9ef65db8fbc"
EXPECT_ORIG_MODEL_SHA = "60ce6c6c5c816c99355a651e8776f16fa803ac5ab442ed848d6116168b7ce601"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha_arr(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (bytes, bytearray)):
        return o.decode("utf-8", errors="replace")
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o



def unpack(path: Path):
    buf = bytearray(path.read_bytes())
    return s.ModelT.InitFromObj(s.Model.GetRootAs(buf, 0))


def pack(model_t) -> bytes:
    b = flatbuffers.Builder(1 << 20)
    b.Finish(model_t.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def op_name(model_t, op):
    oc = model_t.operatorCodes[op.opcodeIndex]
    code = oc.builtinCode
    for name in dir(s.BuiltinOperator):
        if name.startswith("_"):
            continue
        if getattr(s.BuiltinOperator, name) == code:
            return name
    return str(code)


def tshape(g, ti):
    if ti is None or int(ti) < 0:
        return None
    sh = g.tensors[int(ti)].shape
    if sh is None:
        return None
    return [int(x) for x in sh]


def dump_ops(model_t, label):
    lines = []
    g = model_t.subgraphs[0]
    names = []
    rows = []
    for i, op in enumerate(g.operators):
        n = op_name(model_t, op)
        names.append(n)
        ins = [int(x) for x in (list(op.inputs) if op.inputs is not None else [])]
        outs = [int(x) for x in (list(op.outputs) if op.outputs is not None else [])]
        tin = [tshape(g, t) for t in ins]
        tout = [tshape(g, t) for t in outs]
        rows.append({"i": i, "op": n, "inputs": ins, "outputs": outs, "tin": tin, "tout": tout})
        lines.append(f"{i:02d} {n} in={ins} out={outs} tin={tin} tout={tout}")
    counts = dict(Counter(names))
    text = "\n".join(lines) + f"\nCOUNTS {counts}\nNOPS {len(names)}\n"
    (EVID / "ops" / f"ops_{label}.txt").write_text(text)
    (EVID / "ops" / f"ops_{label}.json").write_text(json.dumps({"names": names, "counts": counts, "n": len(names), "rows": rows}, indent=2) + "\n")
    return names, counts, rows


def clone_op(op):
    no = s.OperatorT()
    no.opcodeIndex = op.opcodeIndex
    no.inputs = list(op.inputs) if op.inputs is not None else None
    no.outputs = list(op.outputs) if op.outputs is not None else None
    no.builtinOptionsType = op.builtinOptionsType
    no.builtinOptions = op.builtinOptions
    no.customOptions = op.customOptions
    no.customOptionsFormat = op.customOptionsFormat
    no.mutatingVariableInputs = op.mutatingVariableInputs
    no.intermediates = op.intermediates
    return no


def add_buffer(model_t, data: np.ndarray) -> int:
    buf = s.BufferT()
    buf.data = np.frombuffer(np.ascontiguousarray(data).tobytes(), dtype=np.uint8)
    model_t.buffers.append(buf)
    return len(model_t.buffers) - 1


def add_int32_tensor(model_t, g, name, values: np.ndarray) -> int:
    t = s.TensorT()
    t.name = name
    t.shape = list(values.shape)
    t.type = s.TensorType.INT32
    t.buffer = add_buffer(model_t, values.astype(np.int32))
    t.quantization = None
    g.tensors.append(t)
    return len(g.tensors) - 1


def ensure_opcode(model_t, builtin, version=1) -> int:
    for i, oc in enumerate(model_t.operatorCodes):
        if oc.builtinCode == builtin:
            return i
    oc = s.OperatorCodeT()
    oc.builtinCode = builtin
    oc.deprecatedBuiltinCode = builtin if builtin < 127 else 127
    oc.version = version
    model_t.operatorCodes.append(oc)
    return len(model_t.operatorCodes) - 1



def discover_upsample_blocks(model_t, rows):
    """Parse current graph: find full TILE upsample chains by walking producers to ADD/CONV."""
    g = model_t.subgraphs[0]
    produced_by = {}
    for r in rows:
        for o in r["outputs"]:
            produced_by[int(o)] = r["i"]

    blocks = []
    for tile in [r for r in rows if r["op"] == "TILE"]:
        # Walk producers of TILE data input until ADD/CONV output tensor (spatial input).
        t = int(tile["inputs"][0])
        spatial_t = None
        guard = 0
        while t in produced_by and guard < 64:
            guard += 1
            pi = produced_by[t]
            pop = rows[pi]
            if pop["op"] in ("ADD", "CONV_2D"):
                spatial_t = int(t)
                break
            t = int(pop["inputs"][0])
        if spatial_t is None:
            raise RuntimeError(f"cannot find spatial input for TILE at {tile['i']}")

        in_shape = tshape(g, spatial_t)
        if in_shape is None or len(in_shape) != 4:
            raise RuntimeError(f"bad spatial shape {in_shape} for tensor {spatial_t}")
        target_w = in_shape[2] * 2

        # Chain start: first EXPAND_DIMS that consumes spatial_t
        chain_start = None
        for r in rows:
            if r["op"] == "EXPAND_DIMS" and int(r["inputs"][0]) == spatial_t:
                chain_start = r["i"]
                break
        if chain_start is None:
            raise RuntimeError(f"no EXPAND_DIMS consumes spatial tensor {spatial_t}")

        # Final reshape after TILE with doubled width
        end = None
        out_t = None
        for j in range(tile["i"], len(rows)):
            tout = rows[j]["tout"][0] if rows[j]["tout"] else None
            if rows[j]["op"] == "RESHAPE" and tout == [1, 1, target_w, in_shape[3]]:
                end = j
                out_t = int(rows[j]["outputs"][0])
                break
        if end is None:
            raise RuntimeError(f"cannot find end reshape for TILE at {tile['i']}")

        # Sanity: all ops chain_start..end should be shape/tile ops, not CONV/ADD
        for j in range(chain_start, end + 1):
            if rows[j]["op"] in ("CONV_2D", "ADD"):
                raise RuntimeError(f"CONV/ADD inside upsample chain at {j}")

        blocks.append({
            "op_lo": int(chain_start),
            "op_hi": int(end),
            "in_t": int(spatial_t),
            "out_t": int(out_t),
            "new_len": int(target_w),
            "name": f"up_w{target_w}",
            "in_shape": in_shape,
            "out_shape": [1, 1, target_w, in_shape[3]],
        })

    blocks.sort(key=lambda b: b["op_lo"])
    # Expect non-overlapping
    for a, b in zip(blocks, blocks[1:]):
        if a["op_hi"] >= b["op_lo"]:
            raise RuntimeError(f"overlapping blocks {a} {b}")
    return blocks


def transform_w8a8(src: Path) -> dict:
    got_src = sha_file(src)
    if got_src != EXPECT_ORIG_MODEL_SHA:
        raise SystemExit(f"SOURCE_MODEL_HASH_MISMATCH got={got_src} expected={EXPECT_ORIG_MODEL_SHA}")

    model = unpack(src)
    names0, counts0, rows0 = dump_ops(model, "w8a8_original")
    if len(names0) != 51:
        raise SystemExit(f"ORIG_NOPS_UNEXPECTED {len(names0)}")
    if counts0.get("TILE") != 3:
        raise SystemExit(f"ORIG_TILE_COUNT_UNEXPECTED {counts0}")

    blocks = discover_upsample_blocks(model, rows0)
    (EVID / "ops" / "discovered_upsample_blocks.json").write_text(json.dumps(blocks, indent=2) + "\n")
    print("discovered blocks", json.dumps(blocks, indent=2))

    # Verify expected widths 300,600,1200
    widths = [b["new_len"] for b in blocks]
    if widths != [300, 600, 1200]:
        raise SystemExit(f"UPSAMPLE_WIDTHS_UNEXPECTED {widths}")

    g = model.subgraphs[0]
    for b in blocks:
        ops = g.operators[b["op_lo"]: b["op_hi"] + 1]
        names = [op_name(model, o) for o in ops]
        if "TILE" not in names:
            raise SystemExit(f"block missing TILE: {b} names={names}")
        if int(ops[-1].outputs[0]) != b["out_t"]:
            raise SystemExit(f"block out mismatch {b}")
        if b["in_t"] not in [int(x) for x in ops[0].inputs]:
            raise SystemExit(f"block in mismatch {b}")
        # preserve out tensor shape already [1,1,new_len,C]
        out_t = g.tensors[b["out_t"]]
        in_t = g.tensors[b["in_t"]]
        assert [int(x) for x in out_t.shape] == b["out_shape"]
        assert [int(x) for x in in_t.shape][2] * 2 == b["new_len"]

    resize_opcode = ensure_opcode(model, s.BuiltinOperator.RESIZE_NEAREST_NEIGHBOR, version=3)
    remove = set()
    for b in blocks:
        for i in range(b["op_lo"], b["op_hi"] + 1):
            remove.add(i)

    for b in blocks:
        size_idx = add_int32_tensor(model, g, b["name"] + "_size", np.array([1, b["new_len"]], dtype=np.int32))
        ro = s.OperatorT()
        ro.opcodeIndex = resize_opcode
        ro.inputs = [b["in_t"], size_idx]
        ro.outputs = [b["out_t"]]
        opts = s.ResizeNearestNeighborOptionsT()
        opts.alignCorners = False
        opts.halfPixelCenters = False
        ro.builtinOptionsType = s.BuiltinOptions.ResizeNearestNeighborOptions
        ro.builtinOptions = opts
        b["resize_op"] = ro
        b["size_tensor"] = size_idx

    new_ops = []
    for i, op in enumerate(g.operators):
        if i in remove:
            for b in blocks:
                if i == b["op_lo"]:
                    new_ops.append(b["resize_op"])
                    break
            continue
        new_ops.append(clone_op(op))
    g.operators = new_ops

    names, counts, rows = dump_ops(model, "w8a8_deploy")
    if "TILE" in names:
        raise SystemExit("DEPLOY_STILL_HAS_TILE")
    if counts.get("RESIZE_NEAREST_NEIGHBOR") != 3:
        raise SystemExit(f"DEPLOY_RESIZE_COUNT {counts}")
    if counts.get("CONV_2D") != 10 or counts.get("ADD") != 4:
        raise SystemExit(f"DEPLOY_CONV_ADD {counts}")
    if len(names) != 17:
        raise SystemExit(f"DEPLOY_NOPS_UNEXPECTED {len(names)} counts={counts}")

    # Verify each resize doubles by nearest: size constant [1, width]
    for b in blocks:
        # find resize op
        found = False
        for op in g.operators:
            if op_name(model, op) == "RESIZE_NEAREST_NEIGHBOR" and int(op.outputs[0]) == b["out_t"]:
                assert int(op.inputs[0]) == b["in_t"]
                size_t = g.tensors[int(op.inputs[1])]
                buf = model.buffers[size_t.buffer].data
                vals = np.frombuffer(bytes(buf), dtype=np.int32)
                assert list(vals) == [1, b["new_len"]], vals
                assert op.builtinOptions.alignCorners is False
                assert op.builtinOptions.halfPixelCenters is False
                found = True
        if not found:
            raise SystemExit(f"resize not found for {b}")

    data = pack(model)
    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUT_MODEL.write_bytes(data)

    # dump tensor quant params for IO
    def qparams(tensor):
        q = tensor.quantization
        if q is None:
            return None
        return {
            "scale": [float(x) for x in (q.scale or [])],
            "zero_point": [int(x) for x in (q.zeroPoint or [])],
            "min": [float(x) for x in (q.min or [])] if q.min is not None else None,
            "max": [float(x) for x in (q.max or [])] if q.max is not None else None,
        }

    io_meta = {
        "inputs": [],
        "outputs": [],
    }
    # subgraph inputs/outputs
    for ti in (list(g.inputs) if g.inputs is not None else []):
        t = g.tensors[int(ti)]
        io_meta["inputs"].append({"index": int(ti), "name": t.name, "shape": tshape(g, ti), "type": int(t.type), "quant": qparams(t)})
    for ti in (list(g.outputs) if g.outputs is not None else []):
        t = g.tensors[int(ti)]
        io_meta["outputs"].append({"index": int(ti), "name": t.name, "shape": tshape(g, ti), "type": int(t.type), "quant": qparams(t)})

    meta = {
        "source": str(src),
        "source_sha256": got_src,
        "deploy_path": str(OUT_MODEL.relative_to(WORK)),
        "deploy_sha256": sha_file(OUT_MODEL),
        "deploy_bytes": len(data),
        "op_counts_original": counts0,
        "op_counts_deploy": counts,
        "n_ops_original": len(names0),
        "n_ops_deploy": len(names),
        "blocks": [{k: v for k, v in b.items() if k != "resize_op"} for b in blocks],
        "io": io_meta,
        "align_corners": False,
        "half_pixel_centers": False,
        "size_constants": "INT32 [1, width]",
        "note": "TILE/shape upsample chains replaced by fixed-size RESIZE_NEAREST_NEIGHBOR; conv/add/weights retained",
    }
    (EVID / "deploy_graph_meta.json").write_text(json.dumps(jsonable(meta), indent=2) + "\n")
    (WORK / "models" / "deploy_io_quant.json").write_text(json.dumps(jsonable(io_meta), indent=2) + "\n")
    print(json.dumps(jsonable({k: meta[k] for k in meta if k != "blocks"}), indent=2))
    return meta


def make_interp(path):
    it = Interpreter(
        model_path=str(path),
        num_threads=1,
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
    )
    it.allocate_tensors()
    return it


def build_input_codes():
    sys.path.insert(0, str(WORK / "source"))
    from frontend import load_or_make_fir, frontend_features_np

    h = load_or_make_fir(WORK / "data/ref/fir_coeffs_fp32.npy")
    X = np.load(WORK / "data/X_val.npy")
    assert X.shape == (3580, 3600), X.shape
    # val_index order check
    rows = list(csv.DictReader((WORK / "data/val_index.csv").open()))
    assert len(rows) == 3580
    # 10 records x 358
    from collections import Counter
    rc = Counter(r["record"] for r in rows)
    assert len(rc) == 10 and all(v == 358 for v in rc.values()), dict(rc)

    it_probe = make_interp(SRC_MODEL)
    inn = it_probe.get_input_details()[0]
    scale_in, zp_in = inn["quantization"]
    del it_probe

    in_codes = np.empty((3580, 1, 1200, 2), dtype=np.int8)
    meta_rows = []
    for i in range(3580):
        z, v, b, g = None, None, None, None
        u, bfeat, v, g = frontend_features_np(X[i:i+1], h)
        g0 = float(np.asarray(g).reshape(-1)[0])
        z = np.stack([v[0] / g0, bfeat[0] / g0], axis=-1).astype(np.float32)
        assert z.shape == (1200, 2)
        z_nhwc = z[None, None, :, :]  # [1,1,1200,2]
        q = np.clip(np.rint(z_nhwc / scale_in + zp_in), -128, 127).astype(np.int8)
        in_codes[i] = q[0]
        meta_rows.append({
            "window_index": i,
            "record": rows[i]["record"],
            "local_idx": int(rows[i].get("local_idx", rows[i].get("idx", -1))) if ("local_idx" in rows[i] or "idx" in rows[i]) else -1,
            "input_code_sha256": sha_arr(q[0]),
        })
        if i % 500 == 0:
            print(f"features {i}/3580", flush=True)

    # fix local_idx from val_index columns
    fieldnames = list(rows[0].keys())
    print("val_index fields", fieldnames)
    for i, r in enumerate(rows):
        if "local_idx" in r:
            meta_rows[i]["local_idx"] = int(r["local_idx"])
        elif "window" in r:
            meta_rows[i]["local_idx"] = int(r["window"])
        elif "win" in r:
            meta_rows[i]["local_idx"] = int(r["win"])

    np.save(WORK / "results/dev_in_codes_int8.npy", in_codes)
    return in_codes, meta_rows, float(scale_in), int(zp_in)


def run_graph(path, in_codes):
    it = make_interp(path)
    inn = it.get_input_details()[0]
    outd = it.get_output_details()[0]
    assert list(inn["shape"]) == [1, 1, 1200, 2], inn["shape"]
    assert list(outd["shape"]) == [1, 1, 1200, 1], outd["shape"]
    outs = np.empty((3580, 1200), dtype=np.int8)
    for i in range(3580):
        q = in_codes[i][None, ...]  # [1,1,1200,2]
        it.set_tensor(inn["index"], q)
        it.invoke()
        o = it.get_tensor(outd["index"])
        outs[i] = o.reshape(1200).astype(np.int8)
        if i % 500 == 0:
            print(f"infer {path.name} {i}/3580", flush=True)
    return outs, inn["quantization"], outd["quantization"]


def compare_and_save(in_codes, meta_rows, out_orig, out_dep, quant_meta):
    # Independent recomputation from saved arrays later; first compute here
    h_orig = sha_arr(out_orig)
    h_dep = sha_arr(out_dep)
    print("sha_out_orig", h_orig)
    print("sha_out_deploy", h_dep)

    if h_orig != EXPECT_ORIG_OUT_SHA:
        evidence = {
            "status": "ORIG_OUT_SHA_MISMATCH",
            "got": h_orig,
            "expected": EXPECT_ORIG_OUT_SHA,
            "deploy_sha": h_dep,
            "note": "Cannot use two-graph agreement as substitute for original-graph regression anchor",
        }
        (EVID / "orig_out_sha_mismatch.json").write_text(json.dumps(evidence, indent=2) + "\n")
        np.save(WORK / "results/dev_out_orig_codes.npy", out_orig)
        np.save(WORK / "results/dev_out_deploy_codes.npy", out_dep)
        raise SystemExit("ORIG_OUT_SHA_MISMATCH")

    # signed wide subtract
    a = out_orig.astype(np.int16)
    b = out_dep.astype(np.int16)
    diff = a - b
    absdiff = np.abs(diff)
    n_diff_elem = int(np.sum(absdiff != 0))
    max_abs = int(absdiff.max()) if absdiff.size else 0
    flat = absdiff.reshape(-1)
    first_flat = int(np.where(flat != 0)[0][0]) if n_diff_elem else None
    per_window = []
    identical_windows = 0
    first_diff_window = None
    for i in range(3580):
        d = absdiff[i]
        n_diff = int(np.sum(d != 0))
        mad = int(d.max()) if d.size else 0
        if n_diff == 0:
            identical_windows += 1
            first_pos = None
            o0 = d0 = None
        else:
            first_pos = int(np.where(d != 0)[0][0])
            o0 = int(out_orig[i, first_pos])
            d0 = int(out_dep[i, first_pos])
            if first_diff_window is None:
                first_diff_window = {
                    "window_index": i,
                    "record": meta_rows[i]["record"],
                    "local_idx": meta_rows[i]["local_idx"],
                    "first_pos": first_pos,
                    "orig_code": o0,
                    "deploy_code": d0,
                }
        per_window.append({
            "window_index": i,
            "record": meta_rows[i]["record"],
            "local_idx": meta_rows[i]["local_idx"],
            "input_code_sha256": meta_rows[i]["input_code_sha256"],
            "orig_out_sha256": sha_arr(out_orig[i]),
            "deploy_out_sha256": sha_arr(out_dep[i]),
            "n_diff_elements": n_diff,
            "max_abs_code_diff": mad,
            "first_diff_pos": first_pos,
            "first_diff_orig_code": o0,
            "first_diff_deploy_code": d0,
        })

    # write CSV
    csv_path = WORK / "results/per_window_code_compare.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_window[0].keys()))
        w.writeheader()
        w.writerows(per_window)

    np.save(WORK / "results/dev_in_codes_int8.npy", in_codes)
    np.save(WORK / "results/dev_out_orig_codes.npy", out_orig)
    np.save(WORK / "results/dev_out_deploy_codes.npy", out_dep)

    summary = {
        "n_windows": 3580,
        "n_output_elements": 3580 * 1200,
        "identical_windows": identical_windows,
        "diff_windows": 3580 - identical_windows,
        "identical_elements": 3580 * 1200 - n_diff_elem,
        "diff_elements": n_diff_elem,
        "max_abs_code_diff": max_abs,
        "first_diff_flat_index": first_flat,
        "first_diff_window": first_diff_window,
        "sha_out_orig": h_orig,
        "sha_out_deploy": h_dep,
        "expect_orig_out_sha": EXPECT_ORIG_OUT_SHA,
        "orig_matches_anchor": h_orig == EXPECT_ORIG_OUT_SHA,
        "deploy_matches_anchor": h_dep == EXPECT_ORIG_OUT_SHA,
        "both_match_anchor": h_orig == EXPECT_ORIG_OUT_SHA and h_dep == EXPECT_ORIG_OUT_SHA,
        "pass": bool(
            identical_windows == 3580
            and n_diff_elem == 0
            and max_abs == 0
            and h_orig == EXPECT_ORIG_OUT_SHA
            and h_dep == EXPECT_ORIG_OUT_SHA
        ),
        "quant": quant_meta,
        "engine": "LiteRT BUILTIN_REF num_threads=1 no external delegate",
        "quantize_formula": "np.clip(np.rint(z/scale+zp), -128, 127).astype(np.int8)",
    }
    (WORK / "results/code_compare_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def independent_recheck():
    """Recompute stats from on-disk arrays."""
    in_codes = np.load(WORK / "results/dev_in_codes_int8.npy")
    out_orig = np.load(WORK / "results/dev_out_orig_codes.npy")
    out_dep = np.load(WORK / "results/dev_out_deploy_codes.npy")
    assert in_codes.shape == (3580, 1, 1200, 2), in_codes.shape
    assert out_orig.shape == (3580, 1200) and out_orig.dtype == np.int8
    assert out_dep.shape == (3580, 1200) and out_dep.dtype == np.int8
    assert out_orig.dtype == np.int8 and out_dep.dtype == np.int8
    h_orig = sha_arr(out_orig)
    h_dep = sha_arr(out_dep)
    absdiff = np.abs(out_orig.astype(np.int16) - out_dep.astype(np.int16))
    n_diff = int(np.sum(absdiff != 0))
    # CSV keys
    rows = list(csv.DictReader((WORK / "results/per_window_code_compare.csv").open()))
    assert len(rows) == 3580
    idxs = [int(r["window_index"]) for r in rows]
    assert idxs == list(range(3580))
    assert len(set(idxs)) == 3580
    identical = sum(1 for r in rows if int(r["n_diff_elements"]) == 0)
    report = {
        "shapes_ok": True,
        "dtypes_ok": True,
        "key_set_order_unique_ok": True,
        "sha_out_orig": h_orig,
        "sha_out_deploy": h_dep,
        "n_diff_elements": n_diff,
        "max_abs_code_diff": int(absdiff.max()) if absdiff.size else 0,
        "identical_windows_from_csv": identical,
        "pass": bool(n_diff == 0 and identical == 3580 and h_orig == EXPECT_ORIG_OUT_SHA and h_dep == EXPECT_ORIG_OUT_SHA),
    }
    (WORK / "results/independent_recheck.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def main():
    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / "ops").mkdir(parents=True, exist_ok=True)
    meta = transform_w8a8(SRC_MODEL)
    print("transform done", meta["deploy_sha256"])

    in_codes, meta_rows, scale_in, zp_in = build_input_codes()
    out_orig, q_in_o, q_out_o = run_graph(SRC_MODEL, in_codes)
    out_dep, q_in_d, q_out_d = run_graph(OUT_MODEL, in_codes)
    assert q_in_o == q_in_d and q_out_o == q_out_d
    quant_meta = {
        "input_scale": float(q_in_o[0]),
        "input_zp": int(q_in_o[1]),
        "output_scale": float(q_out_o[0]),
        "output_zp": int(q_out_o[1]),
        "build_scale_in": scale_in,
        "build_zp_in": zp_in,
    }
    summary = compare_and_save(in_codes, meta_rows, out_orig, out_dep, quant_meta)
    recheck = independent_recheck()
    if not summary["pass"] or not recheck["pass"]:
        raise SystemExit("CODE_COMPARE_FAIL")
    print("CODE_COMPARE_OK")


if __name__ == "__main__":
    main()
