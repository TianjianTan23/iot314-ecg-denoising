# Multirate U-Net for ECG denoising on an ESP32-S3

IOT314TC Coursework 2 · Tianjian Tan

A single-pass residual network estimates the correction to a noisy, single-lead ECG. The front end reduces the sampling rate from 360 to 120 Hz, separates the trend and detail, and normalises both channels. The network predicts a correction to the detail. Interpolation restores the 360 Hz waveform. The firmware uses a 17-operator INT8 graph and two alternating input buffers.

## Quick start

Start with the published B34 model. Choose the shortest route that answers your question.

| Goal | Where to start | What you need |
| --- | --- | --- |
| Check the models and recorded timing | [Run a one-window check](#run-a-one-window-check) | Python 3.10, NumPy and LiteRT |
| Reproduce the paper's accuracy results | [Reproduce the host evaluation](#reproduce-the-host-evaluation) | Python dependencies, TFCDiff and public ECG data |
| Reproduce model selection or bit-width comparisons | [Training and calibration](#training-and-calibration) | Prepared data and a separate checkout for retraining |
| Repeat the device measurements | [ESP32-S3](#esp32-s3) | Host results, ESP-IDF and the board |

### Run a one-window check

Use a terminal on macOS or Linux. Start in a directory where you want to keep the project. If you already cloned the repository, open its root and skip the first two commands.

```sh
git clone https://github.com/TianjianTan23/iot314-ecg-denoising.git
cd iot314-ecg-denoising
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 ai-edge-litert==2.4.1
```

Run the following block from the repository root. The first command recomputes timing from the supplied serial log. The second runs both INT8 graphs on the same synthetic input.

```sh
python scripts/check_timing.py evidence/rt_uart.txt
python - <<'PY'
from pathlib import Path
import numpy as np
from scripts.verify_graphs import replay

codes = (np.arange(2400) % 129 - 64).astype(np.int8).reshape(1, 2400)
original, _ = replay(Path("models/w8a8/cnn_w8a8.tflite"), codes, 51)
deployed, _ = replay(Path("models/cnn_w8a8_deploy_resize_nn.tflite"), codes, 17)
np.testing.assert_array_equal(original, deployed)
print(f"OK: {original.size} matching INT8 output codes")
PY
```

**Expected output** includes a full-buffer P95 of `1083.7528` ms, an arena of `70556` bytes and `OK: 1200 matching INT8 output codes`. This check needs no dataset, training or hardware. To reproduce the ECG scores and compare all 5,012 test windows, continue below.

## Results and scope

| Experiment | Evidence |
| --- | --- |
| Host benchmark, 14 QTDB records, 5,012 windows | B34 INT8 mean SNR gain 15.064 dB, FP32 15.249 dB, TFCDiff-1 14.931 dB and Wiener 9.938 dB |
| Paired record bootstrap | INT8 minus TFCDiff-1, +0.133 dB, 95% interval [−0.422, +0.722]. The interval supports the 1 dB loss margin. |
| Host graph equivalence | 51 versus 17 operators, identical outputs at all 6,014,400 test code positions |
| ESP32-S3 digital replay | Three rounds of 40 validation windows at 360 Hz, 432,000 samples, zero drops, 70,556 B tensor arena |
| Full-buffer delay | Mean 1,081.742 ms, 95th percentile 1,083.753 ms. The 10 s deadline was met and the secondary 1 s target was missed. |
| Separate test-record replay | 358 windows of sel32, board minus host mean SNR gain −0.00010 dB |

The board reads public recordings from flash or receives them via UART. The benchmark measures waveform reconstruction and agreement with reference peak detections. Power is unmeasured. The 5,012-window results are host measurements. The single-record device replay checks numerical transfer.

## Reproduce the host evaluation

Use the frozen B34 checkpoint (family B, seed 1, epoch index 34) and the supplied filters. All commands below run from the project root with `.venv` active. The original FP32 run used Apple Silicon with PyTorch MPS. The scripts also support CPU execution.

### 1. Install the full environment and get the benchmark

```sh
python -m pip install -r requirements.txt
git clone https://github.com/Miroircivil/TFCDiff.git ../TFCDiff
git -C ../TFCDiff checkout 7a397e7a0d990b5a7ee13ff209f128222353a558
```

Download [QTDB](https://physionet.org/content/qtdb/1.0.0/) and [NSTDB](https://physionet.org/content/nstdb/1.0.0/) from PhysioNet. Extract both archives into the **sibling TFCDiff checkout**. The following paths should exist relative to this project's root.

```text
../TFCDiff/data/qt-database-1.0.0/sel123.dat
../TFCDiff/data/qt-database-1.0.0/sel123.pu0
../TFCDiff/data/mit-bih-noise-stress-test-database-1.0.0/bw.dat
../TFCDiff/data/mit-bih-noise-stress-test-database-1.0.0/em.dat
../TFCDiff/data/mit-bih-noise-stress-test-database-1.0.0/ma.dat
../TFCDiff/check_points/model.pth
../TFCDiff/config/base.yaml
../TFCDiff/rnd_train.npy
../TFCDiff/rnd_test.npy
```

Keep the matching header and annotation files alongside the recordings. Use a trusted checkout and locally generated caches because upstream preprocessing reads Python pickles.

### 2. Prepare the data and check validation scores

```sh
python scripts/prepare_data.py ../TFCDiff
python scripts/validate.py
```

Wait for `B34 data hashes verified.` before running validation. The preparation script restores the recorded order of random crops and checks the array hashes. It builds four disjoint sets under `data/`.

| Split | Records | Windows |
| --- | ---: | ---: |
| Training | 71 | 25,418 |
| Calibration | 10 | 320 |
| Validation | 10 | 3,580 |
| Test | 14 | 5,012 |

Validation prints mean SNR gain in dB followed by F1. Expect approximately `fp32 15.497276 0.949075` and `w8a8 15.272157 0.951583`. The outputs are in `results/fp32/` and `results/w8a8/`. You can now run the bit-width study without waiting for TFCDiff.

### 3. Generate the TFCDiff-1 reference

```sh
python scripts/reference.py ../TFCDiff
```

This is the longest step. Allow several hours for one generation per test window, using seed 1 and 101 batches. The last batch contains 12 windows. Wait for `data/tfcdiff_pred.npy` to appear. If you already have the original single-generation predictions, place that float32 array of shape `(5012, 3600)` at this path and skip the command. The original array's raw-byte digest is under `TFCDiff-1` in [the archived scores](evidence/all_method_summaries.json). Diffusion sampling and FP32 arithmetic can vary across devices.

### 4. Score the seven methods and verify the deployment graph

```sh
python scripts/evaluate.py
python scripts/bootstrap.py
python scripts/verify_graphs.py . graph_run
```

Use a new output directory in place of `graph_run` when repeating the last command. The script checks the original INT8 input and output hashes before comparing the two graphs.

| Check | Where to look | Expected result |
| --- | --- | --- |
| Test scores | `results/all_method_summaries.json` | B34 INT8 mean gain 15.064 dB and F1 0.913358 |
| Paired intervals | `results/rq_decision.json` | INT8 minus TFCDiff-1, approximately −0.422 to +0.722 dB for the original reference |
| Graph equivalence | `graph_run/summary.json` | `matched_windows: 5012`, `graph_mismatches: 0` |
| Individual windows | `graph_run/per_window.csv` | One row per test window, maximum code difference zero |

The [evidence directory](evidence/) contains the published summaries for comparison. For a hash mismatch, check the pinned TFCDiff revision, dataset directories and package versions before continuing.

## Training and calibration

For retraining, use a separate checkout and repeat the data preparation in step 2 there. Each seed starts with A before B so that both objectives share an initial state and data order. Training writes checkpoints and may replace the local frozen weight file. The evaluation script deliberately checks the exact published weights.

```sh
python scripts/03_baselines.py .
for seed in 1 2 3; do
  for family in A B; do
    python scripts/04_train.py . "$family" "$seed"
    python scripts/05_eval_replay.py . "$family" "$seed"
  done
done
python scripts/07_select_family.py .
```

For the frozen B34 bit-width study, return to the original checkout after step 2. Run the calibration and integer simulations below.

```sh
python scripts/02_calibrate_indep.py
python scripts/s4_05_run_quant_and_eval.py
python scripts/convert_deployment.py
```

The conversion script checks the 17-operator output against the 51-operator graph on all 3,580 validation windows. To regenerate the original LiteRT graph from PyTorch, first run `python scripts/s4_03b_dump_pt_weights_npz.py`. In a separate Python 3.10 environment with TensorFlow 2.19.0, run `python scripts/s4_04_export_tflite.py`. This overwrites the local model. Converter versions may affect byte identity.

## ESP32-S3

Use ESP-IDF 6.1.1 with an ESP32-S3, 8 MB flash and 8 MB octal PSRAM. The original measurements used 160 MHz and the debug build. Complete steps 1–4 of the host evaluation, then run `python scripts/prepare_board.py` to create the local binary payloads. Set `ESPPORT` to the board's serial device and source the ESP-IDF environment. Flashing replaces the board application.

```sh
idf.py -C firmware/tfc_b34_rt set-target esp32s3
idf.py -C firmware/tfc_b34_rt build
idf.py -C firmware/tfc_b34_rt -p "$ESPPORT" flash
python scripts/capture_rt.py
python scripts/check_timing.py scheduling/rt_uart.txt
```

For waveform comparisons, run each firmware with its matching capture script. Each flash replaces the previous application.

```sh
for mode in consist sel32; do
  project="firmware/tfc_b34_$mode"
  idf.py -C "$project" set-target esp32s3
  idf.py -C "$project" build
  idf.py -C "$project" -p "$ESPPORT" flash
  python "scripts/capture_$mode.py"
done
python scripts/score_board_waveforms.py
```

Check `results/board_scores.json` for the 40 validation windows and the 358 test windows from `sel32`. The real-time ticker uses a hardware timer and FreeRTOS tasks. The processing timer starts after the buffer is full. The network invocation occupies about 38 ms of the 1.08 s processing cycle.

## Attribution

The benchmark, preprocessing and reference model come from [TFCDiff](https://github.com/Miroircivil/TFCDiff) by Li et al. ([DOI](https://doi.org/10.1109/JBHI.2026.3732677)). Obtain the upstream code and weights under their original terms. This repository includes the coursework model and implementation. Original ECG records, noise recordings, upstream model weights and generated waveforms are retrieved or generated locally. Codex and Grok assisted with planning, implementation, verification and drafting.
