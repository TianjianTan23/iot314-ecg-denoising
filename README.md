# Multirate U-Net for ECG denoising on an ESP32-S3

IOT314TC Coursework 2 · Tianjian Tan

A single-pass residual network estimates the correction to a noisy, single-lead ECG. The front end reduces the sampling rate from 360 to 120 Hz, separates the trend and detail, and normalises both channels. The network predicts a correction to the detail. Interpolation restores the 360 Hz waveform. The firmware uses a 17-operator INT8 graph and two alternating input buffers.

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

Use Python 3.10, preferably on Apple Silicon with PyTorch MPS. Commands start in this repository's root. Use a separate clone for retraining or conversion. The checked-in B34 checkpoint is family B, seed 1, zero-based epoch 34. The two LiteRT graphs are the original and the fixed-size deployment model. The checked-in FIR coefficients and Wiener taps are the frozen evaluation filters.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/Miroircivil/TFCDiff.git ../TFCDiff
git -C ../TFCDiff checkout 7a397e7a0d990b5a7ee13ff209f128222353a558
```

Download [QTDB](https://physionet.org/content/qtdb/1.0.0/) and [NSTDB](https://physionet.org/content/nstdb/1.0.0/) from PhysioNet. Extract their record files into the upstream checkout under `data/qt-database-1.0.0/` and `data/mit-bih-noise-stress-test-database-1.0.0/`. Use a trusted checkout and locally generated caches. The upstream pipeline reads Python pickles. Keep the upstream `rnd_train.npy`, `rnd_test.npy`, `config/base.yaml` and `check_points/model.pth` from the specified commit.

```sh
python scripts/prepare_data.py ../TFCDiff
python scripts/validate.py
python scripts/reference.py ../TFCDiff
python scripts/evaluate.py
python scripts/bootstrap.py
python scripts/verify_graphs.py . graph_run
```

The preparation script uses the archived record order for the upstream random crops. It checks the resulting array hashes before saving. The disjoint partitions cover 71 training records (25,418 windows), 10 calibration records (320 selected windows), 10 validation records (3,580 windows) and 14 test records (5,012 windows). A test record contains 358 single-lead windows. The splits are in `data/`.

The reference script uses one TFCDiff generation per window, seed 1, batches of 50 and a final batch of 12. Allow several hours for this step. With a trusted local copy of the original single-generation predictions, place the float32 array of shape (5012, 3600) at `data/tfcdiff_pred.npy` and skip reference inference. The paper's reference array has the raw-byte digest listed under `TFCDiff-1` in `evidence/all_method_summaries.json`. The reference is stochastic and results can vary across devices. FP32 arithmetic can also vary slightly. For the original INT8 code comparison the script requires identical stored input and output hashes. Use a fresh output directory for `graph_run`.

`results/` receives per-window and per-record scores and paired bootstrap intervals. The archived summaries in `evidence/` cover host metrics, board scores, quantisation and deployment. Run `python scripts/check_timing.py evidence/rt_uart.txt` to recompute timing directly from the captured UART log.

## Training and calibration

Run the following in a separate checkout with prepared arrays. Each seed starts with A before B so that both objectives share an initial state and data order. Training writes checkpoints and may replace the local frozen weight file. The evaluation script deliberately checks the exact published weights.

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

For the frozen B34 bit-width study, start with the published weights, run `validate.py` and then run the calibration and integer simulations.

```sh
python scripts/02_calibrate_indep.py
python scripts/s4_05_run_quant_and_eval.py
python scripts/convert_deployment.py
```

The conversion script checks the 17-operator output against the 51-operator graph on all 3,580 validation windows. To regenerate the original LiteRT graph from PyTorch, first run `python scripts/s4_03b_dump_pt_weights_npz.py`. In a separate Python 3.10 environment with TensorFlow 2.19.0, run `python scripts/s4_04_export_tflite.py`. This overwrites the local model. Converter versions may affect byte identity.

## ESP32-S3

Use ESP-IDF 6.1.1 with an ESP32-S3, 8 MB flash and 8 MB octal PSRAM. The original measurements used 160 MHz and the debug build. Run `python scripts/prepare_board.py` after validation and host evaluation to create the local binary payloads. Set `ESPPORT` to the board's serial device and source the ESP-IDF environment. Flashing replaces the board application.

```sh
idf.py -C firmware/tfc_b34_rt set-target esp32s3
idf.py -C firmware/tfc_b34_rt build
idf.py -C firmware/tfc_b34_rt -p "$ESPPORT" flash
python scripts/capture_rt.py
python scripts/check_timing.py scheduling/rt_uart.txt
```

For the consistency check use `tfc_b34_consist` and `scripts/capture_consist.py`. For the accelerated single-record test use `tfc_b34_sel32` and `scripts/capture_sel32.py`. Flash each matching project before its capture. Run `python scripts/score_board_waveforms.py` after capturing both waveform sets. The real-time ticker uses a hardware timer and FreeRTOS tasks. The processing timer starts after the buffer is full. The network invocation occupies about 38 ms of the 1.08 s processing cycle.

## Attribution

The benchmark, preprocessing and reference model come from [TFCDiff](https://github.com/Miroircivil/TFCDiff) by Li et al. ([DOI](https://doi.org/10.1109/JBHI.2026.3732677)). Obtain the upstream code and weights under their original terms. This repository includes the coursework model and implementation. Original ECG records, noise recordings, upstream model weights and generated waveforms are retrieved or generated locally. Codex and Grok assisted with planning, implementation, verification and drafting.
