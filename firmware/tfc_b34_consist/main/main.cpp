#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdint>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "quant_params.h"
#include "fir_coeffs.h"

extern const uint8_t model_start[] asm("_binary_model_tflite_start");
extern const uint8_t model_end[] asm("_binary_model_tflite_end");
extern const uint8_t in40_start[] asm("_binary_in40_codes_bin_start");
extern const uint8_t in40_end[] asm("_binary_in40_codes_bin_end");
extern const uint8_t c40_start[] asm("_binary_c40_out_codes_bin_start");
extern const uint8_t c40_end[] asm("_binary_c40_out_codes_bin_end");
extern const uint8_t x40_start[] asm("_binary_x40_raw_bin_start");
extern const uint8_t x40_end[] asm("_binary_x40_raw_bin_end");

alignas(16) static uint8_t g_arena[kArenaBytes];

static void pad_symmetric(const float *x, int n, int pad, float *xp) {
  for (int i = 0; i < pad; ++i) xp[i] = x[pad - 1 - i];
  for (int i = 0; i < n; ++i) xp[pad + i] = x[i];
  for (int i = 0; i < pad; ++i) xp[pad + n + i] = x[n - 1 - i];
}
static void convolve_valid(const float *xp, const float *h, int k, float *y, int y_n) {
  for (int i = 0; i < y_n; ++i) {
    double acc = 0.0;
    for (int j = 0; j < k; ++j) acc += (double)h[j] * (double)xp[i + j];
    y[i] = (float)acc;
  }
}
static void frontend_features(const float *x3600, float *v, float *b, float *g_out) {
  const int pad = 42;
  static float xp[3600 + 84], hx[3600], u[1200], up[1200 + 120], ones[121];
  pad_symmetric(x3600, 3600, pad, xp);
  convolve_valid(xp, kFirCoeffs, 85, hx, 3600);
  for (int m = 0; m < 1200; ++m) u[m] = hx[3 * m + 1];
  for (int i = 0; i < 121; ++i) ones[i] = 1.0f / 121.0f;
  pad_symmetric(u, 1200, 60, up);
  convolve_valid(up, ones, 121, b, 1200);
  float max_v = 0.f, max_b = 0.f;
  for (int m = 0; m < 1200; ++m) {
    v[m] = u[m] - b[m];
    float av = fabsf(v[m]), ab = fabsf(b[m]);
    if (av > max_v) max_v = av;
    if (ab > max_b) max_b = ab;
  }
  float g = max_v > max_b ? max_v : max_b;
  if (g < 0.001f) g = 0.001f;
  *g_out = g;
}
static void reconstruct(const float *detail, float *y3600) {
  static float up[3600], xp[3600 + 84], hx[3600];
  for (int i = 0; i < 3600; ++i) up[i] = 0.f;
  for (int m = 0; m < 1200; ++m) up[3 * m + 1] = detail[m];
  pad_symmetric(up, 3600, 42, xp);
  convolve_valid(xp, kFirCoeffs, 85, hx, 3600);
  for (int i = 0; i < 3600; ++i) y3600[i] = 3.0f * hx[i];
}
static int8_t quantize(float x, float scale, int zp) {
  int qi = (int)lrintf(x / scale + (float)zp);
  if (qi < -128) qi = -128;
  if (qi > 127) qi = 127;
  return (int8_t)qi;
}
static uint32_t crc32_bytes(const uint8_t *data, size_t len) {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) {
      uint32_t mask = -(crc & 1u);
      crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
  }
  return ~crc;
}
static void emit_hex_record(const char *tag, int win, int part, int nparts, const uint8_t *data, size_t n) {
  uint32_t crc = crc32_bytes(data, n);
  printf("REC %s %d %d %d %u %08lx ", tag, win, part, nparts, (unsigned)n, (unsigned long)crc);
  static const char *hexd = "0123456789abcdef";
  for (size_t i = 0; i < n; ++i) {
    unsigned v = data[i];
    putchar(hexd[(v >> 4) & 15]);
    putchar(hexd[v & 15]);
  }
  putchar(10);
  fflush(stdout);
  vTaskDelay(pdMS_TO_TICKS(15));
}

static void emit_hex_chunked(const char *tag, int win, const uint8_t *data, size_t total) {
  const size_t chunk = 256;
  int nparts = (int)((total + chunk - 1) / chunk);
  for (int p = 0; p < nparts; ++p) {
    size_t off = (size_t)p * chunk;
    size_t n = total - off;
    if (n > chunk) n = chunk;
    emit_hex_record(tag, win, p, nparts, data + off, n);
  }
}

extern "C" void app_main(void) {
  const auto *model = tflite::GetModel(model_start);
  tflite::MicroMutableOpResolver<8> ops;
  ops.AddConv2D();
  ops.AddAdd();
  ops.AddResizeNearestNeighbor();
  tflite::MicroInterpreter runner(model, ops, g_arena, sizeof(g_arena));
  if (runner.AllocateTensors() != kTfLiteOk) {
    printf("ALLOC_FAIL\n");
    return;
  }
  auto *input = runner.input(0);
  auto *output = runner.output(0);
  const int8_t *in40 = reinterpret_cast<const int8_t *>(in40_start);
  const int8_t *c40 = reinterpret_cast<const int8_t *>(c40_start);
  printf("META arena=%u model=%u\n", (unsigned)runner.arena_used_bytes(), (unsigned)(model_end - model_start));
  int total_mismatch = 0, max_abs_diff = 0, first_win = -1, first_idx = -1;
  int64_t t0 = esp_timer_get_time();
  for (int w = 0; w < kNumWindows; ++w) {
    memcpy(input->data.int8, in40 + w * kFeatLen * 2, kFeatLen * 2);
    runner.Invoke();
    int mism = 0;
    for (int i = 0; i < kFeatLen; ++i) {
      int d = (int)output->data.int8[i] - (int)c40[w * kFeatLen + i];
      if (d) {
        ++mism;
        int ad = d < 0 ? -d : d;
        if (ad > max_abs_diff) max_abs_diff = ad;
        if (first_win < 0) { first_win = w; first_idx = i; }
      }
    }
    total_mismatch += mism;
    printf("A %d %d\n", w, mism);
  }
  int64_t t1 = esp_timer_get_time();
  printf("SUMA total=%d maxabs=%d first_win=%d first_idx=%d arena=%u us=%u\n", total_mismatch, max_abs_diff, first_win, first_idx, (unsigned)runner.arena_used_bytes(), (unsigned)(t1 - t0));
  int8_t *all_in = (int8_t *)heap_caps_malloc(40 * 2400, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  int8_t *all_out = (int8_t *)heap_caps_malloc(40 * 1200, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  float *all_y = (float *)heap_caps_malloc(40 * 3600 * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  float *all_g = (float *)heap_caps_malloc(40 * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!all_in || !all_out || !all_y || !all_g) { printf("PSRAM_FAIL\n"); return; }
  const float *x40 = reinterpret_cast<const float *>(x40_start);
  static float v[1200], b[1200], detail[1200], y3600[3600];
  uint32_t in_mism_total = 0, out_mism_total = 0;
  int in_first_w = -1, out_first_w = -1;
  printf("COMPUTE_B\n");
  for (int w = 0; w < kNumWindows; ++w) {
    float g = 0.f;
    frontend_features(x40 + w * kRawLen, v, b, &g);
    int8_t *in_codes = all_in + w * 2400;
    for (int m = 0; m < kFeatLen; ++m) {
      in_codes[2 * m] = quantize(v[m] / g, kInputScale, kInputZp);
      in_codes[2 * m + 1] = quantize(b[m] / g, kInputScale, kInputZp);
    }
    uint32_t in_mism = 0;
    const int8_t *hin = in40 + w * 2400;
    for (int i = 0; i < 2400; ++i) { if (in_codes[i] != hin[i]) { ++in_mism; if (in_first_w < 0) in_first_w = w; } }
    in_mism_total += in_mism;
    memcpy(input->data.int8, in_codes, 2400);
    runner.Invoke();
    int8_t *out_codes = all_out + w * 1200;
    memcpy(out_codes, output->data.int8, 1200);
    uint32_t out_mism = 0;
    const int8_t *hout = c40 + w * 1200;
    for (int i = 0; i < 1200; ++i) { if (out_codes[i] != hout[i]) { ++out_mism; if (out_first_w < 0) out_first_w = w; } }
    out_mism_total += out_mism;
    for (int m = 0; m < 1200; ++m) detail[m] = v[m] + ((out_codes[m] - kOutputZp) * kOutputScale) * g;
    reconstruct(detail, y3600);
    memcpy(all_y + w * 3600, y3600, sizeof(float) * 3600);
    all_g[w] = g;
    printf("B %d in_mism=%u out_mism=%u\n", w, (unsigned)in_mism, (unsigned)out_mism);
  }
  printf("SUMB in=%u out=%u in_first=%d out_first=%d arena=%u\n", (unsigned)in_mism_total, (unsigned)out_mism_total, in_first_w, out_first_w, (unsigned)runner.arena_used_bytes());
  printf("DUMP_START\n");
  for (int w = 0; w < kNumWindows; ++w) {
    emit_hex_chunked("IN", w, (const uint8_t *)(all_in + w * 2400), 2400);
    emit_hex_chunked("OUT", w, (const uint8_t *)(all_out + w * 1200), 1200);
    emit_hex_chunked("G", w, (const uint8_t *)(&all_g[w]), 4);
    emit_hex_chunked("Y", w, (const uint8_t *)(all_y + w * 3600), 3600 * 4);
    printf("WIN_DONE %d\n", w);
    fflush(stdout);
    vTaskDelay(pdMS_TO_TICKS(30));
  }
  printf("END_EXPORT\n");
  while (true) vTaskDelay(pdMS_TO_TICKS(1000));
}
