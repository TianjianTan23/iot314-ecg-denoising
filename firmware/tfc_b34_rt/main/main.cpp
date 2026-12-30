#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdint>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "driver/gptimer.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_task_wdt.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "quant_params.h"
#include "fir_coeffs.h"

extern const uint8_t model_w8a8_start[] asm("_binary_model_w8a8_tflite_start");
extern const uint8_t x40_start[] asm("_binary_x40_raw_bin_start");

static const int kNWin = 40;
static const int kNSamp = kNWin * 3600;
static const int kRing = 2;
static const int kArenaW8 = 96 * 1024;

enum MethodId : int { M_W8A8=0, M_COUNT=1 };
static const char *kMethodName[1] = {"W8A8"};

alignas(16) static uint8_t g_arena_w8[kArenaW8];

static QueueHandle_t g_tickq;
static QueueHandle_t g_readyq;
static SemaphoreHandle_t g_slot_free;
static SemaphoreHandle_t g_method_done;

static volatile uint32_t g_next_tick = 0;
static volatile uint32_t g_queue_full = 0;
static volatile uint32_t g_drops = 0;
static volatile uint32_t g_duplicates = 0;
static volatile uint32_t g_disorder = 0;
static volatile uint32_t g_overwrite = 0;
static volatile uint32_t g_qdepth_max = 0;
static volatile int64_t g_max_late_us = 0;
static volatile int64_t g_sum_period_us = 0;
static volatile uint32_t g_period_n = 0;
static volatile int64_t g_prev_sample_us = 0;
static volatile uint32_t g_deadline_miss = 0;
static volatile uint32_t g_expected_tick = 0;
static volatile int g_backlog_max = 0;
static volatile int g_sampling_enable = 0;
static volatile int g_active_method = -1;
static volatile int g_wins_done = 0;
static volatile int g_target_wins = 0;
static volatile int g_fatal_stop = 0;
static volatile int64_t g_first_valid_sample_us = 0;
static volatile int64_t g_last_valid_sample_us = 0;
static volatile uint32_t g_valid_samples = 0;

static int64_t g_t0_us = 0;
static gptimer_handle_t g_gpt = nullptr;
static float (*g_ring)[3600] = nullptr;
static int g_ring_win_id[kRing];
static int64_t g_first_waits[kRing];
static int64_t g_fill_dones[kRing];
static int g_fill_slot = 0;

struct WinStat {
  int win;
  int64_t t_fill, t0, t1, t2, t3;
  int64_t pre_us, inv_us, rec_us, proc_us, e2e_us, wait_us;
  int inv_st; int finite_ok;
};
static WinStat g_stats[40];

static tflite::MicroInterpreter *g_run_w8 = nullptr;
static TfLiteTensor *g_in_w8 = nullptr;

static const double kSosZi[2][2] = {
  {0.91463994970679752, -0.30293683300554025},
  {-0.99340230300351018, 0.99340230300348831},
};

static void vol_inc(volatile uint32_t &x) { x = x + 1; }

static bool IRAM_ATTR on_timer(gptimer_handle_t, const gptimer_alarm_event_data_t *, void *) {
  BaseType_t hp = pdFALSE;
  uint32_t n = g_next_tick;
  if (!g_sampling_enable) {
    uint64_t next = (uint64_t)llround((double)(n + 1) * 1000000.0 / 360.0);
    gptimer_alarm_config_t na = {.alarm_count = next, .reload_count = 0, .flags = {.auto_reload_on_alarm = false}};
    gptimer_set_alarm_action(g_gpt, &na);
    return false;
  }
  if (xQueueSendFromISR(g_tickq, &n, &hp) != pdTRUE) {
    vol_inc(g_queue_full); vol_inc(g_drops);
  } else {
    g_next_tick = n + 1;
  }
  uint64_t next = (uint64_t)llround((double)(n + 1) * 1000000.0 / 360.0);
  gptimer_alarm_config_t na = {.alarm_count = next, .reload_count = 0, .flags = {.auto_reload_on_alarm = false}};
  gptimer_set_alarm_action(g_gpt, &na);
  return hp == pdTRUE;
}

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
static void convolve_valid_d(const float *xp, const double *h, int k, float *y, int y_n) {
  for (int i = 0; i < y_n; ++i) {
    double acc = 0.0;
    for (int j = 0; j < k; ++j) acc += h[j] * (double)xp[i + j];
    y[i] = (float)acc;
  }
}
static int8_t quantize(float x, float scale, int zp) {
  int qi = (int)lrintf(x / scale + (float)zp);
  if (qi < -128) qi = -128;
  if (qi > 127) qi = 127;
  return (int8_t)qi;
}
static void odd_extend(const float *x, int n, int pad, float *xp) {
  for (int i = 0; i < pad; ++i) xp[pad - 1 - i] = 2.0f * x[0] - x[i + 1];
  for (int i = 0; i < n; ++i) xp[pad + i] = x[i];
  for (int i = 0; i < pad; ++i) xp[pad + n + i] = 2.0f * x[n - 1] - x[n - 2 - i];
}
static void sosfilt_df2t(const double sos[2][6], const float *xin, int n, float *yout, double x0_scale, bool use_zi) {
  static float stage[3600 + 64];
  const float *cur = xin;
  for (int s = 0; s < 2; ++s) {
    double a0 = sos[s][3];
    double b0 = sos[s][0] / a0, b1 = sos[s][1] / a0, b2 = sos[s][2] / a0;
    double a1 = sos[s][4] / a0, a2 = sos[s][5] / a0;
    double z1 = use_zi ? (kSosZi[s][0] * x0_scale) : 0.0;
    double z2 = use_zi ? (kSosZi[s][1] * x0_scale) : 0.0;
    for (int i = 0; i < n; ++i) {
      double xi = cur[i];
      double yi = b0 * xi + z1;
      z1 = b1 * xi - a1 * yi + z2;
      z2 = b2 * xi - a2 * yi;
      stage[i] = (float)yi;
    }
    cur = stage;
  }
  memcpy(yout, stage, n * sizeof(float));
}

struct WorkBuf {
  float v[1200], b[1200], detail[1200];
  float xp[3600 + 84], hx[3600], u[1200], ones[121], upm[1200 + 120];
  float up2[3600];
  float xp_w[3600 + 510];
  float xp_b[3600 + 30], fwd[3600 + 30], rev_in[3600 + 30], rev_out[3600 + 30];
  float ytmp[3600];
};
static WorkBuf *g_wb = nullptr;

// Returns 0 on success; non-zero TfLiteStatus on Invoke failure.
static int process_window(int method, const float *buf, float *y_out_optional, int64_t *t1_out, int64_t *t2_out) {
  (void)method;
  WorkBuf &w = *g_wb;
  float *v=w.v,*b=w.b,*detail=w.detail,*xp=w.xp,*hx=w.hx,*u=w.u,*ones=w.ones,*upm=w.upm,*up2=w.up2;
  float *y = y_out_optional ? y_out_optional : w.ytmp;
  if (t1_out) *t1_out = 0;
  if (t2_out) *t2_out = 0;
  pad_symmetric(buf, 3600, 42, xp);
  convolve_valid(xp, kFirCoeffs, 85, hx, 3600);
  for (int m = 0; m < 1200; ++m) u[m] = hx[3 * m + 1];
  for (int i = 0; i < 121; ++i) ones[i] = 1.0f / 121.0f;
  pad_symmetric(u, 1200, 60, upm);
  convolve_valid(upm, ones, 121, b, 1200);
  float max_v = 0, max_b = 0;
  for (int m = 0; m < 1200; ++m) {
    v[m] = u[m] - b[m];
    float av = fabsf(v[m]), ab = fabsf(b[m]);
    if (av > max_v) max_v = av;
    if (ab > max_b) max_b = ab;
  }
  float g = max_v > max_b ? max_v : max_b;
  if (g < 0.001f) g = 0.001f;
  for (int m = 0; m < 1200; ++m) {
    g_in_w8->data.int8[2 * m] = quantize(v[m] / g, kInputScale, kInputZp);
    g_in_w8->data.int8[2 * m + 1] = quantize(b[m] / g, kInputScale, kInputZp);
  }
  int64_t t1 = esp_timer_get_time();
  TfLiteStatus st = g_run_w8->Invoke();
  int64_t t2 = esp_timer_get_time();
  if (t1_out) *t1_out = t1;
  if (t2_out) *t2_out = t2;
  if (st != kTfLiteOk) return (int)st;
  auto *out = g_run_w8->output(0);
  for (int m = 0; m < 1200; ++m) {
    float dn = (float)((int)out->data.int8[m] - kOutputZp) * kOutputScale;
    detail[m] = v[m] + dn * g;
  }
  for (int i = 0; i < 3600; ++i) up2[i] = 0.f;
  for (int m = 0; m < 1200; ++m) up2[3 * m + 1] = detail[m];
  pad_symmetric(up2, 3600, 42, xp);
  convolve_valid(xp, kFirCoeffs, 85, hx, 3600);
  for (int i = 0; i < 3600; ++i) y[i] = 3.0f * hx[i];
  return 0;
}

static void sample_task(void *) {
  const float *x40 = reinterpret_cast<const float *>(x40_start);
  int local = 0;
  int win_abs = 0;
  int64_t first_wait = 0;
  bool have_slot = false;
  for (;;) {
    uint32_t idx;
    if (xQueueReceive(g_tickq, &idx, portMAX_DELAY) != pdTRUE) continue;
    UBaseType_t qd = uxQueueMessagesWaiting(g_tickq);
    if ((uint32_t)qd > g_qdepth_max) g_qdepth_max = (uint32_t)qd;
    int backlog = (int)uxQueueMessagesWaiting(g_readyq);
    if (backlog > g_backlog_max) g_backlog_max = backlog;

    int64_t now = esp_timer_get_time();
    int64_t target = g_t0_us + (int64_t)llround((double)idx * 1000000.0 / 360.0);
    int64_t late = now - target;
    if (late > g_max_late_us) g_max_late_us = late;

    if (idx != g_expected_tick) {
      if (idx < g_expected_tick) vol_inc(g_duplicates); else vol_inc(g_disorder);
      g_expected_tick = idx + 1;
    } else g_expected_tick = idx + 1;

    if (idx >= (uint32_t)kNSamp) continue;

    if (g_valid_samples == 0) g_first_valid_sample_us = now;
    g_last_valid_sample_us = now;
    g_valid_samples = g_valid_samples + 1;
    if (g_prev_sample_us > 0) { g_sum_period_us += (now - g_prev_sample_us); vol_inc(g_period_n); }
    g_prev_sample_us = now;

    if (local == 0) {
      if (xSemaphoreTake(g_slot_free, 0) != pdTRUE) {
        vol_inc(g_overwrite); vol_inc(g_drops); have_slot = false;
      } else {
        have_slot = true; g_ring_win_id[g_fill_slot] = win_abs; first_wait = late;
      }
    }
    if (!have_slot) {
      local++;
      if (local >= 3600) { local = 0; win_abs++; }
      continue;
    }
    g_ring[g_fill_slot][local] = x40[idx];
    local++;
    if (local >= 3600) {
      int slot = g_fill_slot;
      g_first_waits[slot] = first_wait;
      g_fill_dones[slot] = esp_timer_get_time();
      if (xQueueSend(g_readyq, &slot, 0) != pdTRUE) { vol_inc(g_overwrite); xSemaphoreGive(g_slot_free); }
      g_fill_slot = (g_fill_slot + 1) % kRing;
      local = 0; win_abs++; have_slot = false;
    }
  }
}

static void process_task(void *) {
  float *y = g_wb->ytmp;
  for (;;) {
    int slot;
    if (xQueueReceive(g_readyq, &slot, portMAX_DELAY) != pdTRUE) continue;
    int win = g_ring_win_id[slot];
    int method = g_active_method;
    int64_t t_fill = g_fill_dones[slot];
    int64_t t0 = esp_timer_get_time();
    int64_t t1 = 0, t2 = 0;
    int inv_st = process_window(method, g_ring[slot], y, &t1, &t2);
    int64_t t3 = esp_timer_get_time();

    int finite_ok = 1;
    for (int i = 0; i < 3600; ++i) {
      if (!std::isfinite(y[i])) { finite_ok = 0; break; }
    }
    uint32_t c = 0;
    const uint8_t *pb = (const uint8_t *)y;
    for (int i = 0; i < 3600 * 4; ++i) c = c * 131u + pb[i];

    int64_t pre_us = t1 - t0;
    int64_t inv_us = t2 - t1;
    int64_t rec_us = t3 - t2;
    int64_t proc_us = t3 - t0;
    int64_t e2e = t3 - t_fill;
    if (e2e > 10000000LL) vol_inc(g_deadline_miss);

    int wi = g_wins_done;
    if (wi < 40) {
      g_stats[wi] = WinStat{win, t_fill, t0, t1, t2, t3, pre_us, inv_us, rec_us, proc_us, e2e, g_first_waits[slot], inv_st, finite_ok};
    }
    g_wins_done = wi + 1;

    printf("RT_WIN m=%d win=%d t_fill=%lld t0=%lld t1=%lld t2=%lld t3=%lld pre_us=%lld inv_us=%lld rec_us=%lld proc_us=%lld e2e_us=%lld wait_us=%lld inv_st=%d finite=%d ycrc=%08lx\n",
           method, win,
           (long long)t_fill, (long long)t0, (long long)t1, (long long)t2, (long long)t3,
           (long long)pre_us, (long long)inv_us, (long long)rec_us, (long long)proc_us,
           (long long)e2e, (long long)g_first_waits[slot], inv_st, finite_ok, (unsigned long)c);

    xSemaphoreGive(g_slot_free);

    if (inv_st != 0 || !finite_ok) {
      g_fatal_stop = 1;
      g_sampling_enable = 0;
      printf("RT_FAIL reason=%s method=%d win=%d inv_st=%d finite=%d\n",
             inv_st != 0 ? "invoke" : "nonfinite", method, win, inv_st, finite_ok);
      xSemaphoreGive(g_method_done);
      continue;
    }

    if (g_wins_done >= g_target_wins) {
      g_sampling_enable = 0;
      xSemaphoreGive(g_method_done);
    }
  }
}

static void reset_run_counters() {
  g_next_tick = 0; g_queue_full = 0; g_drops = 0; g_duplicates = 0; g_disorder = 0;
  g_overwrite = 0; g_qdepth_max = 0; g_max_late_us = 0; g_sum_period_us = 0; g_period_n = 0;
  g_prev_sample_us = 0; g_deadline_miss = 0; g_expected_tick = 0; g_backlog_max = 0;
  g_wins_done = 0; g_fill_slot = 0; g_fatal_stop = 0;
  g_first_valid_sample_us = 0; g_last_valid_sample_us = 0; g_valid_samples = 0;
  uint32_t tmpu; int tmpi;
  while (xQueueReceive(g_tickq, &tmpu, 0) == pdTRUE) {}
  while (xQueueReceive(g_readyq, &tmpi, 0) == pdTRUE) {}
  while (xSemaphoreTake(g_slot_free, 0) == pdTRUE) {}
  for (int i = 0; i < kRing; ++i) xSemaphoreGive(g_slot_free);
}

static void run_method_rt(int method) {
  g_active_method = method;
  g_target_wins = kNWin;
  reset_run_counters();

  const float *x40 = reinterpret_cast<const float *>(x40_start);
  float *y = g_wb->ytmp;
  int64_t tw0 = esp_timer_get_time();
  int64_t tw1a = 0, tw2a = 0;
  int wst = process_window(method, x40, y, &tw1a, &tw2a);
  int64_t tw3 = esp_timer_get_time();
  printf("RT_WARMUP method=%s pre_us=%lld inv_us=%lld rec_us=%lld proc_us=%lld inv_st=%d\n",
         kMethodName[method],
         (long long)(tw1a - tw0), (long long)(tw2a - tw1a), (long long)(tw3 - tw2a),
         (long long)(tw3 - tw0), wst);
  if (wst != 0) {
    printf("RT_FAIL reason=warmup_invoke method=%s inv_st=%d\n", kMethodName[method], wst);
    g_fatal_stop = 1;
    return;
  }

  size_t free_int = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  size_t free_ps = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  size_t min_int = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
  size_t min_ps = heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM);
  printf("RT_MEM_BEFORE method=%s free_int=%u free_psram=%u min_int=%u min_psram=%u\n",
         kMethodName[method], (unsigned)free_int, (unsigned)free_ps, (unsigned)min_int, (unsigned)min_ps);

  g_t0_us = esp_timer_get_time();
  gptimer_set_raw_count(g_gpt, 0);
  gptimer_alarm_config_t alarm = {
    .alarm_count = (uint64_t)llround(1000000.0 / 360.0),
    .reload_count = 0,
    .flags = {.auto_reload_on_alarm = false},
  };
  gptimer_set_alarm_action(g_gpt, &alarm);
  while (xSemaphoreTake(g_method_done, 0) == pdTRUE) {}
  g_sampling_enable = 1;
  gptimer_start(g_gpt);
  printf("RT_METHOD_START method=%s t0_us=%lld\n", kMethodName[method], (long long)g_t0_us);

  xSemaphoreTake(g_method_done, portMAX_DELAY);
  gptimer_stop(g_gpt);
  g_sampling_enable = 0;
  vTaskDelay(pdMS_TO_TICKS(50));

  double rate = 0.0, mean_period = 0.0;
  if (g_valid_samples >= 2 && g_last_valid_sample_us > g_first_valid_sample_us) {
    uint32_t intervals = g_valid_samples - 1;
    mean_period = (double)(g_last_valid_sample_us - g_first_valid_sample_us) / (double)intervals;
    rate = 1e6 / mean_period;
  }

  int n = g_wins_done;
  int64_t sum_pre=0,sum_inv=0,sum_rec=0,sum_proc=0, mx_proc=0, e2emx=0;
  int64_t arr[40];
  for (int i=0;i<n && i<40;i++){
    sum_pre += g_stats[i].pre_us; sum_inv += g_stats[i].inv_us; sum_rec += g_stats[i].rec_us;
    sum_proc += g_stats[i].proc_us; arr[i]=g_stats[i].proc_us;
    if (g_stats[i].proc_us > mx_proc) mx_proc = g_stats[i].proc_us;
    if (g_stats[i].e2e_us > e2emx) e2emx = g_stats[i].e2e_us;
  }
  for (int i=0;i<n;i++) for (int j=i+1;j<n;j++) if (arr[j]<arr[i]) { int64_t t=arr[i]; arr[i]=arr[j]; arr[j]=t; }
  int64_t med = (n>0)? arr[n/2] : 0;
  int64_t p95 = (n>0)? arr[(int)((n-1)*0.95)] : 0;
  bool pass = (g_fatal_stop==0 && g_drops==0 && g_duplicates==0 && g_overwrite==0 && g_backlog_max<=1 && e2emx < 10000000LL && n==40 && g_valid_samples==(uint32_t)kNSamp);

  printf("RT_METHOD_DONE method=%s wins=%d drops=%u duplicates=%u disorder=%u qfull=%u overwrite=%u qdepth_max=%u backlog_max=%d deadline_miss=%u valid_samples=%u fatal=%d\n",
         kMethodName[method], g_wins_done, (unsigned)g_drops,(unsigned)g_duplicates,(unsigned)g_disorder,
         (unsigned)g_queue_full,(unsigned)g_overwrite,(unsigned)g_qdepth_max,g_backlog_max,(unsigned)g_deadline_miss,
         (unsigned)g_valid_samples, (int)g_fatal_stop);
  printf("RT_METHOD_TIMING method=%s sample_rate_hz=%.6f mean_period_us=%.3f max_late_us=%lld pre_mean_us=%.1f inv_mean_us=%.1f rec_mean_us=%.1f proc_mean_us=%.1f proc_median_us=%lld proc_p95_us=%lld proc_max_us=%lld e2e_max_us=%lld pass=%d\n",
         kMethodName[method], rate, mean_period, (long long)g_max_late_us,
         n? (double)sum_pre/(double)n : 0.0,
         n? (double)sum_inv/(double)n : 0.0,
         n? (double)sum_rec/(double)n : 0.0,
         n? (double)sum_proc/(double)n : 0.0,
         (long long)med, (long long)p95, (long long)mx_proc, (long long)e2emx, (int)pass);
  printf("RT_MEM_AFTER method=%s free_int=%u free_psram=%u min_int=%u min_psram=%u\n",
         kMethodName[method],
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
         (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
         (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM));
}

extern "C" void app_main() {
  printf("SEG_BOOT B34_W8A8_ONLY cpu=160MHz wifi=off opt=debug arena_cap=%u\n", (unsigned)sizeof(g_arena_w8));
  g_wb = (WorkBuf *)heap_caps_malloc(sizeof(WorkBuf), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!g_wb) { printf("RT_FAIL workbuf\n"); return; }
  g_ring = (float (*)[3600])heap_caps_malloc(sizeof(float) * kRing * 3600, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!g_ring) { printf("RT_FAIL ring\n"); return; }
  memset(g_ring, 0, sizeof(float) * kRing * 3600);
  static tflite::MicroMutableOpResolver<8> ops_w8;
  ops_w8.AddConv2D(); ops_w8.AddAdd(); ops_w8.AddResizeNearestNeighbor();
  static tflite::MicroInterpreter run_w8(tflite::GetModel(model_w8a8_start), ops_w8, g_arena_w8, sizeof(g_arena_w8));
  if (run_w8.AllocateTensors() != kTfLiteOk) { printf("RT_FAIL w8_alloc\n"); return; }
  g_run_w8 = &run_w8; g_in_w8 = run_w8.input(0);
  printf("RT_W8_ARENA used=%u loc=INTERNAL_SRAM cap=%u\n", (unsigned)run_w8.arena_used_bytes(), (unsigned)sizeof(g_arena_w8));
  printf("RT_MODEL_EMBEDDED out_scale=%.15f out_zp=%d in_scale=%.15f in_zp=%d\n", (double)kOutputScale, kOutputZp, (double)kInputScale, kInputZp);
  printf("RT_ARENA used=%u\n", (unsigned)run_w8.arena_used_bytes());
  g_tickq = xQueueCreate(1024, sizeof(uint32_t));
  g_readyq = xQueueCreate(kRing, sizeof(int));
  g_slot_free = xSemaphoreCreateCounting(kRing, kRing);
  g_method_done = xSemaphoreCreateBinary();
  gptimer_config_t cfg = {};
  cfg.clk_src = GPTIMER_CLK_SRC_DEFAULT;
  cfg.direction = GPTIMER_COUNT_UP;
  cfg.resolution_hz = 1000000;
  ESP_ERROR_CHECK(gptimer_new_timer(&cfg, &g_gpt));
  gptimer_event_callbacks_t cbs = {.on_alarm = on_timer};
  ESP_ERROR_CHECK(gptimer_register_event_callbacks(g_gpt, &cbs, nullptr));
  ESP_ERROR_CHECK(gptimer_enable(g_gpt));
  xTaskCreatePinnedToCore(sample_task, "sample", 8192, nullptr, 6, nullptr, 0);
  xTaskCreatePinnedToCore(process_task, "process", 24576, nullptr, 4, nullptr, 1);
  vTaskDelay(pdMS_TO_TICKS(100));
  for (int round = 1; round <= 3; ++round) {
    printf("RT_ROUND_START round=%d order=W8A8\n", round);
    run_method_rt((int)M_W8A8);
    if (g_fatal_stop) {
      printf("RT_ABORT after round=%d method=W8A8\n", round);
      printf("RT_ALL_DONE\n");
      while (true) vTaskDelay(pdMS_TO_TICKS(1000));
    }
    printf("RT_ROUND_DONE round=%d\n", round);
    vTaskDelay(pdMS_TO_TICKS(200));
  }
  printf("RT_ALL_DONE\n");
  while (true) vTaskDelay(pdMS_TO_TICKS(1000));
}
