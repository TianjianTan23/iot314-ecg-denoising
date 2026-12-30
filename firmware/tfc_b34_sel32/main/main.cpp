#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdint>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_system.h"
#include "esp_err.h"
#include "esp_mac.h"
#include "esp_task_wdt.h"
#include "driver/uart.h"
#include "driver/uart_vfs.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "quant_params.h"
#include "fir_coeffs.h"

extern const uint8_t model_w8a8_start[] asm("_binary_model_w8a8_tflite_start");
extern const uint8_t model_w8a8_end[] asm("_binary_model_w8a8_tflite_end");
static const int kArenaW8 = 96 * 1024;
alignas(16) static uint8_t g_arena_w8[kArenaW8];
static tflite::MicroInterpreter *g_run = nullptr;
static TfLiteTensor *g_in = nullptr;
static TfLiteTensor *g_out_tensor = nullptr;
static const uint8_t kTypeIn = 0x01;
static const uint8_t kTypeResult = 0x02;
static const uint8_t kTypePing = 0x10;
static const uint8_t kTypeAbort = 0x11;
static const uint8_t kTypeAckIn = 0x81;
static const uint8_t kTypeNack = 0x82;
static const uint8_t kTypePong = 0x90;
static const uint8_t kTypeReady = 0x91;
static uint32_t rolling_csum(const uint8_t *data, size_t len) { uint32_t c=0; for(size_t i=0;i<len;++i) c=c*131u+(uint32_t)data[i]; return c; }
static void pad_symmetric(const float *x, int n, int pad, float *xp) { for(int i=0;i<pad;++i) xp[i]=x[pad-1-i]; for(int i=0;i<n;++i) xp[pad+i]=x[i]; for(int i=0;i<pad;++i) xp[pad+n+i]=x[n-1-i]; }
static void convolve_valid(const float *xp, const float *h, int k, float *y, int y_n) { for(int i=0;i<y_n;++i){ double acc=0.0; for(int j=0;j<k;++j) acc+=(double)h[j]*(double)xp[i+j]; y[i]=(float)acc; } }
static int8_t quantize(float x, float scale, int zp) { int qi=(int)lrintf(x/scale+(float)zp); if(qi<-128) qi=-128; if(qi>127) qi=127; return (int8_t)qi; }
struct WorkBuf { float v[1200], b[1200], detail[1200]; float xp[3600+84], hx[3600], u[1200], ones[121], upm[1200+120]; float up2[3600]; float ytmp[3600]; int8_t in_codes[2400]; int8_t out_codes[1200]; };
static WorkBuf *g_wb = nullptr;
static bool process_w8a8(const float *buf, float *y_out, float *g_out, int8_t *in_codes, int8_t *out_codes) {
  WorkBuf &w=*g_wb; float *v=w.v,*b=w.b,*detail=w.detail,*xp=w.xp,*hx=w.hx,*u=w.u,*ones=w.ones,*upm=w.upm,*up2=w.up2;
  pad_symmetric(buf,3600,42,xp); convolve_valid(xp,kFirCoeffs,85,hx,3600);
  for(int m=0;m<1200;++m){ u[m]=hx[3*m+1]; } for(int i=0;i<121;++i){ ones[i]=1.0f/121.0f; }
  pad_symmetric(u,1200,60,upm); convolve_valid(upm,ones,121,b,1200);
  float max_v=0.f,max_b=0.f; for(int m=0;m<1200;++m){ v[m]=u[m]-b[m]; float av=fabsf(v[m]),ab=fabsf(b[m]); if(av>max_v)max_v=av; if(ab>max_b)max_b=ab; }
  float g=max_v>max_b?max_v:max_b; if(g<0.001f)g=0.001f; *g_out=g;
  for(int m=0;m<1200;++m){ in_codes[2*m]=quantize(v[m]/g,kInputScale,kInputZp); in_codes[2*m+1]=quantize(b[m]/g,kInputScale,kInputZp); }
  memcpy(g_in->data.int8,in_codes,2400); if(g_run->Invoke()!=kTfLiteOk) return false;
  memcpy(out_codes,g_out_tensor->data.int8,1200);
  for(int m=0;m<1200;++m){ float dn=(float)((int)out_codes[m]-kOutputZp)*kOutputScale; detail[m]=v[m]+dn*g; }
  for(int i=0;i<3600;++i){ up2[i]=0.f; } for(int m=0;m<1200;++m){ up2[3*m+1]=detail[m]; }
  pad_symmetric(up2,3600,42,xp); convolve_valid(xp,kFirCoeffs,85,hx,3600);
  for(int i=0;i<3600;++i) y_out[i]=3.0f*hx[i];
  for(int i=0;i<3600;++i) if(!std::isfinite(y_out[i])) return false;
  return true;
}
static int read_exact(uint8_t *dst, size_t n, int timeout_ms) { size_t got=0; int64_t t0=esp_timer_get_time(); while(got<n){ int r=uart_read_bytes(UART_NUM_0, dst+got, n-got, pdMS_TO_TICKS(20)); if(r>0){ got+=(size_t)r; t0=esp_timer_get_time(); } else { if((esp_timer_get_time()-t0)/1000>timeout_ms) return (int)got; esp_task_wdt_reset(); vTaskDelay(pdMS_TO_TICKS(1)); } } return (int)got; }
static bool write_all(const uint8_t *src, size_t n) { size_t off=0; while(off<n){ size_t chunk=n-off; if(chunk>256) chunk=256; int w=uart_write_bytes(UART_NUM_0, (const char*)(src+off), chunk); if(w<=0){ vTaskDelay(pdMS_TO_TICKS(2)); w=uart_write_bytes(UART_NUM_0, (const char*)(src+off), chunk); if(w<=0) return false; } off+=(size_t)w; if((off & 0x3FF)==0){ uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(200)); esp_task_wdt_reset(); } } uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(500)); return true; }
static void crc_feed(uint32_t &crc, const uint8_t *p, size_t n) { for(size_t i=0;i<n;++i){ crc^=p[i]; for(int bit=0;bit<8;++bit){ uint32_t mask=-(crc&1u); crc=(crc>>1)^(0xEDB88320u&mask); } } }
static bool send_frame(uint8_t type, uint32_t win, const uint8_t *payload, uint32_t nbytes) {
  uint8_t hdr[14]; hdr[0]='T'; hdr[1]='F'; hdr[2]='R'; hdr[3]='7'; hdr[4]=type; hdr[5]=1; memcpy(hdr+6,&win,4); memcpy(hdr+10,&nbytes,4);
  uint32_t crc=0xFFFFFFFFu; crc_feed(crc,hdr,14); if(payload && nbytes) crc_feed(crc,payload,nbytes); crc=~crc;
  if(!write_all(hdr,14)) return false;
  if(nbytes && payload){ size_t off=0; while(off<nbytes){ size_t chunk=nbytes-off; if(chunk>1024) chunk=1024; if(!write_all(payload+off,chunk)) return false; off+=chunk; vTaskDelay(pdMS_TO_TICKS(2)); } }
  uint8_t cbuf[4]; memcpy(cbuf,&crc,4); return write_all(cbuf,4);
}
static bool recv_frame(uint8_t *type, uint32_t *win, uint8_t *payload, uint32_t max_n, uint32_t *nbytes, int timeout_ms) {
  uint8_t b; int64_t deadline=esp_timer_get_time()+(int64_t)timeout_ms*1000; int stage=0; const char *magic="TFR7";
  while(esp_timer_get_time()<deadline){ uint8_t rb; int r=uart_read_bytes(UART_NUM_0,&rb,1,pdMS_TO_TICKS(20)); if(r!=1){ esp_task_wdt_reset(); vTaskDelay(pdMS_TO_TICKS(1)); continue; } b=rb; if(b==(uint8_t)magic[stage]){ stage++; if(stage==4) break; } else stage=(b==(uint8_t)magic[0])?1:0; }
  if(stage!=4) return false;
  uint8_t hdr[10]; if(read_exact(hdr,10,timeout_ms)!=10) return false;
  *type=hdr[0]; uint8_t ver=hdr[1]; memcpy(win,hdr+2,4); memcpy(nbytes,hdr+6,4);
  if(ver!=1||*nbytes>max_n) return false;
  if(*nbytes && read_exact(payload,*nbytes,timeout_ms)!=(int)*nbytes) return false;
  uint8_t cbuf[4]; if(read_exact(cbuf,4,timeout_ms)!=4) return false; uint32_t crc_got; memcpy(&crc_got,cbuf,4);
  uint8_t full_hdr[14]; full_hdr[0]='T'; full_hdr[1]='F'; full_hdr[2]='R'; full_hdr[3]='7'; memcpy(full_hdr+4,hdr,10);
  uint32_t crc=0xFFFFFFFFu; crc_feed(crc,full_hdr,14); if(*nbytes) crc_feed(crc,payload,*nbytes); crc=~crc; return crc==crc_got;
}
static void model_id_hex(const uint8_t *data, size_t n, char *out17) { uint32_t c=rolling_csum(data,n); uint32_t c2=2166136261u; for(size_t i=0;i<n;++i){ c2^=data[i]; c2*=16777619u; } static const char *hexd="0123456789abcdef"; uint64_t v=((uint64_t)c<<32)|(uint64_t)c2; for(int i=15;i>=0;--i) out17[15-i]=hexd[(v>>(i*4))&15]; out17[16]=0; }
extern "C" void app_main(void) {
  /* CH343 (1A86:55D3) USB-UART on UART0 */
  esp_err_t uerr = uart_driver_install(UART_NUM_0, 8192, 4096, 0, NULL, 0);
  if(uerr==ESP_OK || uerr==ESP_ERR_INVALID_STATE){ uart_vfs_dev_use_driver(UART_NUM_0); uerr=ESP_OK; }
  setvbuf(stdin, NULL, _IONBF, 0); setvbuf(stdout, NULL, _IONBF, 0);
  esp_task_wdt_add(NULL);
  printf("TFR7_BOOT uart_install=%d bridge=CH343 uart0\n", (int)uerr);
  fflush(stdout);
  uint8_t mac[6]; esp_read_mac(mac, ESP_MAC_WIFI_STA);
  size_t model_size=(size_t)(model_w8a8_end-model_w8a8_start); char model_sha[17]; model_id_hex(model_w8a8_start, model_size, model_sha);
  const auto *model=tflite::GetModel(model_w8a8_start);
  static tflite::MicroMutableOpResolver<8> ops; ops.AddConv2D(); ops.AddAdd(); ops.AddResizeNearestNeighbor();
  static tflite::MicroInterpreter runner(model, ops, g_arena_w8, sizeof(g_arena_w8));
  if (runner.AllocateTensors() != kTfLiteOk) { printf("TFR7_FAIL alloc\n"); return; }
  g_run=&runner; g_in=runner.input(0); g_out_tensor=runner.output(0); unsigned arena_used=(unsigned)runner.arena_used_bytes();
  g_wb=(WorkBuf*)heap_caps_malloc(sizeof(WorkBuf), MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
  if(!g_wb) g_wb=(WorkBuf*)heap_caps_malloc(sizeof(WorkBuf), MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
  if(!g_wb){ printf("TFR7_FAIL workbuf\n"); return; }
  const uint32_t kResultN=2400+1200+4+3600*4+4+4;
  uint8_t *result_buf=(uint8_t*)heap_caps_malloc(kResultN, MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
  float *xin=(float*)heap_caps_malloc(3600*sizeof(float), MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
  uint8_t *in_payload=(uint8_t*)heap_caps_malloc(14400+64, MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
  if(!result_buf||!xin||!in_payload){ printf("TFR7_FAIL psram\n"); return; }
  printf("TFR7_READY mac=%02x:%02x:%02x:%02x:%02x:%02x arena_used=%u arena_cap=%u model_id=%s model_size=%u wifi=off cpu=160MHz opt=debug\n",
         mac[0],mac[1],mac[2],mac[3],mac[4],mac[5], arena_used,(unsigned)sizeof(g_arena_w8),model_sha,(unsigned)model_size);
  fflush(stdout);
  { char info[256]; int n=snprintf(info,sizeof(info),"READY arena=%u id=%s",arena_used,model_sha); send_frame(kTypeReady,0,(const uint8_t*)info,(uint32_t)n); }
  while(true){
    esp_task_wdt_reset(); uint8_t type=0; uint32_t win=0,nbytes=0;
    bool ok=recv_frame(&type,&win,in_payload,14400+64,&nbytes,60000); if(!ok) continue;
    if(type==kTypePing){ send_frame(kTypePong,win,nullptr,0); continue; }
    if(type==kTypeAbort){ send_frame(kTypeAckIn,win,(const uint8_t*)"ABORT",5); continue; }
    if(type!=kTypeIn||nbytes!=14400){ const char *msg="BAD_TYPE_OR_LEN"; send_frame(kTypeNack,win,(const uint8_t*)msg,(uint32_t)strlen(msg)); continue; }
    memcpy(xin,in_payload,14400); send_frame(kTypeAckIn,win,nullptr,0);
    int64_t t0=esp_timer_get_time(); float g=0.f;
    bool pok=process_w8a8(xin,g_wb->ytmp,&g,g_wb->in_codes,g_wb->out_codes);
    int64_t t1=esp_timer_get_time();
    if(!pok){ const char *msg="INVOKE_OR_NONFINITE"; send_frame(kTypeNack,win,(const uint8_t*)msg,(uint32_t)strlen(msg)); continue; }
    uint8_t *p=result_buf; memcpy(p,g_wb->in_codes,2400); p+=2400; memcpy(p,g_wb->out_codes,1200); p+=1200; memcpy(p,&g,4); p+=4; memcpy(p,g_wb->ytmp,3600*4); p+=3600*4;
    uint32_t csum=rolling_csum(result_buf,2400+1200+4+3600*4); memcpy(p,&csum,4); p+=4; uint32_t proc_us=(uint32_t)(t1-t0); memcpy(p,&proc_us,4);
    send_frame(kTypeResult,win,result_buf,kResultN);
  }
}
