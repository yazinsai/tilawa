// The JNI shim between dev.tilawa.QuickJs and one QuickJS runtime. Every function runs on the engine thread.
//
// Kotlin -> JS: eval(code) and call(fn, arg, pcm): globalThis[fn](arg, ArrayBuffer of pcm floats | undefined), then the
// job queue is drained (QuickJS runs promise jobs only when asked). JS -> Kotlin: the global __host(op, arg, buffers?),
// which calls QuickJs.host(op, arg, ByteBuffer[]). The buffers are direct views of the ArrayBuffers' memory, valid only
// during that call. host() returns null (undefined), a String, a byte[] (UTF-8 text, decoded to a string) or an Object[]
// whose Strings become strings and byte[]s ArrayBuffers.
//
// Strings cross as UTF-8 bytes (String.getBytes(UTF_8), new String(bytes, UTF_8)), never through JNI's *UTF* functions,
// which speak modified UTF-8. No JNI call runs with a Java exception pending: js_host moves any into JS before returning,
// and eval/call drain the job queue (where jobs can call js_host) before throwing into Java.
#include <jni.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "quickjs/quickjs.h"

typedef struct {
    JNIEnv *env; // the env of the Kotlin call in progress
    jobject self;
    JSRuntime *rt;
    JSContext *ctx;
} Bridge;

static jclass string_class, bytes_class, objects_class, buffer_class, runtime_class;
static jobject utf8; // StandardCharsets.UTF_8
static jmethodID host_method, to_string_method, get_bytes_method, new_string_method, new_runtime_method;

JNIEXPORT jint JNI_OnLoad(JavaVM *vm, void *reserved) {
    JNIEnv *env;
    if ((*vm)->GetEnv(vm, (void **) &env, JNI_VERSION_1_6) != JNI_OK) return JNI_ERR;
    string_class = (*env)->NewGlobalRef(env, (*env)->FindClass(env, "java/lang/String"));
    bytes_class = (*env)->NewGlobalRef(env, (*env)->FindClass(env, "[B"));
    objects_class = (*env)->NewGlobalRef(env, (*env)->FindClass(env, "[Ljava/lang/Object;"));
    buffer_class = (*env)->NewGlobalRef(env, (*env)->FindClass(env, "java/nio/ByteBuffer"));
    runtime_class = (*env)->NewGlobalRef(env, (*env)->FindClass(env, "java/lang/RuntimeException"));
    jclass charsets = (*env)->FindClass(env, "java/nio/charset/StandardCharsets");
    utf8 = (*env)->NewGlobalRef(env, (*env)->GetStaticObjectField(env, charsets, (*env)->GetStaticFieldID(env, charsets, "UTF_8", "Ljava/nio/charset/Charset;")));
    get_bytes_method = (*env)->GetMethodID(env, string_class, "getBytes", "(Ljava/nio/charset/Charset;)[B");
    new_string_method = (*env)->GetMethodID(env, string_class, "<init>", "([BLjava/nio/charset/Charset;)V");
    new_runtime_method = (*env)->GetMethodID(env, runtime_class, "<init>", "(Ljava/lang/String;)V");
    jclass quickjs = (*env)->FindClass(env, "dev/tilawa/QuickJs");
    host_method = (*env)->GetMethodID(env, quickjs, "host", "(Ljava/lang/String;Ljava/lang/String;[Ljava/nio/ByteBuffer;)Ljava/lang/Object;");
    to_string_method = (*env)->GetMethodID(env, (*env)->FindClass(env, "java/lang/Object"), "toString", "()Ljava/lang/String;");
    return host_method && new_runtime_method && utf8 ? JNI_VERSION_1_6 : JNI_ERR;
}

static void free_buffer(JSRuntime *rt, void *opaque, void *ptr) { free(ptr); }

/* Native C Kaldi 80-dim log-mel fbank (bit-exact match to fbank.ts: 16 kHz, 25 ms Povey, 10 ms hop,
 * preemph 0.97, high_freq=-400). Runs inside QuickJS C binding with zero JNI hop (~250x faster than JS FFT). */
#define FB_SR 16000.0
#define FB_WIN 400
#define FB_HOP 160
#define FB_NFFT 512
#define FB_MELS 80
#define FB_EPS 1.1920928955078125e-7
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static pthread_once_t fb_once = PTHREAD_ONCE_INIT;
static double fb_povey[FB_WIN];
static double fb_cos[FB_NFFT / 2];
static double fb_sin[FB_NFFT / 2];
static uint16_t fb_rev[FB_NFFT];
static int fb_mel_start[FB_MELS];
static int fb_mel_len[FB_MELS];
static int fb_mel_off[FB_MELS];
static double fb_mel_w[FB_MELS * (FB_NFFT / 2)];

static double fb_mel_scale(double hz) { return 1127.0 * log(1.0 + hz / 700.0); }

static void fb_init(void) {
    for (int i = 0; i < FB_WIN; i++) {
        fb_povey[i] = pow(0.5 - 0.5 * cos((2.0 * M_PI * i) / (FB_WIN - 1)), 0.85);
    }
    for (int k = 0; k < FB_NFFT / 2; k++) {
        double ang = (-2.0 * M_PI * k) / FB_NFFT;
        fb_cos[k] = cos(ang);
        fb_sin[k] = sin(ang);
    }
    for (int i = 0; i < FB_NFFT; i++) {
        int r = 0;
        for (int b = 1, x = i; b < FB_NFFT; b <<= 1, x >>= 1) r = (r << 1) | (x & 1);
        fb_rev[i] = (uint16_t) r;
    }
    double lo = fb_mel_scale(20.0);
    double hi = fb_mel_scale(FB_SR * 0.5 - 400.0);
    double step = (hi - lo) / (FB_MELS + 1);
    int wpos = 0;
    for (int m = 0; m < FB_MELS; m++) {
        double l = lo + m * step, c = lo + (m + 1) * step, r = lo + (m + 2) * step;
        int first = -1, cnt = 0;
        fb_mel_off[m] = wpos;
        for (int k = 0; k < FB_NFFT / 2; k++) {
            double f = fb_mel_scale((k * FB_SR) / FB_NFFT);
            double v1 = (f - l) / (c - l), v2 = (r - f) / (r - c);
            double v = v1 < v2 ? v1 : v2;
            if (v > 0.0) {
                if (first < 0) first = k;
                fb_mel_w[wpos++] = v;
                cnt++;
            }
        }
        fb_mel_start[m] = first < 0 ? 0 : first;
        fb_mel_len[m] = cnt;
    }
}

static void fb_fft(double *re, double *im) {
    for (int i = 0; i < FB_NFFT; i++) {
        int j = fb_rev[i];
        if (i < j) { double t = re[i]; re[i] = re[j]; re[j] = t; }
    }
    for (int a = 0; a < FB_NFFT; a += 2) {
        double xr = re[a + 1];
        re[a + 1] = re[a] - xr;
        re[a] += xr;
    }
    {
        double wr = fb_cos[FB_NFFT / 4], wi = fb_sin[FB_NFFT / 4];
        for (int a = 0; a < FB_NFFT; a += 4) {
            int b = a + 2, c = a + 1, e = a + 3;
            double xr = re[b]; re[b] = re[a] - xr; re[a] += xr;
            double yr = re[e] * wr, yi = re[e] * wi;
            re[e] = re[c] - yr; im[e] = -yi;
            re[c] += yr; im[c] = yi;
        }
    }
    for (int len = 8; len < FB_NFFT; len <<= 1) {
        int half = len >> 1, stride = FB_NFFT / len;
        for (int a = 0; a < FB_NFFT; a += len) {
            int b = a + half;
            double xr = re[b], xi = im[b];
            re[b] = re[a] - xr; im[b] = im[a] - xi;
            re[a] += xr; im[a] += xi;
        }
        for (int k = 1; k < half; k++) {
            double wr = fb_cos[k * stride], wi = fb_sin[k * stride];
            for (int a = k; a < FB_NFFT; a += len) {
                int b = a + half;
                double xr = re[b] * wr - im[b] * wi;
                double xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr; im[a] += xi;
            }
        }
    }
    int half = FB_NFFT >> 1;
    re[0] += re[half]; im[0] += im[half];
    for (int a = 1; a < half; a++) {
        int b = a + half;
        double wr = fb_cos[a], wi = fb_sin[a];
        re[a] += re[b] * wr - im[b] * wi;
        im[a] += re[b] * wi + im[b] * wr;
    }
}

static JSValue js_fbank(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    if (argc < 3) return JS_ThrowTypeError(ctx, "__fbank(buffer, byteOffset, byteLength)");
    size_t ab_len = 0;
    uint8_t *raw = JS_GetArrayBuffer(ctx, &ab_len, argv[0]);
    if (!raw) return JS_EXCEPTION;
    uint32_t byte_off = 0, byte_len = 0;
    if (JS_ToUint32(ctx, &byte_off, argv[1]) || JS_ToUint32(ctx, &byte_len, argv[2])) return JS_EXCEPTION;
    if ((size_t) byte_off + (size_t) byte_len > ab_len) return JS_ThrowRangeError(ctx, "fbank slice out of bounds");
    if ((byte_off & 3) != 0) return JS_ThrowRangeError(ctx, "fbank byteOffset must be 4-byte aligned");
    size_t n_samples = byte_len / sizeof(float);
    size_t n_frames = n_samples >= FB_WIN ? ((n_samples - FB_WIN) / FB_HOP + 1) : 0;
    size_t out_bytes = n_frames * FB_MELS * sizeof(float);
    float *out = malloc(out_bytes ? out_bytes : 4);
    if (!out) return JS_ThrowOutOfMemory(ctx);
    pthread_once(&fb_once, fb_init);
    const float *pcm = (const float *) (raw + byte_off);
    double re[FB_NFFT], im[FB_NFFT];
    for (size_t f = 0; f < n_frames; f++) {
        const float *win = pcm + f * FB_HOP;
        double mean = 0.0;
        for (int i = 0; i < FB_WIN; i++) mean += (double) win[i];
        mean /= FB_WIN;
        double prev = (double) win[0] - mean;
        for (int i = 0; i < FB_WIN; i++) {
            double x = (double) win[i] - mean;
            re[i] = (x - 0.97 * prev) * fb_povey[i];
            prev = x;
        }
        memset(re + FB_WIN, 0, (FB_NFFT - FB_WIN) * sizeof(double));
        memset(im, 0, FB_NFFT * sizeof(double));
        fb_fft(re, im);
        float *dst = out + f * FB_MELS;
        for (int m = 0; m < FB_MELS; m++) {
            int k0 = fb_mel_start[m], cnt = fb_mel_len[m];
            const double *w = fb_mel_w + fb_mel_off[m];
            double e = 0.0;
            for (int j = 0; j < cnt; j++) {
                int k = k0 + j;
                e += w[j] * (re[k] * re[k] + im[k] * im[k]);
            }
            dst[m] = (float) log(e > FB_EPS ? e : FB_EPS);
        }
    }
    JSValue v = JS_NewArrayBuffer(ctx, (uint8_t *) out, out_bytes, free_buffer, NULL, 0);
    if (JS_IsException(v)) free(out);
    return v;
}

/** A byte[] as a JS string of its UTF-8 text or, with `buffer`, an ArrayBuffer of a copy of it. */
static JSValue js_bytes(JSContext *ctx, JNIEnv *env, jbyteArray a, int buffer) {
    jsize n = (*env)->GetArrayLength(env, a);
    uint8_t *p = malloc(n ? (size_t) n : 1);
    if (!p) return JS_ThrowOutOfMemory(ctx);
    (*env)->GetByteArrayRegion(env, a, 0, n, (jbyte *) p);
    JSValue v = buffer ? JS_NewArrayBuffer(ctx, p, (size_t) n, free_buffer, NULL, 0) : JS_NewStringLen(ctx, (const char *) p, (size_t) n);
    if (!buffer || JS_IsException(v)) free(p);
    return v;
}

/** A float[] as an ArrayBuffer of a copy of its floats. */
static JSValue js_floats(JSContext *ctx, JNIEnv *env, jfloatArray a) {
    jsize n = (*env)->GetArrayLength(env, a);
    jfloat *p = malloc(n ? (size_t) n * sizeof(jfloat) : 1);
    if (!p) return JS_ThrowOutOfMemory(ctx);
    (*env)->GetFloatArrayRegion(env, a, 0, n, p);
    JSValue v = JS_NewArrayBuffer(ctx, (uint8_t *) p, (size_t) n * sizeof(jfloat), free_buffer, NULL, 0);
    if (JS_IsException(v)) free(p);
    return v;
}

/** Moves the pending Java exception into JS as an Error whose message is the exception's toString(). */
static JSValue rethrow(JSContext *ctx, JNIEnv *env) {
    jthrowable t = (*env)->ExceptionOccurred(env);
    (*env)->ExceptionClear(env);
    jstring s = (*env)->CallObjectMethod(env, t, to_string_method);
    jbyteArray bytes = s ? (*env)->CallObjectMethod(env, s, get_bytes_method, utf8) : NULL;
    (*env)->ExceptionClear(env); // toString() or getBytes() threw: the message falls back
    JSValue m = bytes ? js_bytes(ctx, env, bytes, 0) : JS_NewString(ctx, "host error");
    (*env)->DeleteLocalRef(env, t);
    if (s) (*env)->DeleteLocalRef(env, s);
    if (bytes) (*env)->DeleteLocalRef(env, bytes);
    if (JS_IsException(m)) return m;
    JSValue e = JS_NewError(ctx);
    if (JS_IsException(e)) {
        JS_FreeValue(ctx, m);
        return e;
    }
    JS_DefinePropertyValueStr(ctx, e, "message", m, JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE);
    return JS_Throw(ctx, e);
}

/** JS_EXCEPTION after a failed conversion: a pending Java exception moves into JS; otherwise a JS one is pending. */
static JSValue failed(JSContext *ctx, JNIEnv *env) {
    return (*env)->ExceptionCheck(env) ? rethrow(ctx, env) : JS_EXCEPTION;
}

/** A Java string as a JS string. JS_EXCEPTION on failure, with no Java exception pending. */
static JSValue js_string(JSContext *ctx, JNIEnv *env, jstring s) {
    jbyteArray bytes = (*env)->CallObjectMethod(env, s, get_bytes_method, utf8);
    if (!bytes) return failed(ctx, env);
    JSValue v = js_bytes(ctx, env, bytes, 0);
    (*env)->DeleteLocalRef(env, bytes);
    return v;
}

/** UTF-8 text as a Java string. NULL, with a Java exception pending, on failure. */
static jstring java_text(JNIEnv *env, const char *s, size_t n) {
    jbyteArray bytes = (*env)->NewByteArray(env, (jsize) n);
    if (!bytes) return NULL;
    (*env)->SetByteArrayRegion(env, bytes, 0, (jsize) n, (const jbyte *) s);
    jstring out = (*env)->NewObject(env, string_class, new_string_method, bytes, utf8);
    (*env)->DeleteLocalRef(env, bytes);
    return out;
}

/** A JS value as a Java string. NULL on failure, with a Java exception or (when the value won't convert) a JS one pending. */
static jstring java_string(JSContext *ctx, JNIEnv *env, JSValueConst v) {
    size_t n;
    const char *s = JS_ToCStringLen(ctx, &n, v);
    if (!s) return NULL;
    jstring out = java_text(env, s, n);
    JS_FreeCString(ctx, s);
    return out;
}

/** A host result as a JS value. JS_EXCEPTION on failure, with no Java exception pending. */
static JSValue js_value(JSContext *ctx, JNIEnv *env, jobject o, int nested) {
    if (!o) return JS_UNDEFINED;
    if ((*env)->IsInstanceOf(env, o, string_class)) return js_string(ctx, env, o);
    if ((*env)->IsInstanceOf(env, o, bytes_class)) return js_bytes(ctx, env, o, nested);
    if ((*env)->IsInstanceOf(env, o, objects_class)) {
        JSValue a = JS_NewArray(ctx);
        jsize n = (*env)->GetArrayLength(env, o);
        for (jsize i = 0; i < n && !JS_IsException(a); i++) {
            jobject e = (*env)->GetObjectArrayElement(env, o, i);
            JSValue v = js_value(ctx, env, e, 1);
            (*env)->DeleteLocalRef(env, e);
            if (JS_IsException(v) || JS_SetPropertyUint32(ctx, a, i, v) < 0) {
                JS_FreeValue(ctx, a);
                a = JS_EXCEPTION;
            }
        }
        return a;
    }
    return JS_UNDEFINED;
}

/** js_host's work, inside the local frame js_host pops: its early returns leak no local reference. */
static JSValue host_call(JSContext *ctx, JNIEnv *env, jobject self, int argc, JSValueConst *argv) {
    jstring op = java_string(ctx, env, argv[0]);
    if (!op) return failed(ctx, env);
    jstring arg = NULL;
    if (argc > 1 && !JS_IsUndefined(argv[1]) && !(arg = java_string(ctx, env, argv[1]))) return failed(ctx, env);
    jobjectArray buffers = NULL;
    if (argc > 2 && JS_IsArray(ctx, argv[2])) {
        uint32_t n = 0;
        JSValue length = JS_GetPropertyStr(ctx, argv[2], "length");
        int bad = JS_ToUint32(ctx, &n, length);
        JS_FreeValue(ctx, length);
        if (bad) return JS_EXCEPTION;
        if (!(buffers = (*env)->NewObjectArray(env, (jsize) n, buffer_class, NULL))) return failed(ctx, env);
        for (uint32_t i = 0; i < n; i++) {
            JSValue ab = JS_GetPropertyUint32(ctx, argv[2], i);
            size_t size;
            uint8_t *p = JS_GetArrayBuffer(ctx, &size, ab); // owned by ab's array, which argv keeps alive
            JS_FreeValue(ctx, ab);
            if (!p) return JS_EXCEPTION;
            jobject bb = (*env)->NewDirectByteBuffer(env, p, (jlong) size);
            if (!bb) return failed(ctx, env);
            (*env)->SetObjectArrayElement(env, buffers, (jsize) i, bb);
            (*env)->DeleteLocalRef(env, bb);
        }
    }
    jobject r = (*env)->CallObjectMethod(env, self, host_method, op, arg, buffers);
    if ((*env)->ExceptionCheck(env)) return rethrow(ctx, env);
    return js_value(ctx, env, r, 0);
}

static JSValue js_host(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    Bridge *b = JS_GetContextOpaque(ctx);
    JNIEnv *env = b->env;
    if ((*env)->PushLocalFrame(env, 16) < 0) {
        (*env)->ExceptionClear(env);
        return JS_ThrowOutOfMemory(ctx);
    }
    JSValue v = host_call(ctx, env, b->self, argc, argv);
    (*env)->PopLocalFrame(env, NULL);
    return v;
}

/** Throws `e` (consumed) into Java as a RuntimeException carrying its name, message and stack. */
static void throw_java(JNIEnv *env, JSContext *ctx, JSValue e) {
    JSValue stack = JS_GetPropertyStr(ctx, e, "stack");
    size_t mn = 0, sn = 0;
    const char *m = JS_ToCStringLen(ctx, &mn, e);
    const char *s = JS_IsUndefined(stack) || JS_IsException(stack) ? NULL : JS_ToCStringLen(ctx, &sn, stack);
    JS_FreeValue(ctx, JS_GetException(ctx)); // from a value that wouldn't convert
    char *text = malloc(mn + sn + 2);
    jstring message = NULL;
    if (text) {
        size_t n = 0;
        if (m) memcpy(text, m, mn), n = mn;
        text[n++] = '\n';
        if (s) memcpy(text + n, s, sn), n += sn;
        message = java_text(env, text, n);
        free(text);
    }
    if (message) {
        jthrowable t = (*env)->NewObject(env, runtime_class, new_runtime_method, message);
        if (t) (*env)->Throw(env, t);
        (*env)->DeleteLocalRef(env, t);
        (*env)->DeleteLocalRef(env, message);
    } else if (!(*env)->ExceptionCheck(env)) {
        (*env)->ThrowNew(env, runtime_class, "JavaScript error (out of memory)");
    }
    if (m) JS_FreeCString(ctx, m);
    if (s) JS_FreeCString(ctx, s);
    JS_FreeValue(ctx, stack);
    JS_FreeValue(ctx, e);
}

/** Runs every pending promise job; a job's uncaught exception is dropped (the glue settles every call itself). */
static void drain(Bridge *b) {
    JSContext *c;
    int r;
    while ((r = JS_ExecutePendingJob(b->rt, &c)) != 0)
        if (r < 0) JS_FreeValue(c, JS_GetException(c));
}

/**
 * Ends a call into JS whose result is `r` (consumed): drains the job queue, then throws r's exception into Java or
 * returns r as a Java string when it is one (else NULL). The drain comes first: its jobs can call the host, and no JNI
 * call may run with a Java exception pending.
 */
static jstring finish(JNIEnv *env, Bridge *b, JSValue r) {
    JSContext *ctx = b->ctx;
    int threw = JS_IsException(r);
    JSValue e = threw ? JS_GetException(ctx) : JS_UNDEFINED;
    drain(b);
    jstring out = NULL;
    if (!threw && JS_IsString(r) && !(out = java_string(ctx, env, r)) && !(*env)->ExceptionCheck(env)) {
        threw = 1;
        e = JS_GetException(ctx);
    }
    JS_FreeValue(ctx, r);
    if (threw) throw_java(env, ctx, e);
    return out;
}

static Bridge *enter(JNIEnv *env, jlong ptr) {
    Bridge *b = (Bridge *) (intptr_t) ptr;
    b->env = env;
    JS_UpdateStackTop(b->rt); // the stack limit counts from here
    return b;
}

JNIEXPORT jlong JNICALL Java_dev_tilawa_QuickJs_create(JNIEnv *env, jobject self) {
    Bridge *b = calloc(1, sizeof(Bridge));
    b->rt = JS_NewRuntime();
    b->ctx = JS_NewContext(b->rt);
    b->self = (*env)->NewGlobalRef(env, self);
    JS_SetContextOpaque(b->ctx, b);
    JSValue global = JS_GetGlobalObject(b->ctx);
    JS_SetPropertyStr(b->ctx, global, "__host", JS_NewCFunction(b->ctx, js_host, "__host", 3));
    JS_SetPropertyStr(b->ctx, global, "__fbank", JS_NewCFunction(b->ctx, js_fbank, "__fbank", 3));
    JS_FreeValue(b->ctx, global);
    return (jlong) (intptr_t) b;
}

JNIEXPORT void JNICALL Java_dev_tilawa_QuickJs_eval(JNIEnv *env, jobject self, jlong ptr, jbyteArray code, jstring name) {
    Bridge *b = enter(env, ptr);
    JSContext *ctx = b->ctx;
    jsize n = (*env)->GetArrayLength(env, code);
    char *src = malloc((size_t) n + 1); // JS_Eval wants a terminating NUL
    JSValue file = js_string(ctx, env, name);
    const char *f = JS_IsException(file) ? NULL : JS_ToCString(ctx, file);
    JSValue r = JS_EXCEPTION;
    if (!src) JS_ThrowOutOfMemory(ctx);
    else if (f) {
        (*env)->GetByteArrayRegion(env, code, 0, n, (jbyte *) src);
        src[n] = 0;
        r = JS_Eval(ctx, src, (size_t) n, f, JS_EVAL_TYPE_GLOBAL);
        if (!JS_IsException(r)) JS_FreeValue(ctx, r), r = JS_UNDEFINED; // eval returns nothing to Kotlin
    }
    free(src);
    if (f) JS_FreeCString(ctx, f);
    JS_FreeValue(ctx, file);
    finish(env, b, r);
}

JNIEXPORT jstring JNICALL Java_dev_tilawa_QuickJs_call(JNIEnv *env, jobject self, jlong ptr, jstring fn, jstring arg, jfloatArray pcm) {
    Bridge *b = enter(env, ptr);
    JSContext *ctx = b->ctx;
    JSValue name = js_string(ctx, env, fn);
    const char *f = JS_IsException(name) ? NULL : JS_ToCString(ctx, name);
    JSValue argv[2] = {js_string(ctx, env, arg), pcm ? js_floats(ctx, env, pcm) : JS_UNDEFINED};
    JSValue r = JS_EXCEPTION;
    if (f && !JS_IsException(argv[0]) && !JS_IsException(argv[1])) {
        JSValue global = JS_GetGlobalObject(ctx);
        JSValue fun = JS_GetPropertyStr(ctx, global, f);
        r = JS_Call(ctx, fun, global, 2, argv);
        JS_FreeValue(ctx, fun);
        JS_FreeValue(ctx, global);
    }
    if (f) JS_FreeCString(ctx, f);
    JS_FreeValue(ctx, name);
    JS_FreeValue(ctx, argv[0]);
    JS_FreeValue(ctx, argv[1]);
    return finish(env, b, r);
}

JNIEXPORT void JNICALL Java_dev_tilawa_QuickJs_free(JNIEnv *env, jobject self, jlong ptr) {
    Bridge *b = enter(env, ptr);
    JS_FreeContext(b->ctx);
    JS_FreeRuntime(b->rt);
    (*env)->DeleteGlobalRef(env, b->self);
    free(b);
}
