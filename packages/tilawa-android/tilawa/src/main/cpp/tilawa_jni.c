// The JNI shim between dev.tilawa.QuickJs and one QuickJS runtime. Every function runs on the engine thread.
//
// Kotlin -> JS: eval(code) and call(fn, arg, pcm): globalThis[fn](arg, ArrayBuffer of pcm floats | undefined), then the
// job queue is drained (QuickJS runs promise jobs only when asked). JS -> Kotlin: the global __host(op, arg, buffers?),
// which calls QuickJs.host(op, arg, ByteBuffer[]). The buffers are direct views of the ArrayBuffers' memory, valid only
// during that call. host() returns null (undefined), a String, a byte[] (UTF-8 text, decoded to a string) or an Object[]
// whose Strings become strings and byte[]s ArrayBuffers.
#include <jni.h>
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

static jclass string_class, bytes_class, objects_class, buffer_class;
static jmethodID host_method, to_string_method;

JNIEXPORT jint JNI_OnLoad(JavaVM *vm, void *reserved) {
    JNIEnv *env;
    if ((*vm)->GetEnv(vm, (void **) &env, JNI_VERSION_1_6) != JNI_OK) return JNI_ERR;
    string_class = (*env)->NewGlobalRef(env, (*env)->FindClass(env, "java/lang/String"));
    bytes_class = (*env)->NewGlobalRef(env, (*env)->FindClass(env, "[B"));
    objects_class = (*env)->NewGlobalRef(env, (*env)->FindClass(env, "[Ljava/lang/Object;"));
    buffer_class = (*env)->NewGlobalRef(env, (*env)->FindClass(env, "java/nio/ByteBuffer"));
    jclass quickjs = (*env)->FindClass(env, "dev/tilawa/QuickJs");
    host_method = (*env)->GetMethodID(env, quickjs, "host", "(Ljava/lang/String;Ljava/lang/String;[Ljava/nio/ByteBuffer;)Ljava/lang/Object;");
    to_string_method = (*env)->GetMethodID(env, (*env)->FindClass(env, "java/lang/Object"), "toString", "()Ljava/lang/String;");
    return host_method ? JNI_VERSION_1_6 : JNI_ERR;
}

/** A JS value as a Java string. CESU-8 is JNI's modified UTF-8 for characters outside the BMP. */
static jstring java_string(JSContext *ctx, JNIEnv *env, JSValueConst v) {
    const char *s = JS_ToCStringLen2(ctx, NULL, v, 1);
    if (!s) return NULL;
    jstring out = (*env)->NewStringUTF(env, s);
    JS_FreeCString(ctx, s);
    return out;
}

static JSValue js_value(JSContext *ctx, JNIEnv *env, jobject o, int nested) {
    if (!o) return JS_UNDEFINED;
    if ((*env)->IsInstanceOf(env, o, string_class)) {
        const char *s = (*env)->GetStringUTFChars(env, o, NULL);
        JSValue v = JS_NewStringLen(ctx, s, (*env)->GetStringUTFLength(env, o));
        (*env)->ReleaseStringUTFChars(env, o, s);
        return v;
    }
    if ((*env)->IsInstanceOf(env, o, bytes_class)) {
        jsize n = (*env)->GetArrayLength(env, o);
        void *p = (*env)->GetPrimitiveArrayCritical(env, o, NULL);
        JSValue v = nested ? JS_NewArrayBufferCopy(ctx, p, n) : JS_NewStringLen(ctx, p, n);
        (*env)->ReleasePrimitiveArrayCritical(env, o, p, JNI_ABORT);
        return v;
    }
    if ((*env)->IsInstanceOf(env, o, objects_class)) {
        JSValue a = JS_NewArray(ctx);
        jsize n = (*env)->GetArrayLength(env, o);
        for (jsize i = 0; i < n; i++) {
            jobject e = (*env)->GetObjectArrayElement(env, o, i);
            JS_SetPropertyUint32(ctx, a, i, js_value(ctx, env, e, 1));
            (*env)->DeleteLocalRef(env, e);
        }
        return a;
    }
    return JS_UNDEFINED;
}

/** Throws the pending Java exception into JS as an Error whose message is the exception's toString(). */
static JSValue rethrow(JSContext *ctx, JNIEnv *env) {
    jthrowable t = (*env)->ExceptionOccurred(env);
    (*env)->ExceptionClear(env);
    jstring s = (*env)->CallObjectMethod(env, t, to_string_method);
    const char *m = s ? (*env)->GetStringUTFChars(env, s, NULL) : "host error";
    JSValue e = JS_NewError(ctx);
    JS_DefinePropertyValueStr(ctx, e, "message", JS_NewString(ctx, m), JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE);
    if (s) (*env)->ReleaseStringUTFChars(env, s, m);
    return JS_Throw(ctx, e);
}

static JSValue js_host(JSContext *ctx, JSValueConst this_val, int argc, JSValueConst *argv) {
    Bridge *b = JS_GetContextOpaque(ctx);
    JNIEnv *env = b->env;
    jstring op = java_string(ctx, env, argv[0]);
    jstring arg = argc > 1 && !JS_IsUndefined(argv[1]) ? java_string(ctx, env, argv[1]) : NULL;
    jobjectArray buffers = NULL;
    if (argc > 2 && JS_IsArray(ctx, argv[2])) {
        uint32_t n = 0;
        JS_ToUint32(ctx, &n, JS_GetPropertyStr(ctx, argv[2], "length"));
        buffers = (*env)->NewObjectArray(env, (jsize) n, buffer_class, NULL);
        for (uint32_t i = 0; i < n; i++) {
            JSValue ab = JS_GetPropertyUint32(ctx, argv[2], i);
            size_t size;
            uint8_t *p = JS_GetArrayBuffer(ctx, &size, ab); // owned by ab's array, which argv keeps alive
            JS_FreeValue(ctx, ab);
            if (!p) return JS_EXCEPTION;
            jobject bb = (*env)->NewDirectByteBuffer(env, p, (jlong) size);
            (*env)->SetObjectArrayElement(env, buffers, (jsize) i, bb);
            (*env)->DeleteLocalRef(env, bb);
        }
    }
    jobject r = (*env)->CallObjectMethod(env, b->self, host_method, op, arg, buffers);
    (*env)->DeleteLocalRef(env, op);
    if (arg) (*env)->DeleteLocalRef(env, arg);
    if (buffers) (*env)->DeleteLocalRef(env, buffers);
    if ((*env)->ExceptionCheck(env)) return rethrow(ctx, env);
    JSValue v = js_value(ctx, env, r, 0);
    if (r) (*env)->DeleteLocalRef(env, r);
    return v;
}

/** The pending JS exception as a Java RuntimeException carrying its name, message and stack. */
static void throw_java(JNIEnv *env, JSContext *ctx) {
    JSValue e = JS_GetException(ctx);
    JSValue stack = JS_GetPropertyStr(ctx, e, "stack");
    const char *m = JS_ToCString(ctx, e);
    const char *s = JS_IsUndefined(stack) ? NULL : JS_ToCString(ctx, stack);
    size_t n = strlen(m ? m : "") + strlen(s ? s : "") + 2;
    char *text = malloc(n);
    snprintf(text, n, "%s\n%s", m ? m : "", s ? s : "");
    (*env)->ThrowNew(env, (*env)->FindClass(env, "java/lang/RuntimeException"), text);
    free(text);
    JS_FreeCString(ctx, m);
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
    JS_FreeValue(b->ctx, global);
    return (jlong) (intptr_t) b;
}

JNIEXPORT void JNICALL Java_dev_tilawa_QuickJs_eval(JNIEnv *env, jobject self, jlong ptr, jbyteArray code, jstring name) {
    Bridge *b = enter(env, ptr);
    jsize n = (*env)->GetArrayLength(env, code);
    char *src = malloc((size_t) n + 1); // JS_Eval wants a terminating NUL
    (*env)->GetByteArrayRegion(env, code, 0, n, (jbyte *) src);
    src[n] = 0;
    const char *file = (*env)->GetStringUTFChars(env, name, NULL);
    JSValue r = JS_Eval(b->ctx, src, (size_t) n, file, JS_EVAL_TYPE_GLOBAL);
    (*env)->ReleaseStringUTFChars(env, name, file);
    free(src);
    if (JS_IsException(r)) throw_java(env, b->ctx);
    JS_FreeValue(b->ctx, r);
    drain(b);
}

JNIEXPORT jstring JNICALL Java_dev_tilawa_QuickJs_call(JNIEnv *env, jobject self, jlong ptr, jstring fn, jstring arg, jfloatArray pcm) {
    Bridge *b = enter(env, ptr);
    JSContext *ctx = b->ctx;
    JSValue global = JS_GetGlobalObject(ctx);
    const char *name = (*env)->GetStringUTFChars(env, fn, NULL);
    JSValue f = JS_GetPropertyStr(ctx, global, name);
    (*env)->ReleaseStringUTFChars(env, fn, name);
    JSValue argv[2] = {js_value(ctx, env, arg, 0), JS_UNDEFINED};
    if (pcm) {
        jsize n = (*env)->GetArrayLength(env, pcm);
        void *p = (*env)->GetPrimitiveArrayCritical(env, pcm, NULL);
        argv[1] = JS_NewArrayBufferCopy(ctx, p, (size_t) n * sizeof(jfloat));
        (*env)->ReleasePrimitiveArrayCritical(env, pcm, p, JNI_ABORT);
    }
    JSValue r = JS_Call(ctx, f, global, 2, argv);
    JS_FreeValue(ctx, argv[0]);
    JS_FreeValue(ctx, argv[1]);
    JS_FreeValue(ctx, f);
    JS_FreeValue(ctx, global);
    jstring out = NULL;
    if (JS_IsException(r)) throw_java(env, ctx);
    else if (JS_IsString(r)) out = java_string(ctx, env, r);
    JS_FreeValue(ctx, r);
    drain(b);
    return out;
}

JNIEXPORT void JNICALL Java_dev_tilawa_QuickJs_free(JNIEnv *env, jobject self, jlong ptr) {
    Bridge *b = enter(env, ptr);
    JS_FreeContext(b->ctx);
    JS_FreeRuntime(b->rt);
    (*env)->DeleteGlobalRef(env, b->self);
    free(b);
}
