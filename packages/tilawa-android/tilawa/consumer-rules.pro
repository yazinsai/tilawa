# libtilawa calls QuickJs.host by name.
-keep class dev.tilawa.QuickJs {
    native <methods>;
    private java.lang.Object host(java.lang.String, java.lang.String, java.nio.ByteBuffer[]);
}
# onnxruntime-android ships no keep rules, and its JNI code looks its classes up by name.
-keep class ai.onnxruntime.** { *; }
