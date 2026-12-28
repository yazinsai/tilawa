# libtilawa: QuickJS (vendored in quickjs/, see the module README) and the JNI shim. Built by the NDK for the AAR, and
# for the build machine (`hostJni` task) so the JVM unit tests run the same engine.
cmake_minimum_required(VERSION 3.22)
project(tilawa C)

set(QJS ${CMAKE_CURRENT_SOURCE_DIR}/quickjs)
file(STRINGS ${QJS}/VERSION QJS_VERSION)
add_library(tilawa SHARED tilawa_jni.c ${QJS}/quickjs.c ${QJS}/libregexp.c ${QJS}/libunicode.c ${QJS}/cutils.c ${QJS}/dtoa.c)
target_compile_definitions(tilawa PRIVATE _GNU_SOURCE CONFIG_VERSION="${QJS_VERSION}")
# -O2 in every build type: a debug build of the app still runs the engine at speed. -fwrapv as QuickJS's Makefile.
target_compile_options(tilawa PRIVATE -O2 -fwrapv -Wno-sign-compare -Wno-unused-parameter)

if(ANDROID)
  target_link_libraries(tilawa m)
  target_link_options(tilawa PRIVATE -Wl,-z,max-page-size=16384) # 16 KB pages (Android 15+)
else()
  # The NDK's jni.h stands alone and JNI's ABI is the same on every JVM, so the build machine needs no JDK headers.
  configure_file(${JNI_H} ${CMAKE_BINARY_DIR}/jni/jni.h COPYONLY)
  target_include_directories(tilawa PRIVATE ${CMAKE_BINARY_DIR}/jni)
  if(UNIX AND NOT APPLE)
    target_link_libraries(tilawa m pthread)
  endif()
endif()
