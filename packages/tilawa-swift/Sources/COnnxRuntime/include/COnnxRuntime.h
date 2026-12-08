#pragma once
#include <onnxruntime/onnxruntime_c_api.h>

static inline const OrtApi *TilawaOrtApi(void) { return OrtGetApiBase()->GetApi(ORT_API_VERSION); }
