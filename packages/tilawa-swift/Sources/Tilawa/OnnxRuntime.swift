import COnnxRuntime
import Foundation

/// ONNX Runtime through its C API: the four things the engine needs (open, run, close, the element types).
private let api = TilawaOrtApi()!.pointee

private func check(_ status: OpaquePointer?) throws {
    guard let status else { return }
    let message = String(cString: api.GetErrorMessage(status)!)
    api.ReleaseStatus(status)
    throw TilawaError(name: "OrtError", message: message)
}

/// One per process, as ONNX Runtime wants.
private let env: OpaquePointer = {
    var env: OpaquePointer?
    try! check(api.CreateEnv(ORT_LOGGING_LEVEL_WARNING, "tilawa", &env))
    return env!
}()

private let cpu: OpaquePointer = {
    var info: OpaquePointer?
    try! check(api.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &info))
    return info!
}()

/// Stands in for an empty buffer's missing address.
private let empty = UnsafeMutableRawPointer.allocate(byteCount: 8, alignment: 8)

/// ONNX's element type names (as the engine and onnxruntime-web write them) and their sizes in bytes.
let elementTypes: [String: (type: ONNXTensorElementDataType, size: Int)] = [
    "float32": (ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 4),
    "float16": (ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, 2),
    "float64": (ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE, 8),
    "int8": (ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, 1),
    "uint8": (ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1),
    "int16": (ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16, 2),
    "uint16": (ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, 2),
    "int32": (ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, 4),
    "uint32": (ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32, 4),
    "int64": (ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 8),
    "uint64": (ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64, 8),
    "bool": (ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, 1),
]

/// A tensor crossing to or from the model. `bytes` holds its elements, little-endian.
struct Tensor {
    var name: String
    var type: String
    var dims: [Int64]
    var bytes: UnsafeRawBufferPointer
}

/// An open ONNX Runtime session. Thread-safe for `run`, as ONNX Runtime's sessions are.
final class OrtModel {
    private let session: OpaquePointer
    /// Every output the model has, so `run` returns them all (a later model's extra heads included).
    private let outputNames: [UnsafeMutablePointer<CChar>?]

    init(path: String, threads: Int) throws {
        var options: OpaquePointer?
        try check(api.CreateSessionOptions(&options))
        defer { api.ReleaseSessionOptions(options) }
        try check(api.SetIntraOpNumThreads(options, Int32(threads)))
        try check(api.SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL))
        var session: OpaquePointer?
        try check(api.CreateSession(env, path, options, &session))
        self.session = session!

        var allocator: UnsafeMutablePointer<OrtAllocator>?
        try check(api.GetAllocatorWithDefaultOptions(&allocator))
        var count = 0
        try check(api.SessionGetOutputCount(session, &count))
        outputNames = try (0..<count).map { i in
            var name: UnsafeMutablePointer<CChar>?
            try check(api.SessionGetOutputName(session, i, allocator, &name))
            defer { _ = api.AllocatorFree(allocator, name) }
            return strdup(name!)
        }
    }

    deinit {
        outputNames.forEach { free($0) }
        api.ReleaseSession(session)
    }

    /// One inference. `output` sees each output while its bytes are valid, then they're freed.
    func run(_ feeds: [Tensor], output: (Tensor) throws -> Void) throws {
        var inputs: [OpaquePointer?] = []
        let names = feeds.map { strdup($0.name) }
        defer {
            inputs.forEach { api.ReleaseValue($0) }
            names.forEach { free($0) }
        }
        for feed in feeds {
            guard let type = elementTypes[feed.type] else { throw TilawaError(name: "OrtError", message: "Unsupported input type \(feed.type) for \(feed.name)") }
            var value: OpaquePointer?
            // ONNX Runtime reads the input in place: the caller keeps `bytes` alive for the call.
            try feed.dims.withUnsafeBufferPointer { dims in
                let data = UnsafeMutableRawPointer(mutating: feed.bytes.baseAddress) ?? empty
                try check(api.CreateTensorWithDataAsOrtValue(cpu, data, feed.bytes.count, dims.baseAddress, dims.count, type.type, &value))
            }
            inputs.append(value)
        }

        var outputs = [OpaquePointer?](repeating: nil, count: outputNames.count)
        defer { outputs.forEach { api.ReleaseValue($0) } }
        let inputNames = names.map { UnsafePointer($0) }
        let outNames = outputNames.map { UnsafePointer($0) }
        try check(api.Run(session, nil, inputNames, inputs, inputs.count, outNames, outNames.count, &outputs))

        for (i, value) in outputs.enumerated() {
            var info: OpaquePointer?
            try check(api.GetTensorTypeAndShape(value, &info))
            defer { api.ReleaseTensorTypeAndShapeInfo(info) }
            var type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED
            var rank = 0
            var count = 0
            try check(api.GetTensorElementType(info, &type))
            try check(api.GetDimensionsCount(info, &rank))
            var dims = [Int64](repeating: 0, count: rank)
            try check(api.GetDimensions(info, &dims, rank))
            try check(api.GetTensorShapeElementCount(info, &count))
            guard let (name, element) = elementTypes.first(where: { $0.value.type == type }) else {
                throw TilawaError(name: "OrtError", message: "Unsupported output type \(type.rawValue) for \(String(cString: outputNames[i]!))")
            }
            var data: UnsafeMutableRawPointer?
            try check(api.GetTensorMutableData(value, &data))
            try output(Tensor(name: String(cString: outputNames[i]!), type: name, dims: dims,
                              bytes: UnsafeRawBufferPointer(start: data, count: count * element.size)))
        }
    }
}
