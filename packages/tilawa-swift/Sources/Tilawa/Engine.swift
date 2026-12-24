import Foundation
import JavaScriptCore

/// The engine: `@tilawa/core/embedded` in a JSContext on one thread, with ONNX Runtime, files and telemetry as its host
/// (docs/adr/0002-native-sdks-embed-the-js-engine.md). Every JSValue is touched only on `thread`.
final class Engine: @unchecked Sendable {
    let thread = EngineThread.shared
    private let options: TilawaOptions
    private let files: FileCache
    private var context: JSContext!
    private var models: [Int: OrtModel] = [:]
    private var nextModel = 1
    /// Promises waiting on work off the engine thread, by id, so that work never holds a JSValue.
    private var waiting: [Int: (resolve: JSValue, reject: JSValue)] = [:]
    private var nextWaiting = 0
    /// Seconds spent inside ONNX Runtime, for measurements.
    private(set) var inferenceSeconds = 0.0
    /// `setTimeout` callbacks by id: a report recorder's expiry (JavaScriptCore has no timers of its own).
    private var timers: [Int: JSValue] = [:]
    private var nextTimer = 1

    init(options: TilawaOptions) {
        self.options = options
        files = FileCache(root: options.cacheDirectory)
    }

    /// Evaluates the bundle and calls `Tilawa.create(options, host)`. Resolves with the JS `Tilawa`.
    func create() async throws -> (js: JSValue, model: ModelInfo, capabilities: CapabilityEvent) {
        let opts = try createOptions()
        return try await perform({ [self] ctx in
            let tilawa = ctx.objectForKeyedSubscript("Tilawa")!
            return tilawa.invokeMethod("create", withArguments: [ctx.parse(json: opts), makeHost(ctx)])
        }, { js in
            let model = try JSONDecoder().decode(ModelInfo.self, from: Data(js.forProperty("model").json.utf8))
            guard case .capabilities(let caps) = TilawaEvent(json: js.forProperty("capabilities").json) else {
                throw TilawaError(name: "TilawaError", message: "create resolved without capabilities")
            }
            return (js, model, caps)
        })
    }

    /// Runs `body` on the engine thread and resolves with what it returns, awaiting it when it's a promise.
    func perform<T>(_ body: @escaping (JSContext) throws -> JSValue, _ map: @escaping (JSValue) throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { k in
            thread.async { [self] in
                do {
                    let ctx = try loaded()
                    let value = try body(ctx)
                    try ctx.rethrow()
                    settle(value, ok: { v in k.resume(with: Result { try map(v) }) }, fail: { k.resume(throwing: $0) })
                } catch {
                    k.resume(throwing: error)
                }
            }
        }
    }

    /// Calls `ok` or `fail` (on the engine thread) once `value`, a promise or not, settles.
    func settle(_ value: JSValue, ok: @escaping (JSValue) -> Void, fail: @escaping (TilawaError) -> Void) {
        let ctx = value.context!
        let resolved: @convention(block) (JSValue) -> Void = { ok($0) }
        let rejected: @convention(block) (JSValue) -> Void = { fail(TilawaError(js: $0)) }
        ctx.objectForKeyedSubscript("Promise").invokeMethod("resolve", withArguments: [value])
            .invokeMethod("then", withArguments: [JSValue(object: resolved, in: ctx)!, JSValue(object: rejected, in: ctx)!])
    }

    /// A Float32Array in the context holding a copy of `samples`.
    func float32Array(_ samples: [Float]) -> JSValue {
        let ctx = context!
        let bytes = samples.count * MemoryLayout<Float>.size
        let copy = malloc(max(bytes, 1))!
        samples.withUnsafeBytes { if let base = $0.baseAddress { copy.copyMemory(from: base, byteCount: bytes) } }
        let array = JSObjectMakeTypedArrayWithBytesNoCopy(ctx.jsGlobalContextRef, kJSTypedArrayTypeFloat32Array, copy, bytes,
                                                          { bytes, _ in free(bytes) }, nil, nil)
        return JSValue(jsValueRef: array, in: ctx)
    }

    // MARK: - Setup

    private func loaded() throws -> JSContext {
        if let context { return context }
        guard let url = Bundle.module.url(forResource: "tilawa-embedded", withExtension: "js") else {
            throw TilawaError(name: "TilawaError", message: "tilawa-embedded.js is missing from the Tilawa bundle")
        }
        let ctx = JSContext(virtualMachine: thread.vm)!
        ctx.name = "Tilawa"
        let setTimeout: @convention(block) (JSValue, JSValue) -> Int = { [weak self] fn, ms in self?.timer(fn, ms.toDouble()) ?? 0 }
        let clearTimeout: @convention(block) (JSValue) -> Void = { [weak self] id in self?.timers[Int(id.toInt32())] = nil }
        ctx.setObject(setTimeout, forKeyedSubscript: "setTimeout" as NSString)
        ctx.setObject(clearTimeout, forKeyedSubscript: "clearTimeout" as NSString)
        // JavaScriptCore has no crypto: ids (sessions, installs, reports) come from the system CSPRNG, not Math.random.
        let randomUUID: @convention(block) () -> String = { UUID().uuidString.lowercased() }
        let crypto = JSValue(newObjectIn: ctx)!
        crypto.setValue(randomUUID, forProperty: "randomUUID")
        ctx.setObject(crypto, forKeyedSubscript: "crypto" as NSString)
        ctx.evaluateScript(try String(contentsOf: url, encoding: .utf8), withSourceURL: url)
        try ctx.rethrow()
        context = ctx
        return ctx
    }

    /// Calls `fn` on the engine thread after `ms`, unless `clearTimeout` drops it first.
    private func timer(_ fn: JSValue, _ ms: Double) -> Int {
        let id = nextTimer
        nextTimer += 1
        timers[id] = fn
        DispatchQueue.global().asyncAfter(deadline: .now() + (ms.isFinite ? max(0, ms) : 0) / 1000) { [weak self] in
            self?.thread.async { [weak self] in _ = self?.timers.removeValue(forKey: id)?.call(withArguments: []) }
        }
        return id
    }

    private func createOptions() throws -> String {
        var o: [String: Any] = ["recordEvidence": options.recordEvidence]
        // Tilawa v6 ships the lite tier on all Apple platforms.
        o["tier"] = "lite"
        if let base = options.assetBase { o["assetBase"] = base.absoluteString }
        if let threads = options.threads { o["threads"] = threads }
        if !options.telemetry { o["telemetry"] = false }
        if let dir = options.modelDirectory {
            o["manifest"] = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("manifest.json")))
            let vm = dir.appendingPathComponent("verifier-manifest.json")
            if FileManager.default.fileExists(atPath: vm.path) {
                o["verifierManifest"] = try JSONSerialization.jsonObject(with: Data(contentsOf: vm))
            }
        }
        return String(decoding: try JSONSerialization.data(withJSONObject: o), as: UTF8.self)
    }

    // MARK: - Host (ADR 0002, The host object)

    func makeHost(_ ctx: JSContext) -> JSValue {
        let host = JSValue(newObjectIn: ctx)!
        #if os(iOS)
        let platform = "ios"
        #else
        let platform = "macos"
        #endif
        host.setValue(options.telemetryPlatform ?? platform, forProperty: "platform")
        if let app = Bundle.main.bundleIdentifier { host.setValue(app, forProperty: "app") }

        // Each function reads its arguments here, on the engine thread; only Swift values go to the work off it.
        let loadModel: @convention(block) (JSValue) -> JSValue = { [weak self] file in
            let file = Result { try HostFile(js: file) }
            return self?.promise { engine in
                let file = try file.get()
                let path = try await engine.local(file, stage: "model")
                let model = try OrtModel(path: path.path, threads: file.threads ?? 1)
                return { _ in
                    let handle = engine.nextModel
                    engine.nextModel += 1
                    engine.models[handle] = model
                    return handle
                }
            } ?? JSValue(undefinedIn: JSContext.current())
        }
        let loadText: @convention(block) (JSValue) -> JSValue = { [weak self] file in
            let file = Result { try HostFile(js: file) }
            return self?.promise { engine in
                let text = try String(contentsOf: try await engine.local(try file.get(), stage: "reference"), encoding: .utf8)
                return { _ in text }
            } ?? JSValue(undefinedIn: JSContext.current())
        }
        let run: @convention(block) (JSValue, JSValue) -> JSValue = { [weak self] handle, feeds in
            let ctx = JSContext.current()!
            do {
                guard let self, let model = models[Int(handle.toInt32())] else { throw TilawaError(name: "OrtError", message: "run on a released model") }
                return try self.run(model, feeds: feeds, in: ctx)
            } catch {
                ctx.exception = JSValue(error: error, in: ctx)
                return JSValue(undefinedIn: ctx)
            }
        }
        let release: @convention(block) (JSValue) -> Void = { [weak self] handle in
            self?.models[Int(handle.toInt32())] = nil
        }
        let fetch: @convention(block) (JSValue) -> JSValue = { [weak self] request in
            let request = Result { try URLRequest(js: request) }
            return self?.promise { _ in
                let (data, response) = try await URLSession.shared.data(for: try request.get())
                let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                return { ctx in JSValue(object: ["status": status, "body": String(decoding: data, as: UTF8.self)], in: ctx)! }
            } ?? JSValue(undefinedIn: JSContext.current())
        }
        let storeGet: @convention(block) (String) -> Any = { UserDefaults.standard.string(forKey: $0) ?? NSNull() }
        let storeSet: @convention(block) (String, String) -> Void = { UserDefaults.standard.set($1, forKey: $0) }
        let store = JSValue(newObjectIn: ctx)!
        store.setValue(storeGet, forProperty: "get")
        store.setValue(storeSet, forProperty: "set")

        host.setValue(loadModel, forProperty: "loadModel")
        host.setValue(loadText, forProperty: "loadText")
        host.setValue(run, forProperty: "run")
        host.setValue(release, forProperty: "release")
        host.setValue(fetch, forProperty: "fetch")
        host.setValue(store, forProperty: "store")
        return host
    }

    /// A JS promise for async work off the engine thread. `work` returns a function that makes the result on the
    /// engine thread, so it can touch engine state and the context. The promise's functions stay on the engine thread.
    private func promise(_ work: @escaping @Sendable (Engine) async throws -> (JSContext) -> Any) -> JSValue {
        let id = nextWaiting
        nextWaiting += 1
        let promise = JSValue(newPromiseIn: JSContext.current()) { [self] resolve, reject in waiting[id] = (resolve!, reject!) }!
        Task.detached { [self] in
            let result: Result<(JSContext) -> Any, Error>
            do { result = .success(try await work(self)) } catch { result = .failure(error) }
            thread.async { [self] in
                guard let (resolve, reject) = waiting.removeValue(forKey: id), let ctx = resolve.context else { return }
                switch result {
                case .success(let make): resolve.call(withArguments: [make(ctx)])
                case .failure(let error): reject.call(withArguments: [JSValue(error: error, in: ctx)!])
                }
            }
        }
        return promise
    }

    private func local(_ file: HostFile, stage: String) async throws -> URL {
        // A model from `modelDirectory` is read in place, as Node's `modelDir` does.
        if let dir = options.modelDirectory, stage == "model" {
            return dir.appendingPathComponent(String(file.key.split(separator: "/").last!))
        }
        let progress = options.onProgress
        return try await files.ensure(file) { loaded, total, cached in
            progress?(LoadProgress(stage: stage, loaded: loaded, total: total, fromCache: cached))
        }
    }

    /// One inference: the feeds read in place from their ArrayBuffers, every output copied into a new one.
    private func run(_ model: OrtModel, feeds: JSValue, in ctx: JSContext) throws -> JSValue {
        let g = ctx.jsGlobalContextRef
        let tensors = try (0..<Int(feeds.forProperty("length").toInt32())).map { i -> Tensor in
            let feed = feeds.atIndex(i)!
            let data = feed.forProperty("data")!.jsValueRef
            let bytes = UnsafeRawBufferPointer(start: JSObjectGetArrayBufferBytesPtr(g, data, nil),
                                               count: JSObjectGetArrayBufferByteLength(g, data, nil))
            guard let dims = feed.forProperty("dims").toArray() as? [NSNumber] else { throw TilawaError(name: "OrtError", message: "feed without dims") }
            return Tensor(name: feed.forProperty("name").toString(), type: feed.forProperty("type").toString(),
                          dims: dims.map(\.int64Value), bytes: bytes)
        }
        let out = JSValue(newArrayIn: ctx)!
        let start = Date()
        defer { inferenceSeconds += Date().timeIntervalSince(start) }
        var i = 0
        try model.run(tensors) { t in
            let copy = malloc(max(t.bytes.count, 1))!
            if let base = t.bytes.baseAddress { copy.copyMemory(from: base, byteCount: t.bytes.count) }
            let buffer = JSObjectMakeArrayBufferWithBytesNoCopy(g, copy, t.bytes.count, { bytes, _ in free(bytes) }, nil, nil)
            let tensor = JSValue(newObjectIn: ctx)!
            tensor.setValue(t.name, forProperty: "name")
            tensor.setValue(t.type, forProperty: "type")
            tensor.setValue(t.dims.map { NSNumber(value: $0) }, forProperty: "dims")
            tensor.setValue(JSValue(jsValueRef: buffer, in: ctx), forProperty: "data")
            out.setValue(tensor, at: i)
            i += 1
        }
        return out
    }
}

/// The one thread for every call into JS and every host function (ADR 0002, Threading), shared by every engine, with a
/// run loop so JavaScriptCore's garbage-collection timers fire, and a stack well over the 512 KB a GCD queue gets.
final class EngineThread: @unchecked Sendable {
    static let shared = EngineThread()
    /// Every engine's context lives in this VM, which lives as long as the process: a VM whose last reference goes
    /// away on another thread can be torn down inside its own GC timer here, and that traps.
    let vm: JSVirtualMachine
    private let loop: CFRunLoop

    private init() {
        var loop: CFRunLoop?
        var vm: JSVirtualMachine?
        let ready = DispatchSemaphore(value: 0)
        let thread = Thread {
            loop = CFRunLoopGetCurrent()
            // Made on this thread, so its timers run on this run loop.
            vm = JSVirtualMachine()
            RunLoop.current.add(NSMachPort(), forMode: .default)
            ready.signal()
            RunLoop.current.run()
        }
        thread.name = "dev.tilawa.engine"
        thread.stackSize = 8 << 20
        thread.qualityOfService = .userInitiated
        thread.start()
        ready.wait()
        self.loop = loop!
        self.vm = vm!
    }

    /// Runs `job` on the engine thread, after the jobs before it.
    func async(_ job: @escaping () -> Void) {
        // The thread's own pool never drains: each job gets one, or the JSValues it touches pile up.
        CFRunLoopPerformBlock(loop, CFRunLoopMode.defaultMode.rawValue) { autoreleasepool(invoking: job) }
        CFRunLoopWakeUp(loop)
    }
}

extension HostFile {
    /// Parses the engine's `{ url, key, bytes, sha256, threads? }`.
    init(js: JSValue) throws {
        guard let url = URL(string: js.forProperty("url").toString()), let key = js.forProperty("key").toString(),
              let sha = js.forProperty("sha256").toString(), js.forProperty("bytes").isNumber
        else { throw TilawaError(name: "TilawaError", message: "Bad file from the engine: \(js.json)") }
        let threads = js.forProperty("threads")!
        self.init(url: url, key: key, bytes: js.forProperty("bytes").toNumber().int64Value, sha256: sha,
                  threads: threads.isNumber ? Int(threads.toInt32()) : nil)
    }
}

extension URLRequest {
    /// Parses the engine's `{ url, method, headers, body }` for `fetch`.
    init(js: JSValue) throws {
        let text = js.forProperty("url").toString() ?? ""
        guard let url = URL(string: text) else { throw TilawaError(name: "TypeError", message: "Bad URL for fetch: \(text)") }
        self.init(url: url)
        httpMethod = js.forProperty("method").toString()
        for (k, v) in js.forProperty("headers").toDictionary() ?? [:] { setValue("\(v)", forHTTPHeaderField: "\(k)") }
        if let body = js.forProperty("body"), body.isString { httpBody = Data(body.toString().utf8) }
        timeoutInterval = 10
    }
}

extension JSContext {
    /// Throws the pending JS exception, if any, as a Swift error.
    func rethrow() throws {
        guard let e = exception else { return }
        exception = nil
        throw TilawaError(js: e)
    }

    func parse(json: String) -> JSValue {
        let s = JSStringCreateWithUTF8CString(json)
        defer { JSStringRelease(s) }
        return JSValue(jsValueRef: JSValueMakeFromJSONString(jsGlobalContextRef, s), in: self)
    }
}

extension JSValue {
    var json: String {
        guard let s = JSValueCreateJSONString(context.jsGlobalContextRef, jsValueRef, 0, nil) else { return "null" }
        defer { JSStringRelease(s) }
        return JSStringCopyCFString(nil, s) as String
    }

    /// A copy of a typed array's elements (JavaScriptCore's pointer is to the start of its buffer).
    var typedArrayBytes: Data {
        let g = context.jsGlobalContextRef
        guard let base = JSObjectGetTypedArrayBytesPtr(g, jsValueRef, nil) else { return Data() }
        return Data(bytes: base + JSObjectGetTypedArrayByteOffset(g, jsValueRef, nil), count: JSObjectGetTypedArrayByteLength(g, jsValueRef, nil))
    }

    /// A JS Error with the Swift error's name and message.
    convenience init?(error: Error, in ctx: JSContext) {
        let e = error as? TilawaError ?? TilawaError(name: "Error", message: error.localizedDescription)
        self.init(newErrorFromMessage: e.message, in: ctx)
        setValue(e.name, forProperty: "name")
    }
}
