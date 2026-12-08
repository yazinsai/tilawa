// Runs a bench-embedded.mjs harness file in a JSContext, the JavaScriptCore API an iOS or macOS app embeds.
//   swiftc -O bench-embedded-jscontext.swift -o jscontext && ./jscontext <file.js>
import Foundation
import JavaScriptCore

let ctx = JSContext()!
let c = ctx.jsGlobalContextRef!
ctx.exceptionHandler = { _, e in print("ERROR", e!.toString()!) }
let t0 = DispatchTime.now().uptimeNanoseconds
let now: @convention(block) () -> Double = { Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6 }
let printLine: @convention(block) (String) -> Void = { print($0) }
let readText: @convention(block) (String) -> String = { try! String(contentsOfFile: $0, encoding: .utf8) }
let readBinary: @convention(block) (String) -> JSValue = { path in
  let data = try! Data(contentsOf: URL(fileURLWithPath: path))
  let p = UnsafeMutableRawPointer.allocate(byteCount: max(data.count, 1), alignment: 16)
  data.copyBytes(to: p.assumingMemoryBound(to: UInt8.self), count: data.count)
  return JSValue(jsValueRef: JSObjectMakeArrayBufferWithBytesNoCopy(c, p, data.count, { p, _ in p?.deallocate() }, nil, nil), in: ctx)
}
ctx.setObject(now, forKeyedSubscript: "now" as NSString)
ctx.setObject(printLine, forKeyedSubscript: "print" as NSString)
ctx.setObject(readText, forKeyedSubscript: "readText" as NSString)
ctx.setObject(readBinary, forKeyedSubscript: "readBinary" as NSString)
// The harness's promises settle as the outermost call returns: JavaScriptCore drains its job queue then.
ctx.evaluateScript(try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8), withSourceURL: URL(fileURLWithPath: CommandLine.arguments[1]))
