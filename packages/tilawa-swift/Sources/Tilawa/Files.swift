import CryptoKit
import Foundation

/// A file the engine names by registry data: cached under `key`, downloaded from `url` when missing (ADR 0002, Files).
struct HostFile: Sendable {
    var url: URL
    var key: String
    var bytes: Int64
    var sha256: String
    var threads: Int?
}

/// The model and reference cache: one directory, files under their keys.
struct FileCache: Sendable {
    var root: URL

    /// The file's local path, downloading and verifying it first when it's missing or the wrong size.
    func ensure(_ file: HostFile, progress: (@Sendable (Int64, Int64, Bool) -> Void)?) async throws -> URL {
        let dest = root.appendingPathComponent(file.key)
        if size(dest) == file.bytes {
            progress?(file.bytes, file.bytes, true)
            return dest
        }
        let fm = FileManager.default
        try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
        let tmp = try await download(file.url, into: root) { progress?($0, file.bytes, false) }
        defer { try? fm.removeItem(at: tmp) }
        let got = try sha256(tmp)
        guard size(tmp) == file.bytes, got == file.sha256 else {
            throw TilawaError(name: "ModelIntegrityError",
                              message: "\(file.key): expected \(file.bytes) bytes with sha256 \(file.sha256), got \(size(tmp) ?? 0) bytes with sha256 \(got)")
        }
        _ = try? fm.removeItem(at: dest)
        try fm.moveItem(at: tmp, to: dest)
        pruneOtherVersions(of: file.key)
        return dest
    }

    /// `id@version/...` replaces every other version of `id`.
    private func pruneOtherVersions(of key: String) {
        guard let dir = key.split(separator: "/").first, let at = dir.firstIndex(of: "@") else { return }
        let prefix = dir[...at]
        let siblings = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
        for name in siblings where name.hasPrefix(prefix) && name != dir {
            try? FileManager.default.removeItem(at: root.appendingPathComponent(name))
        }
    }

    private func size(_ url: URL) -> Int64? {
        (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value
    }
}

func sha256(_ url: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hash = SHA256()
    while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty { hash.update(data: chunk) }
    return hash.finalize().map { String(format: "%02x", $0) }.joined()
}

/// Downloads `url` to a temporary file in `dir`, reporting bytes received.
private func download(_ url: URL, into dir: URL, progress: @escaping @Sendable (Int64) -> Void) async throws -> URL {
    let tmp = dir.appendingPathComponent(".download-\(UUID().uuidString)")
    var observation: NSKeyValueObservation?
    defer { observation?.invalidate() }
    return try await withCheckedThrowingContinuation { k in
        let task = URLSession.shared.downloadTask(with: url) { location, response, error in
            if let error { return k.resume(throwing: TilawaError(name: "DownloadError", message: "\(url.absoluteString): \(error.localizedDescription)")) }
            if let status = (response as? HTTPURLResponse)?.statusCode, status != 200 {
                return k.resume(throwing: TilawaError(name: "DownloadError", message: "\(url.absoluteString): HTTP \(status)"))
            }
            // `location` is deleted when this handler returns.
            k.resume(with: Result { try FileManager.default.moveItem(at: location!, to: tmp); return tmp })
        }
        // Bytes, as they arrive. (`task.progress` counts in percent and updates rarely.)
        observation = task.observe(\.countOfBytesReceived) { t, _ in progress(t.countOfBytesReceived) }
        task.resume()
    }
}
