import AVFoundation
import SwiftUI
import Tilawa

@main
struct TilawaExampleApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}

/// Loads the engine once, runs one session at a time and keeps what the screen shows.
@MainActor
final class Reciter: ObservableObject {
    @Published var status = "Starting…"
    @Published var ready = false
    @Published var running = false
    @Published var position: PositionEvent?
    @Published var ayahs: [String] = []
    /// Shown mistakes by id: confirmed, or an omission still owed (`due`).
    @Published var mistakes: [String: CheckerEvent] = [:]

    private var tilawa: Tilawa?
    private var session: TilawaSession?
    private var mic: Microphone?
    /// The Uthmani words of each ayah, "surah:ayah", from the reference the SDK downloaded.
    private(set) var words: [String: [String]] = [:]

    func load() async {
        let started = Date()
        let options = TilawaOptions(onProgress: { p in
            guard !p.fromCache else { return }
            Task { @MainActor in self.status = "Downloading the \(p.stage) \(Int(p.fraction * 100))%" }
        })
        do {
            status = "Loading the engine…"
            let tilawa = try await Tilawa.create(options)
            self.tilawa = tilawa
            words = await Task.detached { Self.readWords(options.cacheDirectory) }.value
            status = "Ready · \(tilawa.model.tier ?? "") model · create \(String(format: "%.1f", Date().timeIntervalSince(started))) s"
            ready = true
        } catch {
            status = error.localizedDescription
        }
    }

    func listen() async {
        do {
            let session = try await start()
            mic = try await tilawa!.listen(session)
        } catch {
            status = error.localizedDescription
            running = false
        }
    }

    /// Recites the bundled Yā-Sīn clip into a session in real time, 100 ms at a time, as a microphone would.
    func playSample() async {
        do {
            let session = try await start()
            let file = try AVAudioFile(forReading: Bundle.main.url(forResource: "multi_036_001_005", withExtension: "wav")!)
            let frames = AVAudioFrameCount(file.processingFormat.sampleRate / 10)
            while running, file.framePosition < file.length {
                let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frames)!
                try file.read(into: buffer, frameCount: frames)
                session.pushAudio(buffer)
                try await Task.sleep(nanoseconds: 100_000_000)
            }
            _ = try await session.end()
        } catch {
            status = error.localizedDescription
        }
    }

    func stop() async {
        running = false
        if let mic { _ = try? await mic.stop() } else { _ = try? await session?.end() }
        mic = nil
    }

    private func start() async throws -> TilawaSession {
        let session = try await tilawa!.startFreeRecitation()
        self.session = session
        position = nil
        ayahs = []
        mistakes = [:]
        running = true
        Task {
            for try await event in session.events { show(event) }
            if self.session === session { running = false }
        }
        return session
    }

    private func show(_ event: TilawaEvent) {
        switch event {
        case .position(let p) where !p.observed.isEmpty:
            position = p
            if p.state == .locked, let w = p.observed.first?.word, ayahs.last != "\(w.surah):\(w.ayah)" { ayahs.append("\(w.surah):\(w.ayah)") }
        case .checker(let c) where c.state == .confirmed || c.due == true:
            mistakes[c.id] = c
        case .checker(let c) where c.state == .resolved || c.state == .uncertain:
            mistakes[c.id] = nil
        default:
            break
        }
    }

    private nonisolated static func readWords(_ cache: URL) -> [String: [String]] {
        guard let data = try? Data(contentsOf: cache.appendingPathComponent("reference/ref-v6-45.json")),
              let ref = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return [:] }
        var words: [String: [String]] = [:]
        if let ayahs = ref["ayahs"] as? [[String: Any]] {
            for a in ayahs { if let s = a["s"] as? Int, let n = a["a"] as? Int, let w = a["w"] as? [String] { words["\(s):\(n)"] = w } }
        } else if let packed = ref["packedAyahs"] as? [[Any]], let dict = ref["dict"] as? [[Any]] {
            let dictWords = dict.compactMap { $0.first as? String }
            for row in packed {
                guard row.count >= 3, let s = row[0] as? Int, let n = row[1] as? Int, let idxs = row[2] as? [Int] else { continue }
                words["\(s):\(n)"] = idxs.compactMap { $0 >= 0 && $0 < dictWords.count ? dictWords[$0] : nil }
            }
        }
        return words
    }
}

struct ContentView: View {
    @StateObject private var reciter = Reciter()

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Tilawa").font(.largeTitle.bold())
            Text(reciter.status).font(.footnote).foregroundColor(.secondary)
            HStack {
                if reciter.running {
                    Button("Stop") { Task { await reciter.stop() } }.buttonStyle(.borderedProminent)
                } else {
                    Button("Listen") { Task { await reciter.listen() } }.buttonStyle(.borderedProminent)
                    Button("Play sample (Yā-Sīn 1–5)") { Task { await reciter.playSample() } }.buttonStyle(.bordered)
                }
            }
            .disabled(!reciter.ready)

            if let p = reciter.position, let w = p.observed.first?.word {
                Text("\(w.surah):\(w.ayah) · word \(w.word) · \(p.state.rawValue)")
                    .font(.headline.monospacedDigit())
                ayah(w, state: p.state)
                    .font(.system(size: 28))
                    .multilineTextAlignment(.trailing)
                    .frame(maxWidth: .infinity, alignment: .trailing)
                    .environment(\.layoutDirection, .rightToLeft)
            } else if reciter.running {
                Text("Listening… start anywhere in the Quran.").foregroundColor(.secondary)
            }
            if !reciter.ayahs.isEmpty {
                Text("Recited: " + reciter.ayahs.joined(separator: ", ")).font(.footnote.monospacedDigit())
            }

            ForEach(reciter.mistakes.values.sorted { $0.timeMs < $1.timeMs }, id: \.id) { m in
                Label("\(m.errorClass.rawValue.replacingOccurrences(of: "_", with: " ")) at \(m.location.surah):\(m.location.ayah):\(m.location.word)",
                      systemImage: "exclamationmark.triangle.fill")
                    .foregroundColor(.orange)
            }
            Spacer()
        }
        .padding()
        .task { await reciter.load() }
    }

    /// The ayah with the words up to `w` recited and `w` itself marked.
    private func ayah(_ w: WordRef, state: TrackerState) -> Text {
        let words = reciter.words["\(w.surah):\(w.ayah)"] ?? []
        return words.enumerated().reduce(Text("")) { text, item in
            let n = item.offset + 1
            let word = Text(item.element + " ")
            if n == w.word { return text + word.bold().foregroundColor(state == .locked ? .green : .orange) }
            return text + word.foregroundColor(n < w.word ? .primary : .secondary.opacity(0.5))
        }
    }
}
