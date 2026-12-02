import { createHash } from "node:crypto";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createRecorder, encodeReport, sendReport, validateReport } from "../../src/report/index.js";
import { sha256Hex } from "../../src/report/crypto.js";
import { CONSENT, FakeSession } from "./fake-session.js";

// Hermes on React Native has no `globalThis.crypto`, and its `Blob` refuses binary data.
afterEach(() => void vi.unstubAllGlobals());
const nodeSha = (b: Uint8Array) => createHash("sha256").update(b).digest("hex");

async function makeReport() {
  const s = new FakeSession();
  const rec = createRecorder(s, { source: "test", consent: CONSENT });
  s.pushMs(8000);
  return rec.report({ kind: "other", atMs: 2000 });
}

describe("@tilawa/core/report on React Native", () => {
  it("hashes without WebCrypto, matching SHA-256 across padding boundaries", async () => {
    vi.stubGlobal("crypto", undefined);
    for (const n of [0, 3, 55, 56, 63, 64, 65, 1000, 70_001]) {
      const b = Uint8Array.from({ length: n }, (_, i) => (i * 31 + 7) & 255);
      expect(await sha256Hex(b)).toBe(nodeSha(b));
    }
  });

  it("builds and validates a report without WebCrypto", async () => {
    vi.stubGlobal("crypto", undefined);
    const report = await makeReport();
    const { json, wav } = encodeReport(report);
    expect(report.audio.sha256).toBe(nodeSha(wav));
    expect(report.reportId).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    expect((await validateReport(json, wav)).ok).toBe(true);
  });

  it("sends a report where Blob refuses binary data", async () => {
    const report = await makeReport();
    const reply = new Response(JSON.stringify({ reportId: report.reportId }), { status: 201 });
    let sent: RequestInit | undefined;
    vi.stubGlobal(
      "Blob",
      class {
        constructor() {
          throw new Error("Creating blobs from 'ArrayBuffer' and 'ArrayBufferView' are not supported");
        }
      },
    );
    const receipt = await sendReport(report, { endpoint: "https://example.test/reports", fetch: (async (_u: string, init: RequestInit) => ((sent = init), reply)) as never });
    vi.unstubAllGlobals();
    expect(receipt.status).toBe(201);
    expect(sent!.body).toBeInstanceOf(Uint8Array);
    const form = await new Response(sent!.body, { headers: sent!.headers }).formData();
    const audio = new Uint8Array(await (form.get("audio") as File).arrayBuffer());
    const { json, wav } = encodeReport(report);
    expect(await (form.get("report") as File).text()).toBe(json);
    expect(nodeSha(audio)).toBe(nodeSha(wav));
  });
});
