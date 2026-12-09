import { encodeReport } from "./artifact.js";
import type { TilawaReport } from "./types.js";
import { validateReport } from "./validate.js";
import { ConsentError } from "./recorder.js";
import { uuid } from "../util.js";

export interface ReportReceipt {
  reportId: string;
  /** ISO time the server stored it; null when a duplicate reply carried no receipt. */
  receivedAt: string | null;
  /** Shown to the contributor once, for `DELETE …/reports/:id` with `X-Delete-Token`. Null when not returned. */
  deleteToken: string | null;
  /** The server already had this `reportId` (HTTP 200 for a byte-identical repeated upload). */
  duplicate: boolean;
  status: number;
}

/** Where `sendReport` sends without an `endpoint`: the Tilawa team's private report collection (docs/reporting.md). */
export const TILAWA_REPORTS_ENDPOINT = "https://tilawa.dev/help/api/v2/reports";

export interface SendReportOptions {
  /** Your own collection endpoint. Leave the key out for `TILAWA_REPORTS_ENDPOINT`, the Tilawa team's; an empty or `undefined` value throws. */
  endpoint?: string;
  fetch?: typeof globalThis.fetch;
  /** Extra headers, e.g. a scoped per-app ingestion key. Never baked into the SDK. Needs `endpoint`. */
  headers?: Record<string, string>;
  signal?: AbortSignal;
  /** Retries after the first attempt, on network errors, 429 and 5xx. Default 3. */
  retries?: number;
  /** First backoff in ms, doubled per retry. Default 500. */
  backoffMs?: number;
}

export class ReportSendError extends Error {
  constructor(message: string, readonly status: number | null, readonly body?: string, options?: { cause?: unknown }) {
    super(message);
    this.name = "ReportSendError";
    if (options?.cause !== undefined) (this as { cause?: unknown }).cause = options.cause;
  }
}

/**
 * POSTs multipart `report` (report.json) + `audio` (audio.wav) to `endpoint` (default: the Tilawa team's). Idempotent on `reportId`, so
 * retries are safe and a 200 duplicate reply counts as success (409 does not). This is the only network I/O in @tilawa/core/report.
 */
export async function sendReport(report: TilawaReport, options: SendReportOptions = {}): Promise<ReportReceipt> {
  // The default applies only when no endpoint is named at all: an app's endpoint that came out empty (an unset
  // environment variable) must fail, not send its audio and headers to the Tilawa team.
  const own = "endpoint" in options;
  const endpoint = own ? options.endpoint : TILAWA_REPORTS_ENDPOINT;
  if (typeof endpoint !== "string" || !endpoint) throw new TypeError("sendReport: options.endpoint must be a URL");
  if (!own && options.headers && Object.keys(options.headers).length)
    throw new TypeError("sendReport: options.headers go only to an endpoint you name; pass options.endpoint (TILAWA_REPORTS_ENDPOINT to send them to the Tilawa team)");
  if (report?.consent?.send !== true) throw new ConsentError();
  const { json, wav } = encodeReport(report);
  const valid = await validateReport(json, wav);
  if (!valid.ok) throw new ReportSendError(`Refusing to send an invalid report: ${valid.errors.join("; ")}`, null);
  const doFetch = options.fetch ?? globalThis.fetch;
  if (typeof doFetch !== "function") throw new TypeError("sendReport needs fetch (pass options.fetch)");
  const retries = Math.max(0, Math.floor(options.retries ?? 3));
  const backoff = Math.max(0, options.backoffMs ?? 500);
  const boundary = `tilawa-${uuid()}`;
  const body = multipart(boundary, [
    { name: "report", filename: "report.json", type: "application/json", bytes: new TextEncoder().encode(json) },
    { name: "audio", filename: "audio.wav", type: "audio/wav", bytes: wav },
  ]);

  let last: ReportSendError | null = null;
  for (let attempt = 0; attempt <= retries; attempt++) {
    if (attempt > 0) await sleep(backoff * 2 ** (attempt - 1), options.signal);
    options.signal?.throwIfAborted?.();
    let res: Response;
    try {
      res = await doFetch(endpoint, {
        method: "POST",
        body,
        headers: { ...(options.headers ?? {}), "content-type": `multipart/form-data; boundary=${boundary}` },
        signal: options.signal,
      });
    } catch (e) {
      if (isAbort(e, options.signal)) throw e;
      last = new ReportSendError(`Network error sending report: ${(e as Error)?.message ?? e}`, null, undefined, { cause: e });
      continue;
    }
    const text = await res.text().catch(() => "");
    // 201 new, 200 an identical retry. 409 means a different payload or a deleted id under this reportId: an error.
    if (res.ok) return receiptOf(report.reportId, res.status, text);
    last = new ReportSendError(`Report upload failed with HTTP ${res.status}`, res.status, text);
    if (res.status !== 429 && res.status < 500) throw last;
  }
  throw last ?? new ReportSendError("Report upload failed", null);
}

/** The multipart body as bytes, not `FormData` with `Blob` parts: React Native's `Blob` refuses binary data, and every fetch sends a `Uint8Array`. */
function multipart(boundary: string, parts: { name: string; filename: string; type: string; bytes: Uint8Array }[]): Uint8Array<ArrayBuffer> {
  const enc = new TextEncoder();
  const chunks = parts.flatMap((p) => [
    enc.encode(`--${boundary}\r\nContent-Disposition: form-data; name="${p.name}"; filename="${p.filename}"\r\nContent-Type: ${p.type}\r\n\r\n`),
    p.bytes,
    enc.encode("\r\n"),
  ]);
  chunks.push(enc.encode(`--${boundary}--\r\n`));
  const out = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0));
  let o = 0;
  for (const c of chunks) out.set(c, o), (o += c.length);
  return out;
}

function receiptOf(reportId: string, status: number, text: string): ReportReceipt {
  let body: Record<string, unknown> = {};
  try {
    const parsed = JSON.parse(text);
    if (parsed && typeof parsed === "object") body = parsed;
  } catch {
    /* duplicates may carry no body */
  }
  if (typeof body.reportId === "string" && body.reportId !== reportId)
    throw new ReportSendError(`The server acknowledged report ${body.reportId}, not ${reportId}`, status, text);
  return {
    reportId,
    receivedAt: typeof body.receivedAt === "string" ? body.receivedAt : null,
    deleteToken: typeof body.deleteToken === "string" ? body.deleteToken : null,
    duplicate: status === 200 || body.duplicate === true,
    status,
  };
}

function isAbort(e: unknown, signal?: AbortSignal) {
  return signal?.aborted === true || (e as { name?: string })?.name === "AbortError";
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
    const t = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(t);
      reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}
