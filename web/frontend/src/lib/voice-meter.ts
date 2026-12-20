export type VoiceInputState = "waiting" | "hearing" | "silent" | "muted";

/** dB floor where the meter sits at rest; anything above this moves the bars. */
const FLOOR_DB = -58;
const RANGE_DB = 40;
/** Minimum level (in dBFS) that counts as audible input rather than dead silence. */
const VOICE_DB = -52;
/** How long to wait with no audible input before warning the user. */
export const SILENT_AFTER_MS = 4000;
/** How long after the last audible sample before "hearing" settles back to "waiting". */
export const QUIET_AFTER_MS = 1800;
/** Close a live microphone after this long without audible input. */
export const IDLE_STOP_AFTER_MS = 30_000;

/** Maps a microphone RMS dBFS reading to a 0..1 visual meter level. */
export function levelFromDb(db: number): number {
  if (!Number.isFinite(db) || db <= FLOOR_DB) return 0;
  const norm = Math.min(1, (db - FLOOR_DB) / RANGE_DB);
  return Math.pow(norm, 0.75);
}

/**
 * Tracks whether the microphone is actually delivering sound during a listening session.
 * Separates "hearing voice", "waiting", "no sound detected", and "muted" so the page can
 * tell the user right away if their laptop microphone is silent or muted.
 */
export class VoiceMonitor {
  private silenceWarningSince = 0;
  private heard = false;
  private lastAudibleAt = 0;
  private muted = false;
  private active = false;

  start(now: number, muted = false): VoiceInputState {
    this.silenceWarningSince = now;
    this.heard = false;
    this.lastAudibleAt = now;
    this.muted = muted;
    this.active = true;
    return this.state(now);
  }

  stop() {
    this.active = false;
    this.muted = false;
    this.heard = false;
  }

  setMuted(muted: boolean, now: number): VoiceInputState {
    this.muted = muted;
    if (!muted && !this.heard) this.silenceWarningSince = now;
    return this.state(now);
  }

  sample(db: number, now: number): { level: number; state: VoiceInputState } {
    const level = this.muted ? 0 : levelFromDb(db);
    if (!this.muted && Number.isFinite(db) && db > VOICE_DB) {
      this.heard = true;
      this.lastAudibleAt = now;
    }
    return { level, state: this.state(now) };
  }

  state(now: number): VoiceInputState {
    if (!this.active) return "waiting";
    if (this.muted) return "muted";
    if (this.heard) return now - this.lastAudibleAt < QUIET_AFTER_MS ? "hearing" : "waiting";
    return now - this.silenceWarningSince >= SILENT_AFTER_MS ? "silent" : "waiting";
  }

  isIdle(now: number): boolean {
    return this.active && now - this.lastAudibleAt >= IDLE_STOP_AFTER_MS;
  }
}
