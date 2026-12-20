import { describe, expect, it } from "vitest";
import { IDLE_STOP_AFTER_MS, levelFromDb, QUIET_AFTER_MS, SILENT_AFTER_MS, VoiceMonitor } from "../src/lib/voice-meter";

describe("levelFromDb", () => {
  it("returns 0 at or below the silence floor", () => {
    expect(levelFromDb(-120)).toBe(0);
    expect(levelFromDb(-58)).toBe(0);
    expect(levelFromDb(Number.NaN)).toBe(0);
  });

  it("rises smoothly for speech levels and clamps at 1", () => {
    const soft = levelFromDb(-48);
    const normal = levelFromDb(-35);
    const loud = levelFromDb(-18);
    expect(soft).toBeGreaterThan(0.2);
    expect(normal).toBeGreaterThan(soft);
    expect(loud).toBe(1);
    expect(levelFromDb(-5)).toBe(1);
  });
});

describe("VoiceMonitor", () => {
  it("stays waiting briefly, then reports silent if no sound arrives", () => {
    const m = new VoiceMonitor();
    expect(m.start(1000)).toBe("waiting");
    expect(m.sample(-120, 2000)).toEqual({ level: 0, state: "waiting" });
    expect(m.state(1000 + SILENT_AFTER_MS - 1)).toBe("waiting");
    expect(m.state(1000 + SILENT_AFTER_MS)).toBe("silent");
  });

  it("switches to hearing as soon as audible voice arrives, then settles to waiting when quiet", () => {
    const m = new VoiceMonitor();
    m.start(0);
    expect(m.state(SILENT_AFTER_MS)).toBe("silent");

    const active = m.sample(-36, SILENT_AFTER_MS + 100);
    expect(active.level).toBeGreaterThan(0.5);
    expect(active.state).toBe("hearing");

    // Once heard, a natural pause returns to waiting rather than warning "no sound".
    expect(m.state(SILENT_AFTER_MS + 100 + QUIET_AFTER_MS)).toBe("waiting");
    expect(m.state(SILENT_AFTER_MS + 20_000)).toBe("waiting");
  });

  it("reports muted immediately and resets the silence timer on unmute", () => {
    const m = new VoiceMonitor();
    expect(m.start(0, true)).toBe("muted");
    expect(m.sample(-25, 500)).toEqual({ level: 0, state: "muted" });

    expect(m.setMuted(false, 5000)).toBe("waiting");
    expect(m.state(5000 + SILENT_AFTER_MS - 1)).toBe("waiting");
    expect(m.state(5000 + SILENT_AFTER_MS)).toBe("silent");
  });

  it("stops counting when a take ends and gives a new take its own quiet period", () => {
    const m = new VoiceMonitor();
    m.start(1000);
    m.sample(-120, 2000);
    expect(m.isIdle(1000 + IDLE_STOP_AFTER_MS - 1)).toBe(false);
    expect(m.isIdle(1000 + IDLE_STOP_AFTER_MS)).toBe(true);

    m.stop();
    expect(m.isIdle(1000 + IDLE_STOP_AFTER_MS)).toBe(false);
    m.start(40_000);
    expect(m.isIdle(40_000)).toBe(false);
    expect(m.isIdle(40_000 + IDLE_STOP_AFTER_MS)).toBe(true);
  });

  it("counts from the latest audible input and keeps counting while muted", () => {
    const m = new VoiceMonitor();
    m.start(0);
    m.sample(-30, 20_000);
    m.setMuted(true, 25_000);
    m.sample(-30, 29_000);
    m.setMuted(false, 31_000);

    expect(m.isIdle(IDLE_STOP_AFTER_MS)).toBe(false);
    expect(m.isIdle(20_000 + IDLE_STOP_AFTER_MS)).toBe(true);
  });
});
