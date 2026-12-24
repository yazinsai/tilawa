import { describe, expect, it } from "vitest";
import { accumulateChannel, channelFromCounts, emptyCounts, spanLogP } from "../../src/engine/noisy-channel.js";

const phones = [..."ءبتثجحخدذرزسشصضطظعغفقكلمنهويaiu"];

describe("listener confusion channel", () => {
  it("prices a counted blur under an uncounted mismatch", () => {
    const c = emptyCounts(phones);
    accumulateChannel(c, "طaيب", "تaيب");
    const ch = channelFromCounts(c);
    const heard = [..."تaيب"];
    expect(spanLogP(heard, [..."طaيب"], ch)).toBeGreaterThan(spanLogP(heard, [..."كaلب"], ch));
  });
});
