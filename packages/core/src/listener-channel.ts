import type { ChannelCounts } from "./noisy-channel.js";

/** Empty channel counts: leaves the legacy noisy-channel omission ranker off for v6. */
export const LISTENER_CHANNEL: ChannelCounts = {
  phones: [],
  sub: [],
  del: [],
  ins: [],
  nWritten: 0,
  cut: 0,
};
