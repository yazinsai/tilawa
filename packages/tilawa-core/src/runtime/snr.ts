/**
 * Local SNR per fbank frame, from the log-mel energies the listener already computes. The noise floor follows the
 * quietest recent energy (it drops at once and rises at most `riseDb` per 10 ms frame), so pauses between words
 * re-anchor it; SNR is the frame's energy above that floor, in dB.
 */
const DB = 10 / Math.LN10;

export class SnrEstimator {
  private floor = Infinity;
  constructor(private readonly riseDb = 0.02, private readonly maxDb = 60) {}

  /** One fbank frame (natural-log mel energies); returns its SNR in dB. */
  push(logMel: Float32Array): number {
    let m = -Infinity;
    for (let i = 0; i < logMel.length; i++) m = Math.max(m, logMel[i]);
    let s = 0;
    for (let i = 0; i < logMel.length; i++) s += Math.exp(logMel[i] - m);
    const db = DB * (m + Math.log(s / logMel.length));
    this.floor = Math.min(db, this.floor + this.riseDb);
    return Math.min(this.maxDb, Math.max(0, db - this.floor));
  }
}
