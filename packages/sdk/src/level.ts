/**
 * Level of the waveform per `size` samples, in dB relative to full scale (RMS, at least -100). The fbank energies can't
 * give it: their pre-emphasis makes a held `u` fall about twice as far, in dB, as it does in the audio.
 */
export class LevelMeter {
  private sum = 0;
  private n = 0;
  constructor(private readonly size: number) {}

  /** The levels of the frames these samples complete. */
  push(samples: Float32Array): number[] {
    const out: number[] = [];
    for (let i = 0; i < samples.length; i++) {
      this.sum += samples[i] * samples[i];
      if (++this.n < this.size) continue;
      out.push(10 * Math.log10(this.sum / this.size + 1e-10));
      this.sum = this.n = 0;
    }
    return out;
  }
}
