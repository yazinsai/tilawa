/**
 * Top-K competing tracker hypotheses across ambiguous (mutashabihat) phrases. Each global assessment's fitting
 * candidates are matched to the retained hypotheses by overlapping word ranges; a hypothesis that stops being
 * listed for `dropAfter` assessments is dropped. One resolves early once it has led every retained competitor for
 * `resolveAfter` assessments in a row, its lead never shrinking, at least `minLeadShare` of the commit margin, while
 * its words kept extending and the runner-up's did not: the continuation picked it.
 */
export interface HypothesisOptions {
  /** Hypotheses retained. Default 3. */
  k?: number;
  /** Consecutive assessments the leader must hold. Default 2. */
  resolveAfter?: number;
  /** Share of the separation margin the leader's lead must reach. Default 0.5. */
  minLeadShare?: number;
  /** Assessments a hypothesis may go unlisted before it is dropped. Default 2. */
  dropAfter?: number;
}

export interface HypothesisCandidate {
  firstWord: number;
  lastWord: number;
  score: number;
}

export interface Hypothesis {
  firstWord: number;
  lastWord: number;
  score: number;
  /** Consecutive assessments this one was the leader. */
  led: number;
  /** Lead over the runner-up at each of those assessments. */
  leads: number[];
  missed: number;
  /** Its last word advanced at the latest assessment. */
  extended: boolean;
}

export class Hypotheses {
  private list: Hypothesis[] = [];
  private readonly k: number;
  private readonly resolveAfter: number;
  private readonly minLeadShare: number;
  private readonly dropAfter: number;

  constructor(o: HypothesisOptions = {}) {
    this.k = o.k ?? 3;
    this.resolveAfter = o.resolveAfter ?? 2;
    this.minLeadShare = o.minLeadShare ?? 0.5;
    this.dropAfter = o.dropAfter ?? 2;
  }

  get retained(): readonly Hypothesis[] {
    return this.list;
  }

  reset() {
    this.list = [];
  }

  /**
   * One assessment: `pool` ranked best (lowest score) first, distinct locations. Returns whether the leader resolved
   * the ambiguity given the commit margin `required`.
   */
  update(pool: readonly HypothesisCandidate[], required: number): { resolved: boolean } {
    const top = pool.slice(0, this.k);
    const seen = new Set<Hypothesis>();
    for (const c of top) {
      const h = this.list.find((x) => !seen.has(x) && x.firstWord <= c.lastWord && c.firstWord <= x.lastWord);
      if (h) {
        h.extended = c.lastWord > h.lastWord;
        h.firstWord = c.firstWord;
        h.lastWord = c.lastWord;
        h.score = c.score;
        h.missed = 0;
        seen.add(h);
      } else {
        const n: Hypothesis = { ...c, led: 0, leads: [], missed: 0, extended: true };
        this.list.push(n);
        seen.add(n);
      }
    }
    for (const h of this.list) if (!seen.has(h)) (h.missed++, (h.extended = false));
    // Listed hypotheses rank first: an unlisted one's score is stale, it no longer fits.
    this.list = this.list.filter((h) => h.missed < this.dropAfter).sort((a, b) => Number(a.missed > 0) - Number(b.missed > 0) || a.score - b.score).slice(0, this.k);
    const [leader, runner] = this.list;
    if (!leader || leader.missed) return { resolved: false };
    const lead = runner && !runner.missed ? runner.score - leader.score : Infinity;
    for (const h of this.list) if (h !== leader) (h.led = 0, (h.leads = []));
    if (lead > 0) {
      leader.led++;
      leader.leads.push(lead);
    } else (leader.led = 0, (leader.leads = []));
    const steady = leader.leads.every((v, i) => i === 0 || v >= leader.leads[i - 1]);
    const resolved =
      !!runner && leader.led >= this.resolveAfter && steady && lead >= this.minLeadShare * required && leader.extended && !runner.extended;
    return { resolved };
  }
}
