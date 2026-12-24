import changelog from "../../../packages/tilawa-core/CHANGELOG.md";
import readme from "../../../README.md";

/**
 * /llms.txt and /llms-full.txt (llmstxt.org): what Tilawa is, for AI assistants and answer engines.
 * The version, the latest release notes and the SDK guide come from CHANGELOG.md and the root README at build time,
 * and the blog list is the live one, so only the summary and key facts below are written by hand.
 * Every number in them is from the README, CHANGELOG or docs/model-card.md: update them with a release.
 */

const SITE = "https://tilawa.dev";
const REPO = "https://github.com/yazinsai/tilawa";
const RAW = "https://raw.githubusercontent.com/yazinsai/tilawa/main";

type Post = { slug: string; headline: string; excerpt: string };

// The newest `## x.y.z` section of the changelog: its version and notes.
const latest = changelog.split(/^## /m).find((s) => /^\d+\.\d+\.\d+/.test(s)) ?? ""; // skips "## Unreleased"
export const VERSION = latest.match(/^\d+\.\d+\.\d+/)?.[0] ?? "";
const notes = latest.slice(latest.indexOf("\n")).trim();

const head = () => `# Tilawa

> Tilawa is a free, open-source (MIT) Quran recitation engine and SDK that runs entirely on the device. It follows a reciter word by word and catches memorization mistakes (wrong, missed and extra words, and skipped passages) as they happen. Audio never leaves the device unless the app sends a report.

Key facts:

- The SDK is \`@tilawa/core\` on npm, version ${VERSION}. It runs in the browser (\`onnxruntime-web\`), in Node (\`onnxruntime-node\`) and in React Native (experimental). Native SDKs (experimental) run the same engine with the same sessions and events: Swift for iOS 15.4+ and macOS 14+ (Swift Package Manager, product \`Tilawa\`), Android (\`dev.tilawa:tilawa-android\` on Maven Central) and Flutter (\`tilawa_sdk\` on pub.dev).
- Model set (Tilawa v6 Lite, 41.7 MB total): a 25.7 MB streaming acoustic model (\`tilawa-v6-lite-int8\`), a 13.7 MB local acoustic verifier (\`tilawa-v6-verifier-int8\`), and a 2.3 MB losslessly packed Hafs reference (\`ref-v6-45\`, 45-token \`tilawa-hafs-v6-45\` alphabet). They download once and are cached, can be self-hosted, and work offline.
- Accuracy of Tilawa v6 Lite (suites not used for training or gate fitting): on 388 learner clips (\`help-eval\`, declared mode), 93.3% of warnings were real mistakes (42/70 caught, 3 total false positives — 2 on 318 clean clips + 1 on mistake clips, 387/388 locked; free mode: 20/70 caught at 83.3% precision); on 100 phone-degraded planted-mistake sessions (427 min), 444/532 caught (83.5%) with 7 false warnings (0.082 / 5 min) at 16.2× real-time on 1 CPU thread (studio: 479/532, 90.0% with 6 false warnings); on 84 WebRTC sessions (\`field-eval-v2\`, 174 min), 2 surviving denied warnings and 5/54 mistake hits (4/27 confirmed + 1/27 user-missed); pooled across 1,346 min of continuous clean recitation, 36 false warnings (0.134 / 5 min: \`juz-1-13\` 23 with 0 skipped-passage, continuous #2 7 across 560 min / 31 recordings, \`zaibihassan\` 6).
- Pronunciation Mode (opt-in, off by default) checks tajweed and pronunciation classes using the v6 acoustic verifier and prosodic hold heads (makharij, harakat, shadda, madd, tafkheem, ghunna and qalqalah). On 75 minutes of phone-degraded audio (\`live_long_phone_pron\`) it emitted 175 notes (~11.7 per 5 minutes), so treat it as practice guidance rather than a strict judge on noisy microphones.
- Limits: the Quran reference is the Hafs riwayah only (Uthmani text from Tanzil). Fast hadr recitation and children's voices aren't supported yet.
- The SDK sends anonymous usage counts by default (never audio, words or Quran positions); \`telemetry: false\` turns them off.
- The Tilawa app for iPhone, iPad and Android is a Mushaf (Madani, 604 pages) that listens: it follows recitation word by word, marks memorization mistakes, has a Hide mode for testing hifz, and checks pronunciation and tajweed with Easy, Normal and Strict levels. It is free, works offline, and has no account and no ads. It is live on the App Store for iPhone and iPad, and in Google Play closed testing on Android; ${SITE}/app has the install links.
`;

const links = (posts: Post[]) => `
## Site

- [Tilawa](${SITE}/): try it in the browser. Recite from anywhere in the Quran and it follows you word by word, noting missed, extra and different words. Arabic: ${SITE}/ar/
- [Tilawa app](${SITE}/app): the free iPhone, iPad and Android app (live on App Store, testing on Google Play), its features and how to install it. Arabic: ${SITE}/ar/app
- [Apps built with Tilawa](${SITE}/apps): Quran apps that use the Tilawa engine
- [Help improve Tilawa](${SITE}/help/): recite up to 5 minutes and mark where Tilawa got it wrong; no account needed
- [Blog](${SITE}/blog): guides on hifz, revision and recitation, and how Tilawa works
- [Privacy policy (app)](${SITE}/privacy)

## SDK docs

- [README](${RAW}/README.md): install, browser and Node usage, events, sessions, models and hosting
- [Quickstart](${RAW}/docs/quickstart.md): web, Node, declared passages, cleanup, errors, iOS
- [API reference](${RAW}/docs/api.md): every export, the event schema, lifecycle and version policy
- [Support matrix](${RAW}/docs/support.md): browsers, Node, React Native, model sizes
- [Self-hosting and offline use](${RAW}/docs/self-hosting.md)
- [Model card](${RAW}/docs/model-card.md): training data, evaluation and limits
- [Changelog](${RAW}/packages/tilawa-core/CHANGELOG.md)
- [Swift SDK](${RAW}/packages/tilawa-swift/README.md): iOS and macOS
- [Android SDK](${RAW}/packages/tilawa-android/README.md)
- [Flutter plugin](${RAW}/packages/tilawa-flutter/README.md)
- [Reporting](${RAW}/docs/reporting.md): opt-in problem reports
- [Telemetry](${RAW}/docs/telemetry.md): the anonymous usage counts and how to turn them off
${posts.length ? `
## Blog posts

${posts.map((p) => `- [${p.headline}](${SITE}/blog/${encodeURIComponent(p.slug)}): ${p.excerpt.replace(/\s+/g, " ").trim()}`).join("\n")}
` : ""}
## Optional

- [Full text for AI assistants](${SITE}/llms-full.txt): these facts, the latest release notes and the whole SDK guide in one file
- [Source on GitHub](${REPO})
- [@tilawa/core on npm](https://www.npmjs.com/package/@tilawa/core)
- [Lab history](${RAW}/docs/benchmarks/lab-history.md): every experiment and how accuracy changed over time
- [Upgrading from 2.x to 3.0](${RAW}/docs/migration-2.x-to-3.0.md)
`;

/** One heading level down, outside code fences, so a file can sit under this one's H1. */
const demote = (md: string) => {
  let fence = false;
  return md
    .split("\n")
    .map((l) => {
      if (/^(```|~~~)/.test(l)) fence = !fence;
      return !fence && /^#{1,5} /.test(l) ? `#${l}` : l;
    })
    .join("\n");
};

export const llmsTxt = (posts: Post[]) => head() + links(posts);

// The README without its H1 and the release banner under it (the changelog section is newer).
export const llmsFullTxt = () =>
  `${head()}
## Latest release: @tilawa/core ${VERSION}

${demote(notes)}

## SDK guide

${demote(readme.replace(/^# .*\n+(?:>.*\n)*\n*/, ""))}`;
