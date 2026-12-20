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
- Two model tiers: \`full\` (68 MB) and \`lite\` (25 MB). They download once and are cached, can be self-hosted, and work offline.
- Accuracy of the Tilawa v3 models on held-out evaluation: on 388 learner clips, 98.3% of warnings were real mistakes, with 0 false warnings on 225 clean clips, and they caught 81.4% (\`full\`) / 82.9% (\`lite\`) of mistakes. Median word-start timing error is 68 ms (\`full\`) / 70 ms (\`lite\`).
- Pronunciation Mode (opt-in, off by default) checks tajweed and pronunciation: makharij, harakat, shadda, madd, tafkheem, ghunna and qalqalah. On 32 held-out studio reciters it makes about 1-2 notes per 1,000 correctly recited words.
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
- [Upgrading from 1.0 to 2.0](${RAW}/docs/migration-1.0-to-2.0.md)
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
