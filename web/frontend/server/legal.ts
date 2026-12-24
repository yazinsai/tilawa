import { Hono } from "hono";
import { page, renderMarkdown } from "./blog.js";

/** /privacy and /support for the Tilawa app (tilawa-app, dev.tilawa.app): the URLs its store listings link to. */

const CONTACT = "[help@tilawa.dev](mailto:help@tilawa.dev)";

// The app's policy, tilawa-app/docs/store/privacy-policy.md. Keep the two in step.
export const PRIVACY = `Last updated: 24 December 2026.

Tilawa is a Quran reader that follows your recitation. It works on your phone, with no account and no internet connection.

## What stays on your phone

- **Your voice.** The app listens only while the mic button is on, and only while the app is open. The audio is processed on your phone and kept in memory for the last five minutes of the recitation, so a report can include the moment it's about. It is never saved to storage unless you send a report, and it is dropped when you start the next recitation or close the app.
- **Your reading.** Bookmarks, last-read page, khatma progress, reading and recitation minutes, memorization results, settings, and the list of reports you sent are stored on your phone. Tilawa has no account and no sync of its own. If your phone backs up apps (iCloud Backup on iPhone, Google backup on Android), this reading data is part of that backup, so it comes back when you restore or move to a new phone. Deleting the app deletes it from the phone.
- **What isn't backed up.** The recognition model, and reports waiting to be sent, are kept in the app's cache, which neither iPhone nor Android backups include.

Tilawa has no analytics, no ads, no tracking and no third-party SDKs that collect data.

## What is sent, and only when you choose

A report is sent to the Tilawa team only in two cases:

1. **You send one.** "That wasn't a mistake" or "Report a missed mistake" shows you what will be sent, including which stretch of your recitation (for example "the audio from 4:46 to 5:16"), before you tap Send.
2. **You turned on "Share flagged moments".** The app asks once, after your first recitation, and you can change it in Settings at any time. It's off until you say yes. When it's on, the audio around each confirmed mistake is sent automatically.

A report contains:

- the recording around that moment: from 10 seconds before the app first noticed a possible mistake to 5 seconds after it confirmed it, or, for a missed mistake, the last five minutes of the recitation (sent as one report per surah it covers, when you recited across surahs). A moment more than five minutes back has no audio left, so the app can't send it
- what the app expected you to recite, where it thought you were, and the warnings it showed
- the app version and the recognition model's version
- a random contributor ID made on your phone, so reports from the same phone can be told apart. It isn't tied to your name, email, Apple ID or device.

No name, email, account, location or contacts are sent.

**Feedback.** When you tap Send in Settings → Send feedback, the app sends your message to the Tilawa team with the app version, app language and your phone's system version. No recording, name or email is attached, and no ID links it to your phone or your reports. We use it only to fix and improve the app.

## How reports are used

Reports are used to find and fix the app's recognition mistakes. If you tick "Also use it to train and test future Tilawa models" on a report, that report may also be used to train and test future models. The box starts unticked on every report. Reports are never sold, never used for advertising and never published.

While a report waits to be sent (for example when you're offline), it is stored in the app's cache on your phone. The app sends one report at a time. When a try fails, it waits before the next one, longer each time, or as long as the server asks; a wait the server asked for still holds after the app restarts. When the failure was the connection, the app also tries again as soon as it comes back to the foreground or the network returns. It deletes the stored copy once the server confirms it has the report and hands back the code that lets you delete it. If your phone clears the app's cache first, the report is not sent.

## Deleting a report

Settings → Sent reports lists every report sent from your phone. Delete removes that report from the Tilawa team's server. You can also email ${CONTACT} to have a report deleted. Feedback has no name on it, so to have a message deleted, tell us what it said and when you sent it.

## Microphone permission

iOS and Android ask before the app can use the microphone. You can turn it off at any time in your phone's Settings. Reading works without it.

## Children

Tilawa is suitable for all ages and doesn't knowingly collect personal information from anyone.

## Changes and contact

If this policy changes, the new version will be posted at this address with a new date. Questions: ${CONTACT}.
`;

const SUPPORT = `Tilawa is a free Quran reader for iPhone and Android that follows your recitation word by word. It runs on your phone, with no account and no internet connection.

## Get help

Email ${CONTACT} with your question, a bug, or a request to delete a report you sent. Tell us your phone model and the app version (Settings → About) if something isn't working.

## Delete a report

Settings → Sent reports lists every report sent from your phone. Delete removes it from our server. You can also email ${CONTACT} and we'll delete it.

## Privacy

Your voice is processed on your phone. Nothing is sent unless you send a report or feedback. Read the [privacy policy](/privacy).
`;

export function createLegal() {
  const app = new Hono();
  const legal = (path: string, title: string, kicker: string, lede: string, md: string) =>
    app.get(path, (c) =>
      c.html(page({ title: `${title} · Tilawa`, description: lede, path, hero: `<p class="kicker">${kicker}</p><h1>${title}</h1><p class="lede">${lede}</p>`, body: `<div class="prose">${renderMarkdown({ content: md })}</div>`, cta: false })),
    );
  legal("/privacy", "Privacy policy", "Tilawa app", "What the Tilawa app keeps on your phone, and what it sends only when you choose.", PRIVACY);
  legal("/support", "Support", "Tilawa app", "How to get help with the Tilawa app.", SUPPORT);
  return app;
}
