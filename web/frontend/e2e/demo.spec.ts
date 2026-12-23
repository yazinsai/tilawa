import { mkdirSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

const SCREENS = "test/demo-screens";
mkdirSync(SCREENS, { recursive: true });

test.skip(!process.env.E2E_ENABLED, "set TILAWA_MODELS_DIR or TILAWA_MODELS_URL to run the end-to-end demo test");

/** Every ayah the position display shows, in order. */
async function watchAyahs(page: Page) {
  await page.evaluate(() => {
    const seen: string[] = [];
    (window as unknown as { __seen: string[] }).__seen = seen;
    const el = document.getElementById("ayah")!;
    new MutationObserver(() => {
      const ref = el.dataset.ref;
      if (ref && seen.at(-1) !== ref) seen.push(ref);
    }).observe(el, { attributes: true, attributeFilter: ["data-ref"] });
  });
  return () => page.evaluate(() => (window as unknown as { __seen: string[] }).__seen);
}

async function recite(page: Page, label: string) {
  const ortRequests: { url: string; status: number }[] = [];
  page.on("response", (r) => {
    if (r.url().includes("/v3/runtime/ort/")) ortRequests.push({ url: new URL(r.url()).pathname, status: r.status() });
  });
  await page.goto("/");
  await expect(page.locator("#btn-start")).toBeVisible();
  await page.screenshot({ path: `${SCREENS}/${label}-idle.png`, fullPage: true });

  expect(await page.evaluate(() => crossOriginIsolated)).toBe(true);
  const seen = await watchAyahs(page);
  const started = Date.now();
  await page.click("#btn-start");
  await expect(page.locator("body")).toHaveAttribute("data-view", "listening", { timeout: 120_000 });
  const readyMs = Date.now() - started;

  // The clip ends on 36:5 (three words; the reference counts تَنزِيلَ ٱلْعَزِيزِ ٱلرَّحِيمِ).
  await expect(page.locator("#ayah")).toHaveAttribute("data-ref", "36:5", { timeout: 90_000 });
  await page.screenshot({ path: `${SCREENS}/${label}-listening.png`, fullPage: true });
  await expect(page.locator("#ayah")).toHaveAttribute("data-word", "3", { timeout: 30_000 });
  const backend = await page.locator("#tech-list").getAttribute("data-backend");

  await page.click("#btn-stop");
  await expect(page.locator("body")).toHaveAttribute("data-view", "stopped");
  const summary = await page.locator("#summary").textContent();
  await page.locator("#tech").evaluate((d) => ((d as HTMLDetailsElement).open = true));
  await page.screenshot({ path: `${SCREENS}/${label}-stopped.png`, fullPage: true });

  const result = { label, readyMs, ayahs: await seen(), summary, backend, ortRequests };
  console.log(JSON.stringify(result));
  expect(ortRequests.length).toBeGreaterThan(0);
  for (const r of ortRequests) expect(r.status, r.url).toBe(200);
  expect(summary).toContain("36:");
  return result;
}

test("desktop: free recitation of Yā-Sīn 36:1–5 follows to 36:5", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await recite(page, "desktop");
});

test("mobile: same clip on a phone-sized viewport", async ({ browser, baseURL }) => {
  const context = await browser.newContext({
    baseURL,
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 2,
    isMobile: true,
    hasTouch: true,
    permissions: ["microphone"],
  });
  const page = await context.newPage();
  await recite(page, "mobile");
  await context.close();
});

test("silence after recitation stops listening, releases the microphone and keeps the summary", async ({ page }) => {
  await page.addInitScript(() => {
    const devices = navigator.mediaDevices;
    const getUserMedia = devices.getUserMedia.bind(devices);
    const tracks: MediaStreamTrack[] = [];
    Object.assign(window, { recitationTestTracks: tracks });
    devices.getUserMedia = async (constraints) => {
      const stream = await getUserMedia(constraints);
      tracks.push(...stream.getAudioTracks());
      return stream;
    };
  });
  const trackStates = () => page.evaluate(() => {
    const tracks = (window as unknown as { recitationTestTracks: MediaStreamTrack[] }).recitationTestTracks;
    return tracks.map((track) => track.readyState);
  });

  await page.goto("/?tier=lite");
  await page.locator("#btn-start").click();
  await expect(page.locator("#view-listening")).toBeVisible({ timeout: 120_000 });
  await expect(page.locator('#ayah[data-ref="36:5"]')).toHaveAttribute("data-word", "3", { timeout: 90_000 });
  const lastWordAt = performance.now();
  expect(await trackStates()).toEqual(["live"]);
  await page.screenshot({ path: `${SCREENS}/silence-before-stop.png` });

  // The recording is played once. Wait for the real quiet period without advancing the browser clock.
  await expect(page.locator("#view-stopped")).toBeVisible({ timeout: 38_000 });
  expect(performance.now() - lastWordAt).toBeGreaterThan(15_000);
  expect(await trackStates()).toEqual(["ended"]);
  await expect(page.locator("#summary")).toContainText("Listening stopped after 30 seconds of silence.");
  await expect(page.locator("#summary")).toContainText(/You recited .*36:[1-4]–5\./);
  await page.screenshot({ path: `${SCREENS}/silence-after-stop.png` });

  await page.locator("#btn-again").click();
  await expect(page.locator("#view-listening")).toBeVisible();
  expect(await trackStates()).toEqual(["ended", "live"]);
  await page.locator("#btn-stop").click();
  await expect(page.locator("#view-stopped")).toBeVisible();
  expect(await trackStates()).toEqual(["ended", "ended"]);
  await expect(page.locator("#summary")).not.toContainText("Listening stopped after");
});

async function retryStalledMicrophone(page: Page, startsPrompt: boolean) {
  await page.clock.install();
  await page.addInitScript((startsPrompt) => {
    if (startsPrompt) {
      const query = navigator.permissions.query.bind(navigator.permissions);
      const status = Object.assign(new EventTarget(), { state: "prompt" as PermissionState });
      navigator.permissions.query = async (descriptor) => {
        if (descriptor.name !== "microphone") return query(descriptor);
        document.body.dataset.testMicPermission = "prompt";
        return status as PermissionStatus;
      };
      window.addEventListener("grant-test-microphone", () => {
        status.state = "granted";
        status.dispatchEvent(new Event("change"));
      }, { once: true });
    }
    const devices = navigator.mediaDevices;
    const getUserMedia = devices.getUserMedia.bind(devices);
    let first = true;
    devices.getUserMedia = (constraints) => {
      if (!first) return getUserMedia(constraints);
      first = false;
      // Delay delivery of a real fake-device stream until the demo has timed out.
      const stream = getUserMedia(constraints);
      void stream.catch(() => {});
      return new Promise((resolve, reject) => {
        window.addEventListener("release-test-microphone", () => {
          void stream.then((s) => {
            resolve(s);
            const track = s.getAudioTracks()[0];
            queueMicrotask(() => {
              document.body.dataset.testLateTrack = track.readyState;
            });
          }, reject);
        }, { once: true });
      });
    };
  }, startsPrompt);

  await page.goto("/?tier=lite");
  await page.locator("#btn-start").click();
  await expect(page.locator("#view-mic-pending")).toBeVisible({ timeout: 120_000 });
  if (startsPrompt) {
    await expect(page.locator("body")).toHaveAttribute("data-test-mic-permission", "prompt");
    await page.clock.fastForward(20_000);
    await expect(page.locator("#view-mic-pending")).toBeVisible();
    await page.locator(".dock").screenshot({ path: `${SCREENS}/mic-permission-pending.png` });
    await page.evaluate(() => window.dispatchEvent(new Event("grant-test-microphone")));
    await page.clock.fastForward(14_000);
    await expect(page.locator("#view-mic-pending")).toBeVisible();
    await page.clock.fastForward(1_001);
  } else {
    await page.clock.fastForward(15_001);
  }
  const label = startsPrompt ? "mic-after-permission" : "mic";
  await expect(page.getByRole("heading", { name: "The microphone didn't start." })).toBeVisible({ timeout: 4_000 });
  await page.locator(".dock").screenshot({ path: `${SCREENS}/${label}-timeout.png` });

  await page.evaluate(() => window.dispatchEvent(new Event("release-test-microphone")));
  await expect(page.locator("body")).toHaveAttribute("data-test-late-track", "ended");
  await page.locator("#btn-retry-mic").click();
  await expect(page.locator("#view-listening")).toBeVisible();
  await page.locator(".dock").screenshot({ path: `${SCREENS}/${label}-retry-listening.png` });
  await page.locator("#btn-stop").click();
  await expect(page.locator("#view-stopped")).toBeVisible();
}

test("a stalled microphone can be retried and its late stream is released", async ({ page }) => {
  await retryStalledMicrophone(page, false);
});

test("a stalled microphone times out only after a pending permission is granted", async ({ page }) => {
  await retryStalledMicrophone(page, true);
});
