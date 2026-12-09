import { mkdirSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

const SCREENS = "test/demo-screens";
mkdirSync(SCREENS, { recursive: true });

test.skip(!process.env.E2E_ENABLED, "set TILAWA_MODELS_DIR or TILAWA_MODELS_URL to run the end-to-end demo test");

/** On a phone the book starts below the wrapped header, not under its buttons. */
async function expectBookBelowHeader(page: Page, label: string) {
  const gap = await page.evaluate(() => {
    const book = document.querySelector(".mushaf")!.getBoundingClientRect();
    const row = document.querySelector("#recitation .place-row")!.getBoundingClientRect();
    return book.top - row.bottom;
  });
  console.log(JSON.stringify({ label, bookGapPx: gap }));
  expect(gap).toBeGreaterThanOrEqual(8);
}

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

type Mode = "off" | "field" | "mushaf";

async function recite(page: Page, label: string, mode: Mode = "off") {
  const translit = mode !== "off";
  const ortRequests: { url: string; status: number }[] = [];
  const translitRequests: string[] = [];
  page.on("response", (r) => {
    if (r.url().includes("/v2/runtime/ort/")) ortRequests.push({ url: new URL(r.url()).pathname, status: r.status() });
  });
  page.on("request", (r) => {
    if (r.url().includes("/api/transliteration/")) translitRequests.push(new URL(r.url()).pathname);
  });
  // The default stage is the mushaf, which hides #ayah; the field stage shows the word pairs.
  await page.goto(mode === "field" ? "/?hero=field" : "/");
  await expect(page.locator("#btn-start")).toBeVisible();
  if (!translit) await page.screenshot({ path: `${SCREENS}/${label}-idle.png`, fullPage: true });

  expect(await page.evaluate(() => crossOriginIsolated)).toBe(true);
  const seen = await watchAyahs(page);
  const started = Date.now();
  await page.click("#btn-start");
  await expect(page.locator("body")).toHaveAttribute("data-view", "listening", { timeout: 120_000 });
  const readyMs = Date.now() - started;

  // The clip ends on 36:5 (three words; the reference counts تَنزِيلَ ٱلْعَزِيزِ ٱلرَّحِيمِ).
  const switchButton = page.locator("#tr-switch");
  await expect(switchButton).toHaveAttribute("aria-pressed", "false");
  if (translit) {
    // Turned on mid-recitation: the session keeps going, and the current ayah gets its lines.
    await switchButton.click();
    await expect(switchButton).toHaveAttribute("aria-pressed", "true");
  }
  await expect(page.locator("#ayah")).toHaveAttribute("data-ref", "36:5", { timeout: 90_000 });
  if (mode === "mushaf") {
    const sub = page.locator("#tr-subtitle");
    await expect(sub).toBeVisible();
    // #ayah is hidden on this stage, but it still holds the current ayah's words.
    const count = await page.locator("#ayah .word").count();
    expect(count).toBeGreaterThan(0);
    await expect(sub.locator(".tr-w")).toHaveCount(count);
    await expect(sub.locator(".tr-w.current")).toHaveCount(1);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await page.waitForTimeout(1700);
    if (page.viewportSize()!.width < 800) await expectBookBelowHeader(page, label);
  }
  if (mode === "field") {
    const words = page.locator("#ayah .word");
    const pairs = page.locator("#ayah .word > .tr");
    await expect(pairs).toHaveCount(await words.count());
    for (const tr of await pairs.all()) {
      expect((await tr.textContent())?.trim()).toBeTruthy();
      expect(await tr.getAttribute("dir")).toBe("ltr");
      expect(await tr.getAttribute("lang")).toBe("ar-Latn");
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await page.waitForTimeout(1700); // the ayah has finished forming
  }
  // The switch-on shots show the stage only: the words are the point.
  const shot = `${SCREENS}/${label}-listening.png`;
  if (mode === "field") await page.locator("#stage").screenshot({ path: shot });
  else if (mode === "off") await page.screenshot({ path: shot, fullPage: true });
  await expect(page.locator("#ayah")).toHaveAttribute("data-word", "3", { timeout: 30_000 });
  if (mode === "mushaf") {
    await expect(page.locator("#tr-subtitle .tr-w.current")).toHaveText(/\S/);
    await page.waitForTimeout(600);
    // Said words fade with distance: the one just behind is dimmer than the current word, and dimmer still behind that.
    const said = await page.locator("#tr-subtitle .tr-w.said").evaluateAll((els) => els.map((e) => Number(getComputedStyle(e).opacity)));
    expect(said.length).toBeGreaterThan(0);
    for (const o of said) expect(o).toBeLessThan(0.5);
    await page.locator("#stage").screenshot({ path: `${SCREENS}/${label}-listening.png` });
  }
  const backend = await page.locator("#tech-list").getAttribute("data-backend");

  await page.click("#btn-stop");
  await expect(page.locator("body")).toHaveAttribute("data-view", "stopped");
  const summary = await page.locator("#summary").textContent();
  await page.locator("#tech").evaluate((d) => ((d as HTMLDetailsElement).open = true));
  if (!translit) await page.screenshot({ path: `${SCREENS}/${label}-stopped.png`, fullPage: true });
  await expect(page.locator("#tr-subtitle")).toBeHidden();
  if (!translit) await expect(page.locator("#tr-subtitle .tr-w")).toHaveCount(0);

  const result = { label, readyMs, ayahs: await seen(), summary, backend, ortRequests, translitRequests };
  console.log(JSON.stringify(result));
  expect(ortRequests.length).toBeGreaterThan(0);
  for (const r of ortRequests) expect(r.status, r.url).toBe(200);
  expect(summary).toContain("36:");
  // Switch off: nothing is fetched. Switch on: one request, for surah 36.
  expect(translitRequests).toEqual(translit ? ["/api/transliteration/36"] : []);
  return result;
}

/** The Transliteration book switch: Latin words in place of the Arabic on the mushaf pages. Off: no request. */
async function reciteBook(page: Page, label: string | null, large = false) {
  const requests: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/api/transliteration/")) requests.push(new URL(r.url()).pathname);
  });
  await page.goto("/");
  await expect(page.locator("#btn-start")).toBeVisible();
  await page.click("#btn-start");
  await expect(page.locator("body")).toHaveAttribute("data-view", "listening", { timeout: 120_000 });
  const book = page.locator("#tr-book-switch");
  await expect(book).toHaveAttribute("aria-pressed", "false");
  await expect(page.locator("#tr-switch")).toHaveAttribute("aria-pressed", "false");
  if (label) {
    await book.click();
    await expect(book).toHaveAttribute("aria-pressed", "true");
    await expect(page.locator("#tr-switch")).toHaveAttribute("aria-pressed", "false");
  }
  const larger = page.locator("#tr-book-larger"), smaller = page.locator("#tr-book-smaller");
  if (!label) {
    await expect(larger).toBeHidden();
    await expect(smaller).toBeHidden();
  } else {
    await expect(larger).toBeVisible();
    await expect(smaller).toBeDisabled();
  }
  if (large) {
    while (await larger.isEnabled()) await larger.click();
    await expect(larger).toBeDisabled();
    await expect(smaller).toBeEnabled();
  }
  await expect(page.locator("#ayah")).toHaveAttribute("data-word", "3", { timeout: 90_000 });
  await page.waitForTimeout(1500); // pages redrawn, the cursor settled
  if (large) await expect(larger).toBeDisabled();
  if (label && page.viewportSize()!.width < 800) await expectBookBelowHeader(page, label);
  if (label) await page.locator("#stage").screenshot({ path: `${SCREENS}/${label}-listening.png` });
  await page.click("#btn-stop");
  await expect(page.locator("body")).toHaveAttribute("data-view", "stopped");
  if (label) {
    expect(requests).toContain("/api/transliteration/36");
    for (const r of requests) expect(r).toMatch(/^\/api\/transliteration\/\d+$/);
  } else expect(requests).toEqual([]);
  console.log(JSON.stringify({ label, requests }));
}

test("desktop: free recitation of Yā-Sīn 36:1–5 follows to 36:5", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await recite(page, "desktop");
});

test("desktop: transliteration on shows a Latin line under each word", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await recite(page, "desktop-translit", "field");
});

test("desktop: transliteration on, the mushaf shows the lyrics subtitle", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await recite(page, "desktop-translit-mushaf", "mushaf");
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

test("mobile: transliteration on, no sideways scroll", async ({ browser, baseURL }) => {
  const context = await browser.newContext({
    baseURL,
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 2,
    isMobile: true,
    hasTouch: true,
    permissions: ["microphone"],
  });
  const page = await context.newPage();
  await recite(page, "mobile-translit", "field");
  await context.close();
});

test("mobile: transliteration on, the mushaf shows the lyrics subtitle", async ({ browser, baseURL }) => {
  const context = await browser.newContext({
    baseURL,
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 2,
    isMobile: true,
    hasTouch: true,
    permissions: ["microphone"],
  });
  const page = await context.newPage();
  await recite(page, "mobile-translit-mushaf", "mushaf");
  await context.close();
});

test("desktop: transliteration book on, Latin words on the mushaf pages", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await reciteBook(page, "desktop-translit-book");
});

test("desktop: transliteration book off, no request", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await reciteBook(page, null);
});

test("mobile: transliteration book on, Latin words on the mushaf pages", async ({ browser, baseURL }) => {
  const context = await browser.newContext({ baseURL, viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true, permissions: ["microphone"] });
  await reciteBook(await context.newPage(), "mobile-translit-book");
  await context.close();
});

test("desktop: transliteration book at the largest text size", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await reciteBook(page, "desktop-translit-book-large", true);
});

test("mobile: transliteration book at the largest text size", async ({ browser, baseURL }) => {
  const context = await browser.newContext({ baseURL, viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true, permissions: ["microphone"] });
  await reciteBook(await context.newPage(), "mobile-translit-book-large", true);
  await context.close();
});
