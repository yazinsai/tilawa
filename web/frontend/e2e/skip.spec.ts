import { expect, test } from "@playwright/test";

test.skip(!process.env.E2E_ENABLED, "set TILAWA_MODELS_DIR or TILAWA_MODELS_URL to run the end-to-end demo test");

test("an ayah skipped in a declared passage is listed as owed, then confirmed", async ({ page }) => {
  await page.goto("/");
  await page.fill("#passage", "36:1-5");
  await page.click("#toggle");
  await expect(page.locator("#status")).toHaveText("Listening", { timeout: 120_000 });
  const mistakes = page.locator("#mistakes li");
  await expect(mistakes).toHaveText(["owed: skipped passage at 36:3, word 1"], { timeout: 60_000 });
  await expect(mistakes).toHaveText(["skipped passage at 36:3, word 1"], { timeout: 60_000 });
  await page.click("#toggle");
  await expect(page.locator("#status")).toHaveText("Stopped");
});
