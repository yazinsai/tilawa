import { expect, test } from "@playwright/test";

test.skip(!process.env.E2E_ENABLED, "set TILAWA_MODELS_DIR or TILAWA_MODELS_URL to run the end-to-end demo test");

test("free recitation of Yā-Sīn 36:1–5 is followed to its last word", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("#beep")).not.toBeChecked();
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(true);
  await page.click("#toggle");
  await expect(page.locator("#status")).toHaveText("Listening", { timeout: 120_000 });
  await expect(page.locator("#ayah")).toHaveAttribute("data-ref", "36:5", { timeout: 90_000 });
  await expect(page.locator("#ayah")).toHaveAttribute("data-word", "3", { timeout: 30_000 });
  await expect(page.locator("#mistakes li")).toHaveCount(0);
  await page.click("#toggle");
  await expect(page.locator("#status")).toHaveText("Stopped");
});
