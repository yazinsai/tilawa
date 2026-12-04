import { describe, expect, it } from "vitest";
import { createLegal } from "../server/legal";

describe("app store pages", () => {
  const app = createLegal();
  it("serves the privacy policy with the contact address", async () => {
    const html = await (await app.request("/privacy")).text();
    expect(html).toContain("<h1>Privacy policy</h1>");
    expect(html).toContain("No name, email, account, location or contacts are sent.");
    expect(html).toContain('href="mailto:help@tilawa.dev"');
    expect(html).not.toMatch(/\[(date of approval|contact email)\]/);
  });
  it("serves support, linking to the policy", async () => {
    const res = await app.request("/support");
    expect(res.status).toBe(200);
    expect(await res.text()).toContain('href="/privacy"');
  });
});
