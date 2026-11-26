// Opens a page in system Chrome (headless, WebGPU on the real GPU) and prints its #out log until DONE/ERROR.
//   node run.mjs <url> [save.mp4]   (saves window.__mp4 when the page sets it)   WEBNN=1 adds the WebNN flag
import {writeFileSync} from "node:fs";
import puppeteer from "puppeteer-core";
const [url = "http://127.0.0.1:8793/bench/index.html", save] = process.argv.slice(2);
const browser = await puppeteer.launch({
  executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", headless: "new", protocolTimeout: 1800000,
  args: [...(process.env.WEBNN ? ["--enable-features=WebMachineLearningNeuralNetwork"] : []), "--enable-unsafe-webgpu", "--use-angle=metal"],
});
try {
  const page = await browser.newPage();
  page.on("console", (m) => console.log("[page]", m.text()));
  page.on("pageerror", (e) => console.log("[pageerror]", e.message));
  await page.goto(url);
  await page.waitForFunction(() => /DONE|ERROR/.test(document.getElementById("out").textContent), {timeout: 1800000});
  console.log(await page.evaluate(() => document.getElementById("out").textContent));
  if (save) {
    const b64 = await page.evaluate(() => window.__mp4 || null);
    if (b64) { writeFileSync(save, Buffer.from(b64, "base64")); console.log("saved", save); }
  }
} finally {
  await browser.close();
}
