import test from 'node:test';
import assert from 'node:assert/strict';
import { createApp } from './server.js';

async function withServer(fn) {
  const app = createApp();
  const server = await new Promise((resolve) => {
    const s = app.listen(0, '127.0.0.1', () => resolve(s));
  });
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;
  try {
    await fn(baseUrl);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

test('serves book home, shared theme assets, glossary, reference, and domain-tagged chapters', async () => {
  await withServer(async (baseUrl) => {
    const home = await fetch(`${baseUrl}/`);
    assert.equal(home.status, 200);
    const homeHtml = await home.text();
    assert.match(homeHtml, /Hands-On ML/);
    assert.match(homeHtml, /book\.css/);
    assert.match(homeHtml, /data-theme="vivid"/);
    assert.doesNotMatch(homeHtml, /vk-theme-switcher/);
    assert.doesNotMatch(homeHtml, /stats-strip/);
    assert.doesNotMatch(homeHtml, /Pure-Vulkan Packages/);
    assert.match(homeHtml, /Zero-Template Architecture/);
    assert.doesNotMatch(homeHtml, /Ch\.\s*\d+/);
    assert.doesNotMatch(homeHtml, /Part\s+[12ABC]\b/);

    const css = await fetch(`${baseUrl}/book.css`);
    assert.equal(css.status, 200);
    const cssText = await css.text();
    assert.match(cssText, /data-theme="vivid"/);
    assert.doesNotMatch(cssText, /data-theme="light"/);

    const js = await fetch(`${baseUrl}/book.js`);
    assert.equal(js.status, 200);
    assert.match(await js.text(), /vk-read-progress/);

    const glossary = await fetch(`${baseUrl}/glossary.html`);
    assert.equal(glossary.status, 200);
    const glossHtml = await glossary.text();
    assert.match(glossHtml, /Acronym Glossary/i);
    assert.match(glossHtml, /class="cat-btn"/);

    const ref = await fetch(`${baseUrl}/reference.html`);
    assert.equal(ref.status, 200);
    const refHtml = await ref.text();
    assert.match(refHtml, /vknumpy/);
    assert.match(refHtml, /class="grp-btn"/);
    assert.match(refHtml, /vulkan_vivid/);
    assert.doesNotMatch(refHtml, /--accent:#36f9f6/);
    assert.doesNotMatch(refHtml, /--accent:#ff7edb/);
    assert.doesNotMatch(refHtml, /SynthWave/i);

    const chapter = await fetch(`${baseUrl}/chapters/00_the_perceptron.html`);
    assert.equal(chapter.status, 200);
    const chHtml = await chapter.text();
    assert.match(chHtml, /<title>Foundations &middot; The Perceptron &mdash; vkcascade Book<\/title>/);
    assert.doesNotMatch(chHtml, /Part [12ABC]:/);
    assert.match(chHtml, /data-domain="foundations"/);
    assert.match(chHtml, /\.\.\/book\.css/);
    assert.match(chHtml, /#0d1326/);
    assert.match(chHtml, /DM Sans/);
    assert.match(chHtml, /Class 0<\/button>/);
    assert.match(chHtml, /Boundary<\/button>/);
    assert.match(chHtml, /Browser JS playground:/);

    const quantum = await fetch(`${baseUrl}/chapters/17_quantum_circuits_and_grover.html`);
    assert.equal(quantum.status, 200);
    const qHtml = await quantum.text();
    assert.match(qHtml, /<title>Quantum Computing &middot; Statevectors, QFT &amp; Grover &mdash; vkcascade Book<\/title>/);
    assert.doesNotMatch(qHtml, /Part [12ABC]:/);
    assert.match(qHtml, /data-domain="quantum"/);
    assert.match(qHtml, /#0d1326/);
    assert.doesNotMatch(qHtml, /id="vkhv_[^"]*"[^>]*#14171c/);
    assert.match(qHtml, /Browser JS playground:/);

    const missingAsset = await fetch(`${baseUrl}/nonexistent.js`);
    assert.equal(missingAsset.status, 404);
  });
});
