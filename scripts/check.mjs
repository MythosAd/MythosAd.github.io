// npm run check: reads dist/ and fails on broken formulas, links or anchors.
// Leftover Markdown and chat phrases are reported as warnings.
import fs from 'node:fs';
import path from 'node:path';

const DIST = 'dist';
const errors = [];
const warnings = [];
const pages = fs.readdirSync(DIST, { recursive: true }).map(String).filter((f) => f.endsWith('.html'));
const read = (f) => fs.readFileSync(path.join(DIST, f), 'utf8');
const unescape = (s) => s.replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(+n)).replace(/&#x([\da-f]+);/gi, (_, n) => String.fromCodePoint(parseInt(n, 16))).replace(/&quot;/g, '"').replace(/&amp;/g, '&');
const ids = new Map();
const idsOf = (f) => {
  if (!ids.has(f)) ids.set(f, new Set([...read(f).matchAll(/\sid="([^"]*)"/g)].map((m) => unescape(m[1]))));
  return ids.get(f);
};

for (const page of pages) {
  const html = read(page);
  if (html.includes('http-equiv="refresh"')) continue; // redirect for an old address
  const at = (m) => `${page}: ${m}`;

  for (const m of html.matchAll(/class="katex-error"[^>]*title="([^"]*)"/g)) errors.push(at(`formula does not parse: ${unescape(m[1]).slice(0, 160)}`));

  for (const [, raw] of html.matchAll(/\s(?:href|src)="([^"]*)"/g)) {
    const url = unescape(raw);
    if (/^([a-z]+:|\/\/)/i.test(url)) continue;
    const [target, hash] = url.split('#');
    let file = page;
    if (target) {
      const clean = decodeURIComponent(target.split('?')[0]);
      file = path.join(clean.startsWith('/') ? clean.slice(1) : path.join(path.dirname(page), clean));
      if (clean.endsWith('/')) file = path.join(file, 'index.html');
      if (!fs.existsSync(path.join(DIST, file))) { errors.push(at(`no such page or file: ${url}`)); continue; }
    }
    if (hash && file.endsWith('.html') && !idsOf(file).has(decodeURIComponent(hash))) errors.push(at(`no such anchor: ${url}`));
  }

  const prose = html.match(/<article class="prose"[\s\S]*?<\/article>/)?.[0] ?? '';
  const text = prose.replace(/<(pre|code|math|script|style|svg)\b[\s\S]*?<\/\1>/g, ' ').replace(/<[^>]+>/g, '');
  for (const m of text.matchAll(/.{0,20}(\*\*|\$\$|```|\]\().{0,20}/g)) warnings.push(at(`leftover Markdown: ${m[0].trim()}`));
  for (const m of text.matchAll(/.{0,14}(您|你提到的|好的，我们|great question|as an AI|I hope this helps).{0,20}/gi)) warnings.push(at(`reads like a chat reply: ${m[0].trim()}`));
}

warnings.forEach((w) => console.warn(`warning  ${w}`));
errors.forEach((e) => console.error(`error    ${e}`));
console.log(`${pages.length} pages, ${errors.length} errors, ${warnings.length} warnings`);
process.exit(errors.length ? 1 : 0);
