// Keeps links to the old Quarto site working: writes a redirect page at every former address.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export default function oldUrls() {
  let site = '';
  return {
    name: 'old-urls',
    hooks: {
      'astro:config:done': ({ config }) => void (site = String(config.site).replace(/\/$/, '')),
      'astro:build:done': ({ dir, logger }) => {
        const map = JSON.parse(fs.readFileSync(new URL('../redirects.json', import.meta.url), 'utf8'));
        const root = fileURLToPath(dir);
        for (const [from, target] of Object.entries(map)) {
          // An article that is back in draft has no page, so its old address leads home.
          const to = fs.existsSync(path.join(root, target, 'index.html')) ? target : '/';
          const file = path.join(root, from);
          if (fs.existsSync(file)) continue;
          fs.mkdirSync(path.dirname(file), { recursive: true });
          fs.writeFileSync(
            file,
            `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>This page has moved</title>` +
              `<meta name="robots" content="noindex"><link rel="canonical" href="${site}${to}">` +
              `<meta http-equiv="refresh" content="0; url=${to}"></head>` +
              `<body><p>This page has moved to <a href="${to}">${site}${to}</a>.</p></body></html>`,
          );
        }
        logger.info(`${Object.keys(map).length} old addresses redirect to the new ones`);
      },
    },
  };
}
