// npm run new -- my-article-slug
import fs from 'node:fs';

const slug = process.argv[2];
if (!/^[a-z0-9-]+$/.test(slug ?? '')) {
  console.error('Give a slug in lowercase letters, digits and hyphens: npm run new -- my-article-slug');
  process.exit(1);
}
const dir = `src/content/posts/${slug}`;
if (fs.existsSync(dir)) {
  console.error(`${dir} already exists`);
  process.exit(1);
}
fs.mkdirSync(dir, { recursive: true });
fs.writeFileSync(
  `${dir}/index.mdx`,
  `---
title: "Short name: what the article shows"
description: "One sentence for lists, feeds and link previews."
date: ${new Date().toISOString().slice(0, 10)}
topic: Reinforcement learning
tldr: "The result, in two or three sentences."
numbered: true
draft: true
---

## Introduction

`,
);
console.log(`Created ${dir}/index.mdx\nRun "npm run dev" and open http://localhost:4321/posts/${slug}/`);
