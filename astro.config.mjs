import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import remarkCjkFriendly from 'remark-cjk-friendly';
import rehypeKatex from 'rehype-katex';
import remarkDisplayMath from './src/plugins/remark-display-math.mjs';
import rehypeCitations from './src/plugins/rehype-citations.mjs';
import rehypeReport from './src/plugins/rehype-report.mjs';
import oldUrls from './src/plugins/old-urls.mjs';
import codeTheme from './src/plugins/code-theme.mjs';

export default defineConfig({
  site: 'https://mythosad.github.io',
  compressHTML: true,
  integrations: [mdx(), sitemap(), oldUrls()],
  markdown: {
    processor: unified({
      remarkPlugins: [remarkCjkFriendly, remarkMath, remarkDisplayMath],
      rehypePlugins: [[rehypeKatex, { strict: false }], rehypeCitations, rehypeReport],
    }),
    shikiConfig: { theme: codeTheme },
  },
  vite: {
    plugins: [
      {
        // KaTeX lists every font three times (woff2, woff, ttf). woff2 is enough.
        name: 'katex-woff2-only',
        enforce: 'pre',
        transform: (code, id) =>
          /katex(\.min)?\.css/.test(id) ? code.replace(/,\s*url\([^)]*\.(woff|ttf)\)\s*format\(["'][^"']*["']\)/g, '') : undefined,
      },
    ],
  },
});
