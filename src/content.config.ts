import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';
import { TOPICS } from './lib/topics';

const posts = defineCollection({
  // One folder per article: src/content/posts/<slug>/index.md or index.mdx
  loader: glob({
    base: './src/content/posts',
    pattern: '*/index.{md,mdx}',
    generateId: ({ entry }) => entry.split('/')[0],
  }),
  schema: ({ image }) =>
    z.object({
      title: z.string(), // text after the first colon is set in serif
      description: z.string(), // shown in lists, feeds and link previews
      date: z.coerce.date(),
      updated: z.coerce.date().optional(), // shown under the date when an article has been revised
      lang: z.enum(['en', 'zh']).default('en'),
      topic: z.enum(TOPICS),
      author: z.string().optional(),
      cover: image().optional(), // 8:5
      coverCaption: z.string().optional(),
      tldr: z.string().optional(),
      paper: z.url().optional(),
      code: z.url().optional(),
      numbered: z.boolean().default(false), // number the sections automatically
      bibtex: z.string().optional(),
      featured: z.boolean().default(false),
      draft: z.boolean().default(false), // visible in `npm run dev`, left out of the build
    }),
});

export const collections = { posts };
