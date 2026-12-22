import rss from '@astrojs/rss';
import type { APIContext } from 'astro';
import { fullTitle, getPosts, url } from '../lib/posts';
import { SITE } from '../lib/site';

export async function GET(context: APIContext) {
  const posts = await getPosts();
  return rss({
    title: SITE.name,
    description: SITE.statement,
    site: context.site!,
    items: posts.map((p) => ({
      title: fullTitle(p.data.title),
      description: p.data.description,
      pubDate: p.data.date,
      link: url(p),
      categories: [p.data.topic],
    })),
  });
}
