import { getCollection, type CollectionEntry } from 'astro:content';

export type Post = CollectionEntry<'posts'>;

const showDrafts = import.meta.env.DEV || process.env.SHOW_DRAFTS === '1';

export async function getPosts(): Promise<Post[]> {
  const all = await getCollection('posts', (p) => showDrafts || !p.data.draft);
  return all.sort((a, b) => +b.data.date - +a.data.date || a.id.localeCompare(b.id));
}

export const url = (p: Post) => `/posts/${p.id}/`;

export const authorOf = (p: Post) => p.data.author ?? (p.data.lang === 'zh' ? '杨诚操' : 'Chengcao Yang');

/** Split at the first colon: the lead is set in bold sans, the rest in serif. */
export function splitTitle(raw: string): { lead: string; rest?: string } {
  const title = tidy(raw);
  const m = title.match(/^(.{2,40}?[:：])\s*(.+)$/);
  return m ? { lead: m[1], rest: m[2] } : { lead: title };
}

/** The title on one line. A full-width colon already carries its own space. */
export const fullTitle = (raw: string) => {
  const { lead, rest } = splitTitle(raw);
  return rest ? lead + (lead.endsWith('：') ? '' : ' ') + rest : lead;
};

/** Small typographic fixes for titles, which are plain text in front matter. */
export const tidy = (s: string) =>
  s
    .replace(/\$TC\^0\$/g, 'TC⁰')
    .replace(/\s*==>\s*/g, ' → ')
    .replace(/μ/g, 'µ') // the micro sign is in the heading font, Greek mu is not
    .replace(/\s+，/g, '，');

export const fmtDate = (d: Date, lang: 'en' | 'zh' = 'en') =>
  d.toLocaleDateString(lang === 'zh' ? 'zh-CN' : 'en-US', {
    year: 'numeric',
    month: lang === 'zh' ? 'long' : 'short',
    day: 'numeric',
    timeZone: 'UTC',
  });
