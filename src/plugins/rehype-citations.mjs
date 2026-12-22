// Turns [@key] into (Author, Year) when a references.bib sits next to the article.
import fs from 'node:fs';
import path from 'node:path';
import rehypeCitation from 'rehype-citation';
import { SKIP, visit } from 'unist-util-visit';

export default function rehypeCitations() {
  return async (tree, file) => {
    const dir = file.path && path.dirname(file.path);
    if (!dir || !fs.existsSync(path.join(dir, 'references.bib'))) return;
    await rehypeCitation({ bibliography: 'references.bib', path: dir, csl: 'apa', linkCitations: true })(tree, file);
    visit(tree, 'text', (n) => void (n.value = n.value.replace(/,? & others\b/g, ', et al.').replace('et al..', 'et al.')));
    // Bare addresses in the bibliography become links.
    visit(tree, 'text', (n, i, parent) => {
      const m = parent?.tagName !== 'a' && n.value.match(/^(.*?)(https?:\/\/\S+?)(\.?)$/s);
      if (!m) return;
      const link = { type: 'element', tagName: 'a', properties: { href: m[2] }, children: [{ type: 'text', value: m[2].replace(/^https?:\/\/(www\.)?/, '') }] };
      parent.children.splice(i, 1, { type: 'text', value: m[1] }, link);
      return [SKIP, i + 2];
    });
  };
}
