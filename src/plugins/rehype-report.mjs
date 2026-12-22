// Shapes article HTML: heading levels and numbers, contents data, figures, tables, side notes.
import GithubSlugger from 'github-slugger';
import { toHtml } from 'hast-util-to-html';
import { SKIP, visit } from 'unist-util-visit';

const el = (tagName, properties, children) => ({ type: 'element', tagName, properties, children });
const BACK_MATTER = /^(references|acknowledge?ments?|appendi(x|ces)|参考文献|致谢|附录)/i;
const isHeading = (n) => n.type === 'element' && /^h[1-6]$/.test(n.tagName);
const has = (n, c) => [].concat(n.properties?.className ?? []).includes(c);

/** Visible text, taking math from its TeX source rather than KaTeX's markup. */
function plain(node) {
  if (node.type === 'text') return node.value;
  if (node.tagName === 'annotation') return node.children.map(plain).join('');
  if (has(node, 'katex-html')) return '';
  if (node.tagName === 'math') {
    let tex = '';
    visit(node, { tagName: 'annotation' }, (a) => void (tex = plain(a)));
    return tex;
  }
  return (node.children ?? []).map(plain).join('');
}

export default function rehypeReport() {
  return (tree, file) => {
    const fm = (file.data.astro ??= {}).frontmatter ??= {};
    const slugger = new GithubSlugger();
    const heads = [];
    visit(tree, 'element', (n) => {
      if ('dataFootnotes' in (n.properties ?? {})) return SKIP; // its heading is for screen readers
      if (!isHeading(n)) return;
      if (plain(n).trim()) heads.push(n);
      else n.properties.hidden = true; // a stray "###" with no text
    });

    // Headings: the highest level used more than once becomes h2 (a lone "#" does not push everything
    // down), bold wrappers go, and "1.2 Title" becomes number + title.
    const levels = heads.map((h) => +h.tagName[1]);
    const top = [1, 2, 3, 4, 5, 6].find((l) => levels.filter((x) => x === l).length > 1) ?? levels[0];
    const count = [0, 0, 0];
    const toc = [];
    for (const h of heads) {
      const depth = Math.max(2, Math.min(4, +h.tagName[1] - top + 2));
      h.tagName = `h${depth}`;
      h.children = h.children.flatMap((c) => (c.tagName === 'strong' ? c.children : [c]));
      h.properties.id ??= slugger.slug(plain(h));
      let num;
      const first = h.children[0];
      const m = first?.type === 'text' && first.value.match(/^\s*(\d+(?:\.\d+)*)[.、]?\s+(?=\S|$)/);
      if (m) {
        num = m[1];
        first.value = first.value.slice(m[0].length);
      } else if (fm.numbered && depth < 4 && !BACK_MATTER.test(plain(h).trim())) {
        count[depth - 2]++;
        count.fill(0, depth - 1);
        num = count.slice(0, depth - 1).join('.');
      }
      if (depth < 4) toc.push({ depth, id: h.properties.id, num, html: toHtml(h.children) });
      if (num) h.children.unshift(el('span', { className: ['secnum'] }, [{ type: 'text', value: num }]));
    }
    fm.toc = toc;

    // Footnotes also appear in the margin on wide screens.
    const notes = new Map();
    visit(tree, 'element', (n) => {
      if (n.tagName === 'li' && String(n.properties.id).startsWith('user-content-fn-')) {
        const kids = n.children.flatMap((c) => (c.tagName === 'p' ? c.children : []));
        notes.set(n.properties.id, kids.filter((c) => !('dataFootnoteBackref' in (c.properties ?? {}))));
      }
    });
    visit(tree, 'element', (n, i, parent) => {
      if (n.tagName !== 'sup' || !parent) return;
      const a = n.children.find((c) => c.properties && 'dataFootnoteRef' in c.properties);
      const note = a && notes.get(decodeURIComponent(String(a.properties.href)).slice(1));
      if (!note) return;
      const mark = el('span', { className: ['sidenote-num'] }, structuredClone(a.children));
      parent.children.splice(i + 1, 0, el('span', { className: ['sidenote'] }, [mark, ...structuredClone(note)]));
      return [SKIP, i + 2];
    });

    // A paragraph holding one image is a figure; its title or alt text is the caption.
    visit(tree, { tagName: 'p' }, (n, i, parent) => {
      const kids = n.children.filter((c) => c.type !== 'text' || c.value.trim());
      if (kids.length !== 1 || kids[0].tagName !== 'img' || !parent) return;
      const img = kids[0];
      const text = img.properties.title || img.properties.alt;
      delete img.properties.title;
      const caption = text ? [el('figcaption', {}, [{ type: 'text', value: text }])] : [];
      parent.children[i] = el('figure', {}, [img, ...caption]);
    });

    // Browsers may break a line between a formula and the comma after it. Tie the punctuation to the
    // formula's last box; longer formulas can still wrap at their own operators.
    visit(tree, 'element', (n, i, parent) => {
      const next = parent?.children[i + 1];
      if (n.tagName !== 'span' || !has(n, 'katex') || next?.type !== 'text') return;
      const mark = next.value.match(/^[，。、；：）」』”’！？,.;:)!?]+/)?.[0];
      const html = mark && n.children.find((c) => has(c, 'katex-html'));
      const last = html?.children.at(-1);
      if (!last || !has(last, 'base')) return;
      next.value = next.value.slice(mark.length);
      html.children.splice(-1, 1, el('span', { className: ['nb'] }, [last, el('span', { className: ['after'] }, [{ type: 'text', value: mark }])]));
    });

    // Short inline code stays on one line.
    visit(tree, { tagName: 'code' }, (n, _, parent) => {
      if (parent?.tagName !== 'pre' && plain(n).length <= 26) n.properties.className = ['nb'];
    });

    visit(tree, { tagName: 'table' }, (n, i, parent) => {
      if (!parent || has(parent, 'table')) return;
      visit(n, { tagName: 'th' }, (h) => { if (!h.children.length) h.tagName = 'td'; }); // the empty corner of a comparison
      parent.children[i] = el('div', { className: ['table'] }, [n]);
      return SKIP;
    });
  };
}
