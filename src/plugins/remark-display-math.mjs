// `$$ … $$` is display math wherever it appears, including inside a line of text.
import { visit } from 'unist-util-visit';

export default function remarkDisplayMath() {
  return (tree, file) => {
    const src = String(file.value);
    visit(tree, 'inlineMath', (node) => {
      const start = node.position?.start?.offset;
      if (start == null || !src.startsWith('$$', start)) return;
      node.data = { ...node.data, hProperties: { className: ['language-math', 'math-display'] } };
    });
  };
}
