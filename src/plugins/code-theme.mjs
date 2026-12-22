// Quiet syntax colors that sit on the page's paper tone.
const s = (scope, foreground, fontStyle) => ({ scope, settings: { foreground, fontStyle } });
export default {
  name: 'report',
  type: 'light',
  colors: { 'editor.background': '#f3f1e9', 'editor.foreground': '#141413' },
  settings: [
    { settings: { background: '#f3f1e9', foreground: '#141413' } },
    s(['comment', 'punctuation.definition.comment'], '#66655f'),
    s(['string', 'string.quoted', 'constant.other.symbol'], '#56692f'),
    s(['constant.numeric', 'constant.language', 'constant.character'], '#8a4b0f'),
    s(['keyword', 'storage', 'storage.type', 'keyword.operator.logical'], '#34479b'),
    s(['entity.name.function', 'support.function', 'meta.function-call.generic'], '#7a3357'),
    s(['entity.name.type', 'entity.name.class', 'support.type', 'support.class'], '#1f5f6b'),
    s(['variable.parameter', 'variable.other'], '#141413'),
  ],
};
