# mythosad.github.io

Astro 静态站，推送到 `source` 分支后由 GitHub Actions 自动构建并发布到 `gh-pages`。

## 本地预览

需要 Node 22.23.4 或更高版本。

```bash
npm install
npm run dev      # http://localhost:4321，草稿也会显示
npm run build    # 生成 dist/，草稿不会包含在内
npm run check    # 检查 dist/ 里的公式、链接和残留的 Markdown 符号
```

## 写一篇新文章

```bash
npm run new -- my-article-slug
```

会生成 `src/content/posts/my-article-slug/index.mdx`。目录名就是网址：`/posts/my-article-slug/`。图片、`references.bib` 都放在同一个目录里。

写完后删掉 `draft: true`，提交并推送到 `source` 即可发布。仓库是公开的，草稿不会出现在网站上，但源文件别人能看到。

给 AI 助手的写作和发布规则在 [AGENTS.md](AGENTS.md)。

### 文件头

| 字段 | 说明 |
|---|---|
| `title` | 第一个冒号之前用粗体无衬线，之后用衬线 |
| `description` | 一句话，用于列表、RSS 和分享卡片 |
| `date` | `2026-12-22` |
| `updated` | 修订日期，改已发布的文章时填，`date` 不动 |
| `topic` | `Reinforcement learning`、`Architecture`、`Theory`、`Agents`，在 `src/lib/topics.ts` 里增改 |
| `lang` | 默认 `en`，中文文章写 `zh` |
| `tldr` | 正文前的摘要 |
| `cover`、`coverCaption` | 封面（宽高比 8:5）和说明 |
| `paper`、`code` | 标题下的按钮 |
| `numbered` | `true` 时自动给章节编号，References、Appendix 除外 |
| `bibtex` | 文末“Cite this work”里的内容 |
| `featured` | 放在首页头条，没有时用最新一篇 |
| `draft` | 草稿，只在本地预览里出现 |

### 正文写法

````mdx
行内公式 $p = 1/K$，独立公式用 $$ … $$，构建时就渲染好。

引用文献 [@shao2024deepseekmath]，条目来自同目录的 references.bib，文末自动列出。

脚注[^1]在宽屏上显示为边注。

[^1]: 脚注内容。

import plot from './plot.png';

<Figure src={plot} alt="图片描述" caption="图注，自动编号。" />
<Figure src={plot} alt="图片描述" caption="伸到右侧栏的宽图。" wide />

<Table caption="表注，自动编号。">

| Method | Score |
|:--|--:|
| A | 81.46 |

</Table>
````

折线图和散点图用 `<Plot>`，数据来自同目录的 `data.json`：

````mdx
import data from './data.json';

<Figure caption="图注">
<Plot
  alt="图里能看出什么"
  x={{ label: 'Width', min: 64, max: 1024, ticks: [64, 256, 1024], log: true }}
  y={{ label: 'Loss', min: 0, max: 1, ticks: [0, 0.5, 1] }}
  series={[
    { name: 'μP', data: data.mup, at: 256, side: 'above' },
    { name: 'Standard', data: data.standard, tone: 'ochre' },
  ]}
/>
</Figure>
````

`data` 是 `[[x, y], …]`，`at` 是线上写名字的位置，其余选项见 `src/components/Plot.astro`。

`.mdx` 里还可以直接放组件。交互图的例子见 `src/content/posts/pass-at-k-reward/Payments.astro`。

文章里的数字由同目录的 `check.py` 算出：`python check.py` 会打印正文用到的每个数，并写出 `data.json`。

## 目录

| 路径 | 内容 |
|---|---|
| `src/content/posts/` | 文章 |
| `src/pages/`、`src/layouts/`、`src/components/` | 页面和组件 |
| `src/lib/site.ts` | 站名、首页那句介绍、GitHub 地址 |
| `src/styles/` | 样式，颜色和字体变量在 `global.css` 开头 |
| `src/plugins/` | Markdown 处理：公式、引用、章节编号、边注 |
| `src/redirects.json` | 旧网址到新网址的跳转 |
| `scripts/covers.py` | 生成封面图，每张都由文章里的公式或机制算出 |
