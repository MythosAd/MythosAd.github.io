# Repository instructions

Chengcao Yang's research blog: Astro, static output, served by GitHub Pages at https://mythosad.github.io.
`README.md` covers commands, front matter and article syntax. This file covers what to get right when writing, drawing and publishing here.

## Publishing

- Pushing to `source` publishes the site. Push only when the user has asked for this change to go live.
- New articles start with `draft: true`. Removing that line is the user's decision.
- The repository is public, so the source of a draft can be read by anyone. Ask before putting unpublished results, or anything from a private repository, into it.
- `gh-pages` belongs to the workflow. Never commit to it by hand and never run `quarto publish`: the site used to be built with Quarto, and that command would overwrite it.
- Do not rename the folder of a live article. If one has to move, add its old address to `src/redirects.json`.

## Writing

- Articles are in English unless the user asks for Chinese (`lang: zh`). Talk to the user in the language they write in.
- Take every number, result and citation from a source you have opened: the paper, a repository, the data. Do not fill one in from memory. If you cannot verify it, leave it out and say so.
- Say next to a result when it rests on a single run, a small sample or a setting that favors it.
- Check derivations by substituting back, trying a special case, or running the numbers, above all before a claim about a sign, a symmetry or a limit.
- Write for a reader, not for the person who asked. Text generated in a chat has to lose its replies ("great question", "您问得很好") and any mention of a conversation.
- Shape of a report: `tldr`, the question, the method, results, limitations, references. Skip a section that has nothing to say.
- Title: a short name, a colon, then what the article shows. Everything after the first colon is set in serif.
- Headings are in sentence case and say what the section shows. Number them with `numbered: true`, not by hand.
- When editing the user's text, list every change of substance. Do not change a claim silently.

### Voice

The author's models are *Structure and Interpretation of Computer Programs*, *Designing Data-Intensive Applications* and Rich Sutton's essay *The Bitter Lesson*. Borrow their habits, not their sentences.

- One claim per article, in the first paragraphs, sharp enough to turn out wrong.
- Start with the smallest case that shows the effect and work it by hand. Give the idea its name afterwards.
- Prefer a short program to a page of notation, and run it first. Keep lines to about 70 characters.
- Compare designs by what each one gives up, and say when the simpler one wins.
- When a gain could come from more computation, more data or luck, check that before crediting the clever part.
- Plain words. Define a term once and keep to it.
- Let a sentence carry its reason: join a claim to its "because", "although" or "so that". Save the very short sentence for the point that should stop the reader, since a row of them reads like slogans. SICP averages about 21 words a sentence.
- Say near the end what has not been shown.

### Polishing a draft

Drafts often begin as reading notes or chat transcripts. Work in this order, because a smooth sentence can hide a wrong claim.

1. Find the claim. If there is none, ask the author for it. If there are two, suggest two articles.
2. Check it: redo the derivation, open the sources, and make sure that a cited paper says what the draft says it does.
3. Cut the introduction to the field, the praise for the paper, the "step one, step two" headings and the closing summary.
4. Open with the smallest case or the surprise. Only then work on the sentences.

- Keep the author's opinions and conjectures, worded so that they could fail. A change of position is the author's decision: propose it in the conversation, do not write it in.
- Name every source that the text follows closely, in whatever language it was written.
- A title states the result. "The slimming revolution in LLM reasoning: less is more, or new shackles?" became "GFPO: the filter that stops answers from growing".
- Take the structure, not the rhythm, from a finished article: `pass-at-k-reward` for a derivation, `rlvr-off-the-principals` for a comment on a paper, `self-improving-research-agent` for an argument about design.

### Numbers

- An article that computes something keeps a `check.py` in its folder. It prints every number the text uses and writes `data.json` for the figures. After changing either, compare the text with the output line by line.
- When revising a live article, keep `date`, set `updated`, and close with `## About this version`: what was wrong before, what has changed, and where the numbers come from.

## Figures

- A figure shows something the text argues. No stock or decorative images.
- Covers are computed from the article's own formula or mechanism: add a function to `scripts/covers.py`, use one background from its palette, and keep the ink lines. 1600 x 1000. Write a `coverCaption`, and call it an illustration there when it does not plot real values.
- Charts use real data, one y-axis, and labels on the lines instead of a legend where they fit. Draw them with `<Plot>` (`src/components/Plot.astro`): blue for the subject, ochre and green for what it is compared with, gray for reference. Check at 390px that no label crosses a line.
- An interactive figure is an Astro component in the article's folder. Follow `src/content/posts/pass-at-k-reward/Payments.astro`: it is complete before any script runs, and the script only adds control.
- Screenshots from papers: light background, cropped to the figure, source named in the caption.

## Design

- The look is settled: ivory paper, near-black ink, bold sans headings, serif text, hairlines, one blue accent. The variables are at the top of `src/styles/global.css`. An article does not bring its own fonts, colors, shadows or gradients.
- The style is modeled on Anthropic's technical reports. Never use Anthropic's name, logo or typefaces as decoration.
- Text column 680px. Set a figure `wide` only when its labels cannot be read at that width.

## Before you finish

```bash
npm run build && npm run check
```

The check fails on formulas that do not parse and on broken links or anchors, and warns about leftover Markdown and chat phrases. Then look at the page at 1440px and at 390px: nothing scrolls sideways, tables and long formulas scroll inside their own box, and the contents list follows the text.
