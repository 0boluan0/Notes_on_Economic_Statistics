const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readingPlan } = require('./language');

const begin = '<!-- bilingual-en:start -->', end = '<!-- bilingual-en:end -->';
const marked = (...lines) => [begin,...lines,end].join('\n');
function languages(source) {
  return readingPlan(source)?.blocks.map(b => b.lang || 'shared');
}

test('English-first notes pair questions at the same quote depth', () => {
  const lines = [marked('# Lesson'), '### 第一讲', '> [!question]- Test / 自测',
    ...marked('Which value?').split('\n').map(l => '> ' + l), '> 哪个数值？',
    '> > [!success]- Answer / 答案', '> > 只有中文写了这条补充。'];
  assert.deepEqual(languages(lines.join('\n\n')), ['en','zh','shared','en','zh','shared','shared']);
});

test('native headings use their Chinese subtitle as a label and retain the section number', () => {
  const plan = readingPlan([marked('### 2.3.0 Sample variance'), '样本方差', marked('The variance.'), '方差的解释。'].join('\n\n'));
  const [heading, subtitle, english, chinese] = plan.blocks;
  assert.equal(heading.body, '### 2.3.0 Sample variance');
  assert.equal(heading.alternateTitle, '2.3.0 样本方差');
  assert.equal(subtitle.headingSubtitle, true);
  assert.deepEqual([english.lang, chinese.lang], ['en', 'zh']);
});

test('Chinese-first headings accept italic subtitles and keep rich subtitles in their original roles', () => {
  const plain = readingPlan(['# 什么是投影', marked('*Projection*')].join('\n\n')).blocks;
  assert.equal(plain[0].alternateTitle, 'Projection');
  assert.equal(plain[1].headingSubtitle, true);
  const rich = readingPlan([marked('### Sample variance'), '关于[[方差]]的定义'].join('\n\n')).blocks;
  assert.deepEqual(rich.map(block => block.lang), ['en', 'zh']);
  assert.equal(rich[0].richTitle, true);
  assert.equal(rich[1].richTitle, true);
});

test('Chinese-first notes retain a later untranslated paragraph', () => {
  const note = ['# 什么是投影', marked('*Projection*'), '中文解释。', marked('The explanation.'),
    '旧笔记里的补充。', '## 来源', '- [[资料]]'].join('\n\n');
  assert.deepEqual(languages(note), ['zh','en','zh','en','shared','shared','shared']);
});

test('keeps only copy of a formula, worked code, table and navigation', () => {
  const note = [marked('Explain it.', '', '$$x=2$$','','```py','x = 2','```','','| x | y |','|---|---|','| 1 | 2 |'),
    '读这个例子。','![[图.png]]','[[课件.pdf#page=2|课件]]'].join('\n\n');
  assert.deepEqual(languages(note),['en','shared','shared','shared','zh','shared','shared']);
});

test('pairs duplicated fenced examples, leaving an unrelated example visible', () => {
  const code='```py\nx = 2\n```';
  const note=[marked('Example.', '', code),'例子。',code,'```py\nx = 3\n```'].join('\n\n');
  assert.deepEqual(languages(note),['en','en','zh','zh','shared']);
});

test('code literals, frontmatter, inline markers and broken pairs leave the original readable', () => {
  for (const source of ['plain text', '`' + begin + '`','```md\n'+marked('example')+'\n```',
    '---\n'+marked('example')+'\n---\nBody',begin+'\nno closing tag',marked(marked('nested'))]) {
    assert.equal(readingPlan(source),null);
  }
});

test('an English-only block and a Chinese-only callout are both readable', () => {
  const note = [marked('Read this sentence.'),'> [!tip] 补充','> 这段只有中文。'].join('\n\n');
  assert.deepEqual(languages(note),['shared','shared','shared']);
});

test('multiple matched paragraphs have separate scroll targets', () => {
  const source = [marked('First paragraph.', '', 'Second paragraph.'),'第一段。','第二段。'].join('\n\n');
  const b = readingPlan(source).blocks;
  assert.deepEqual(b.map(x=>x.lang), ['en','en','zh','zh']);
  assert.equal(b[0].pair,b[2].pair);
  assert.equal(b[1].pair,b[3].pair);
  assert.notEqual(b[0].pair,b[1].pair);
});

test('legacy math punctuation does not swallow the next translation', () => {
  for (const equation of ['$$x=2$$，这是公式。', '$$\n公式末尾漏了定界符。']) {
    const source = [equation, marked('An English sentence.'), '这是译文。'].join('\n\n');
    assert.deepEqual(languages(source).slice(-2),['en','zh']);
  }
});

test('old Chinese-first chapters keep paired prose and bold-numbered lists together', () => {
  const note = ['# Differentiation', '## 学习目标', marked('*Learning objectives*'),
    '问题从割线开始。', marked('Start with a secant.'), '前置知识是斜率。', marked('Know how to find a slope.'),
    '1. 计算割线斜率。\n2. 求极限。', marked('', '&nbsp;', '**1.** Find the secant slope.<br>', '**2.** Take the limit.<br>'),
    '这里还有一段中文补充。'].join('\n');
  assert.deepEqual(languages(note), ['shared','zh','en','zh','en','zh','en','zh','shared','en','shared']);
});

test('a marked section can pair a heading, paragraphs and duplicated equations independently', () => {
  const note = [marked('## Calculate $x$', '', 'Read the question.', '', '$$x=2$$', '', 'Check the answer.'),
    '*计算 $x$*', '读题。', '$$x=2$$', '检查答案。'].join('\n\n');
  const [heading, opening, formula, ending, caption, first, duplicate, last] = readingPlan(note).blocks;
  assert.equal(heading.peer, caption.start);
  assert.equal(heading.richTitle, true);
  assert.equal(opening.peer, first.start);
  assert.equal(formula.peer, duplicate.start);
  assert.equal(ending.peer, last.start);
});

test('a heading can precede a marker containing its subtitle and the body of the section', () => {
  const note = ['## 为什么成立', marked('*Why it works*', '', 'Begin with the mean.'), '从均值开始。'].join('\n\n');
  assert.deepEqual(languages(note), ['zh','en','en','zh']);
  const [heading, , body, chinese] = readingPlan(note).blocks;
  assert.equal(heading.alternateTitle, 'Why it works');
  assert.equal(body.peer, chinese.start);
});

test('adjacent headings of the same level use the fold attached to the section body', () => {
  const note = [marked('## 2.1 Example'), '## 2.1 例子', marked('Read the example.'), '阅读例子。'].join('\n\n');
  const [en, zh] = readingPlan(note).blocks;
  assert.equal(en.headingSubtitle, true);
  assert.equal(zh.alternateTitle, '2.1 Example');
  assert.equal(zh.body, '## 2.1 例子');
});

test('an unmarked italic subtitle can switch an old heading without classifying the rest of the note', () => {
  const note = '# 资本缓冲\n*Capital buffers*\n\n这里只留下了中文正文。';
  assert.deepEqual(languages(note), ['zh','en','shared']);
  assert.equal(readingPlan('# Official exercise\n\n中文解答从这里开始。'), null);
});

test('greater proximity alone does not switch the order or hide a navigation paragraph', () => {
  const note = ['# 后验赔率', marked('*Posterior odds*'), '公式的解释。', '',
    marked('Explanation of the formula.'), '概率的例子。', '', marked('A numerical example.'), '',
    '**关联：** [[概率]]'].join('\n');
  assert.deepEqual(languages(note), ['zh','en','zh','en','zh','en','shared']);
});

test('an old heading keeps its labelled navigation in both languages', () => {
  const note = ['# Lecture 22', '连续阅读：[[算法成本]] · 关系图：[[渐近记号]]',
    marked('Read the first example.'), '阅读第一个例子。'].join('\n\n');
  assert.deepEqual(languages(note), ['shared','shared','en','zh']);
});

test('an English-first section in a Chinese-first outline keeps its first counterpart', () => {
  const note = ['# 总览', marked('*Overview*'), '## 第一个主题', marked('*First topic*'), '',
    marked('Read the first paragraph.'), '阅读第一段。', '', marked('Read the second paragraph.'),
    '阅读第二段。', '', marked('Read the third paragraph.'), '阅读第三段。'].join('\n');
  const blocks = readingPlan(note).blocks;
  assert.deepEqual(blocks.slice(4).map(b => b.lang), ['en','zh','en','zh','en','zh']);
  assert.equal(blocks[4].peer, blocks[5].start);
  assert.equal(blocks[6].peer, blocks[7].start);
});

test('old numbered paragraphs in different styles retain their counterparts', () => {
  for (const numbering of ['1、观察现金流', '1．观察现金流', '1.观察现金流', '**1️⃣ 观察现金流**']) {
    const source = ['# 题解', numbering, marked('**1.** Look at cash flow.<br>')].join('\n\n');
    assert.deepEqual(languages(source), ['shared','zh','en']);
  }
});
