// Match translations by their Markdown structure. Unpaired material stays visible in both modes.
const han = /\p{Script=Han}/u;
const marker = /^<!--\s*bilingual-en:(start|end)\s*-->$/;
const possibleMarker = /^(?:[ \t]*>[ \t]?)*[ \t]*<!--\s*bilingual-en:start\s*-->[ \t]*\r?$/m;
const displayList = /^(?:\*\*\d+(?:[.)．](?:\*\*)?|\uFE0F?\u20E3)\s|\d+[．、]|\d+\.(?=\p{Script=Han})|↳\s)/u;
const listItem = /^(?:[-*+]|\d+[.)])\s+/gm;
const linksOnly = /^(?:\[\[[^\]]+\]\]|\[[^\]]+\]\([^)]*\)|[\s·|/,，、：:–—-])+$/;
const navigationLabel = /(^|[·｜|]\s*)(?:\*\*[^*：:]{1,20}[：:]\*\*|(?:连续阅读|关系图)[：:])\s*/g;
const assets = new Set(['code', 'math', 'media']);
const bodyKinds = new Set(['prose', 'list', 'display-list', 'table']);

function visibleWords(text) {
  return text.replace(/!?\[\[([^\]]+)\]\]/g, (_, link) => link.split('|').pop())
    .replace(/!?\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/<[^>]+>|&nbsp;/g, ' ');
}

function key(text) {
  return text.toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
}

function shape(body) {
  if (/^#{1,6}\s/.test(body)) return 'heading';
  if (/^\[![\w-]+\]/.test(body)) return 'callout';
  if (/^\|.*\|\s*$/.test(body)) return 'table';
  if (displayList.test(body)) return 'display-list';
  if (/^[-*+]\s|^\d+[.)]\s/.test(body)) return 'list';
  if (/^(?:!\[\[|!\[[^\]]*\]\(|<img\b|<iframe\b)/i.test(body)) return 'media';
  if (linksOnly.test(body.replace(navigationLabel, '$1'))) return 'navigation';
  if (/^(?:-{3,}|\*{3,}|_{3,}|\^[\w-]+|&nbsp;)$/.test(body)) return 'boundary';
  return 'prose';
}

function scan(source) {
  const lines = source.split(/\r?\n/);
  const blocks = [], groups = [], byLine = new Array(lines.length);
  let region = null, current = null, fence = null, math = false, comment = false;
  let frontmatter = lines[0]?.trim() === '---';
  function append(i, kind, body, depth, merge) {
    if (!merge || !current || current.kind !== kind || current.depth !== depth || current.region !== region) {
      current = { kind, depth, start: i, end: i, region, body, index: blocks.length };
      blocks.push(current);
      if (region) region.blocks.push(current);
    } else {
      current.body += '\n' + body;
      current.end = i;
    }
    byLine[i] = current;
  }
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    if (frontmatter) {
      if (i && /^(?:---|\.\.\.)\s*$/.test(raw)) frontmatter = false;
      continue;
    }
    const quote = raw.match(/^(?:[ \t]*>[ \t]?)*/)[0];
    const depth = (quote.match(/>/g) || []).length;
    const unquoted = raw.slice(quote.length), body = unquoted.trim();
    if (fence) {
      append(i, 'code', body, fence.depth, true);
      if (depth === fence.depth && body[0] === fence.char && body.length >= fence.length &&
          [...body].every(ch => ch === fence.char)) { fence = null; current = null; }
      continue;
    }
    // A few older notes have a stray display-math delimiter. An explicit HTML
    // boundary begins a new passage even when the previous equation was malformed.
    if (math && marker.test(body)) { math = false; current = null; }
    if (math) {
      append(i, 'math', body, depth, true);
      if (body.includes('$$')) { math = false; current = null; }
      continue;
    }
    if (comment) { if (body.includes('-->')) comment = false; continue; }
    const m = !/^(?: {4}|\t)/.test(unquoted) && marker.exec(body);
    if (m) {
      current = null;
      if (m[1] === 'start') {
        if (region) return null;
        region = { start: i, end: i, blocks: [], depth };
        groups.push(region);
      } else {
        if (!region || region.depth !== depth) return null;
        region.end = i; region = null;
      }
      continue;
    }
    if (body.startsWith('<!--')) {
      comment = !body.includes('-->'); current = null; continue;
    }
    const open = /^(`{3,}|~{3,})/.exec(body);
    if (open) {
      fence = { char: open[1][0], length: open[1].length, depth };
      append(i, 'code', body, depth, false); continue;
    }
    if (body.startsWith('$$')) {
      math = !body.includes('$$', 2);
      append(i, 'math', body, depth, false); if (!math) current = null;
      continue;
    }
    if (!body) { current = null; continue; }
    const kind = shape(body);
    append(i, kind, body, depth, bodyKinds.has(kind));
  }
  if (region) return null;
  for (const block of blocks) {
    block.words = visibleWords(block.kind === 'list' ? block.body.replace(listItem, '') : block.body);
    block.key = key(block.words);
  }
  return { blocks, groups, byLine };
}

function emphasis(block) {
  return /^(\*\*|__|\*|_)(?![*_])(.+?)\1$/.exec(block.body)?.[2];
}

function isCaption(block) {
  return block.kind === 'prose' && !block.body.includes('\n') &&
    (emphasis(block) !== undefined ||
      (block.words.length < 170 && !/[。！？.!?]\s*[*_]*$/.test(block.words)));
}

function parallelKind(block) {
  return block.kind === 'display-list' ? 'list' : block.kind;
}

function linkPair(english, chinese) {
  const id = english[0].start;
  for (const block of english) Object.assign(block, { lang: 'en', pair: id, peer: chinese.start });
  Object.assign(chinese, { lang: 'zh', pair: id, peer: id });
}

function pairTitles(english, chinese) {
  linkPair([english], chinese);
  let [heading, subtitle] = english.kind === 'heading' ? [english, chinese] : [chinese, english];
  if (subtitle.kind === 'heading') {
    const level = block => /^#+/.exec(block.body)[0];
    // The latter of two adjacent headings at the same level owns the section's fold.
    if (Math.abs(heading.index - subtitle.index) !== 1 || level(heading) !== level(subtitle)) return;
    if (heading.start < subtitle.start) [heading, subtitle] = [subtitle, heading];
  }
  const label = subtitle.kind === 'heading' ? subtitle.body.replace(/^#+\s+|\s+#+\s*$/g, '')
    : subtitle.body.replace(/^(\*{1,2}|_{1,2})(.+)\1$/, '$2');
  const number = /^#{1,6}\s+(\d+(?:\.\d+)+)\s/.exec(heading.body)?.[1];
  heading.hasHeadingSubtitle = true;
  subtitle.headingSubtitle = true;
  if (/[\\`*_~$[\]<>&]/.test(label)) {
    heading.richTitle = subtitle.richTitle = true;
    heading.headingNumber = number;
  } else {
    heading.alternateTitle = number && !label.startsWith(number) ? number + ' ' + label : label;
  }
}

function adjacentBlocks(blocks, group, direction) {
  const edge = direction < 0 ? group.blocks[0] : group.blocks.at(-1);
  const neighbors = [];
  for (let i = edge.index + direction; blocks[i]; i += direction) {
    const block = blocks[i];
    if (block.region || block.depth !== group.depth || block.kind === 'callout' ||
        (block.kind === 'boundary' && block.body !== '&nbsp;')) break;
    neighbors.push(block);
    if (block.kind === 'media' || block.kind === 'navigation' ||
        (block.kind === 'heading' && (direction < 0 || neighbors.length > 1))) break;
  }
  return neighbors;
}

function gap({ group, direction }, block) {
  return direction < 0 ? group.start - block.end : block.start - group.end;
}

function titleMatch(side) {
  const { group, neighbors } = side;
  const chinese = neighbors[0];
  if (!chinese || !han.test(chinese.words) || gap(side, chinese) > 3) return null;
  const contents = group.blocks.filter(b => b.depth === group.depth && (b.kind === 'heading' || bodyKinds.has(b.kind)));
  const english = contents.find(b => b.kind === 'heading');
  if (english && (chinese.kind === 'heading' || isCaption(chinese))) return { english, chinese };
  const caption = contents[0];
  if (chinese.kind === 'heading' && caption && isCaption(caption) &&
      ((side.direction < 0 && contents.length === 1) || emphasis(caption))) {
    return { english: caption, chinese };
  }
  return null;
}

function bodyMatch({ group, neighbors }) {
  const chinese = neighbors.find(b => b.kind === 'heading' || bodyKinds.has(b.kind));
  const english = group.blocks.filter(b => !b.lang && b.depth === group.depth && bodyKinds.has(b.kind));
  // Once a heading or caption is matched, the body starts immediately after it.
  const adjacent = chinese?.lang && (chinese.kind === 'heading' || chinese.headingSubtitle) &&
      group.blocks.some(b => b.pair === chinese.pair)
    ? neighbors.slice(neighbors.indexOf(chinese) + 1).find(b => b.kind === 'heading' || bodyKinds.has(b.kind)) : chinese;
  if (!adjacent || adjacent.lang || !han.test(adjacent.words) ||
      !english.some(b => parallelKind(b) === parallelKind(adjacent))) return null;
  return { english, chinese: adjacent };
}

function preferredDirection(blocks, titles) {
  const title = blocks.find(b => b.kind === 'heading');
  if (title?.region) return 1;
  if (title && han.test(title.words)) return -1;
  // Some older courses have an English H1 but put Chinese first throughout the body.
  const vote = titles.reduce((sum, { side, match }) => sum +
    (match.chinese.kind === 'heading' && emphasis(match.english) ? side.direction : 0), 0);
  return vote < 0 ? -1 : 1;
}

function score(side, chinese, preferred) {
  const acrossAsset = side.neighbors.slice(0, side.neighbors.indexOf(chinese)).some(b => assets.has(b.kind));
  return (side.direction === preferred ? 5 : 0) - Math.min(gap(side, chinese), 8) - (acrossAsset ? 6 : 0);
}

function pairBodies(side, { english, chinese }) {
  const { group, direction, neighbors } = side;
  const candidates = [];
  for (const block of neighbors.slice(neighbors.indexOf(chinese))) {
    if (block.lang || block.kind === 'heading') break;
    if (!bodyKinds.has(block.kind)) continue;
    if (!han.test(block.words)) break;
    candidates.push(block);
  }
  const englishKinds = new Set(english.map(parallelKind));
  const chineseKinds = new Set(candidates.map(parallelKind));
  const comparable = english.filter(b => chineseKinds.has(parallelKind(b)));
  const ordered = candidates.filter(b => englishKinds.has(parallelKind(b))).slice(0, comparable.length);
  if (direction < 0) ordered.reverse();
  if (ordered.length === comparable.length && comparable.every((b, i) => parallelKind(b) === parallelKind(ordered[i]))) {
    comparable.forEach((b, i) => linkPair([b], ordered[i]));
  } else {
    // Legacy groups sometimes give a single counterpart for several paragraphs.
    const kind = parallelKind(chinese);
    linkPair(english.filter(b => parallelKind(b) === kind), chinese);
  }
  pairAssets(group, neighbors);
}

function pairAssets(group, neighbors) {
  for (const other of neighbors) {
    if (other.lang || !assets.has(other.kind)) continue;
    const same = group.blocks.find(b => !b.lang && b.depth === other.depth && b.kind === other.kind && b.body === other.body);
    if (same) linkPair([same], other);
  }
}

function pairUnmarkedTitles({ blocks, groups }) {
  for (let i = 0; i + 1 < blocks.length; i++) {
    const a = blocks[i], b = blocks[i + 1];
    if (a.region || b.region || a.lang || b.lang || a.kind !== 'heading' || !isCaption(b) ||
        a.depth !== b.depth || b.start - a.end > 2) continue;
    if (!han.test(a.words) && /[a-z]/i.test(a.words) && han.test(b.words) && (groups.length || emphasis(b))) {
      pairTitles(a, b);
    } else if (han.test(a.words) && !han.test(b.words) && /[a-z]/i.test(b.words) && emphasis(b)) {
      pairTitles(b, a);
    }
  }
}

function pairBodyOffers(offers) {
  offers.sort((a, b) => b.score - a.score);
  const byGroup = new Map(), byChinese = new Map();
  for (const offer of offers) {
    const { side, match } = offer;
    if (!byGroup.has(side.group)) byGroup.set(side.group, []);
    if (!byChinese.has(match.chinese)) byChinese.set(match.chinese, []);
    byGroup.get(side.group).push(offer);
    byChinese.get(match.chinese).push(side.group);
  }
  // Resolve a group with a single, immediately adjacent counterpart before applying the
  // note-wide language order. That choice can disambiguate the next group in the section.
  const ready = offers.filter(o => byGroup.get(o.side.group).length === 1 && gap(o.side, o.match.chinese) === 1);
  function accept({ side, match }) {
    if (!byGroup.has(side.group) || match.chinese.lang) return false;
    pairBodies(side, match);
    byGroup.delete(side.group);
    return true;
  }
  for (const offer of ready) {
    if (!accept(offer)) continue;
    for (const chinese of offer.side.neighbors) {
      if (!chinese.lang) continue;
      for (const group of byChinese.get(chinese) ?? []) {
        const available = byGroup.get(group)?.filter(o => !o.match.chinese.lang);
        if (available?.length === 1) ready.push(available[0]);
      }
    }
  }
  offers.forEach(accept);
}

function readingPlan(source) {
  if (!source || (!possibleMarker.test(source) && !han.test(source))) return null;
  const plan = scan(source);
  if (!plan) return null;
  const { groups, blocks } = plan;
  const sides = groups.filter(g => g.blocks.length).flatMap(group => [-1, 1].map(direction => ({
    group, direction, neighbors: adjacentBlocks(blocks, group, direction),
  })));
  const titles = sides.flatMap(side => {
    const match = titleMatch(side);
    return match ? [{ side, match }] : [];
  });
  const preferred = preferredDirection(blocks, titles);
  for (const { match } of titles.sort((a, b) => score(b.side, b.match.chinese, preferred) - score(a.side, a.match.chinese, preferred))) {
    if (!match.english.lang && !match.chinese.lang) pairTitles(match.english, match.chinese);
  }
  pairUnmarkedTitles(plan);
  const bodies = sides.flatMap(side => {
    const match = bodyMatch(side);
    if (!match) return [];
    // Keep the prose beside a heading/caption when both were written in the same marker.
    const sameSideAsTitle = side.neighbors.some(b => b.pair !== undefined &&
      side.group.blocks.some(other => other.pair === b.pair));
    return [{ side, match, score: score(side, match.chinese, preferred) + (sameSideAsTitle ? 12 : 0) }];
  });
  pairBodyOffers(bodies);
  return groups.length || blocks.some(b => b.lang) ? plan : null;
}

module.exports = { readingPlan, visibleWords, key, possibleMarker };
