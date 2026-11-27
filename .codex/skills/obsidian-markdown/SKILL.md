---
name: obsidian-markdown
description: Write or edit Obsidian notes using wikilinks, embeds, callouts, properties, and Obsidian-specific Markdown.
---

# Obsidian Markdown

Read the closest existing note and applicable vault instructions before editing. Preserve unrelated text, properties, heading and block IDs, and live links. For Academic course and atom notes, follow the current bilingual and preservation rules in `AGENTS.md`.

- Write wikilinks as `[[Note]]`, `[[Folder/Note#Heading|Label]]` or `[[Note#^block-id]]`. Add `!` for inline embeds. Use an unambiguous destination and escape a pipe as `\|` inside Markdown tables.
- Use `> [!note] Title` for a callout. Prefix every body line and blank line at the same blockquote level. Add `+` or `-` after the type if it needs folding.
- Keep properties in the opening YAML block, retaining value types, lists and valid quoting. Use vault-relative paths when needed for internal destinations.
- For specific formats, use Obsidian's help on [links](https://obsidian.md/help/links), [embeds](https://obsidian.md/help/embeds), [callouts](https://obsidian.md/help/callouts), [properties](https://obsidian.md/help/properties), and [advanced syntax](https://obsidian.md/help/advanced-syntax). Verify changed links and the relevant reading view if the change depends on Obsidian rendering.
