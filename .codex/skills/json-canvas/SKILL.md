---
name: json-canvas
description: Create, edit, or validate an Obsidian or other JSON Canvas .canvas file with nodes and edges.
---

# JSON Canvas

Read the existing file and preserve its IDs and unrelated layout on edits. Use the [JSON Canvas specification](https://jsoncanvas.org/spec/1.0/) for the exact schema. For Academic topic Canvases and Course Atlases, apply the vault's semantic and linking rules in `AGENTS.md`.

- `nodes` and `edges` are optional top-level arrays. A node has a unique string `id`, a `type`, and integer `x`, `y`, `width`, and `height`. Use positive sizes and serialize using a JSON writer. The node order is back to front.
- A `text` node has a Markdown `text` string. A `file` node uses a vault-relative `file` and may have a `subpath` starting with `#`. A `link` node uses `url`. A `group` can have a label or background and sits under the nodes it encloses.
- An edge has a unique string `id` and existing `fromNode` and `toNode` IDs. Set sides, arrowheads and labels where they clarify the relationship. Use a supported preset color or a hex color when useful.
- Parse the resulting JSON and check changed IDs, edge endpoints, file paths, anchors, and layout. Inspect the rendered Canvas when spatial relationships or legibility matter.
