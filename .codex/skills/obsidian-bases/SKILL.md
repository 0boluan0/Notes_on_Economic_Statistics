---
name: obsidian-bases
description: Create, edit, or validate Obsidian Bases in a .base file or a Markdown base block.
---

# Obsidian Bases

Use the current [Bases syntax](https://obsidian.md/help/bases/syntax), [functions](https://obsidian.md/help/bases/functions), and [view configuration](https://obsidian.md/help/bases/views) for the properties and operations the task needs. Check the nearest working Base and actual note properties before designing a new filter or formula.

```yaml
filters:
  and:
    - 'file.inFolder("Reading")'
    - 'note.status == "active"'
views:
  - type: table
    name: Current reading
    order:
      - file.name
      - note.status
```

Global and per-view filters combine with AND. `note.*` reads frontmatter, `file.*` reads file metadata, and `formula.*` reads defined formulas. Verify how expressions handle absent properties and their actual types, especially links, dates and lists. Quote expression strings when needed by YAML.

In Academic, Base views project canonical data. Preserve the property owners and follow the vault's `AGENTS.md`. Parse the YAML, check referenced properties, and compare representative included and excluded records in Obsidian when available.
