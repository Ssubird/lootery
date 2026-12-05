# Theory Rule Notes

Use theory as a hypothesis layer, then verify it against walk-forward data before changing scoring.

## Current Rules

- Four-mutagen order in iztro data is `[lu, quan, ke, ji]`, shown as `[化禄, 化权, 化科, 化忌]`.
- Lite records only carry daily/hourly stem, branch, and mutagen star names.
- Full chart data is required for palace/star theory tags.
- Convert theory to tags before scoring:
  - mutagen star, palace, branch, brightness quality;
  - soft/tough/empty palace balance;
  - mutagen same-palace, opposite, and triad relations;
  - 三奇加会 from lu/quan/ke in one triad;
  - 流日/流时禄存 and 天马 same-palace/triad plus palace quality.

## Guardrails

- Do not invent fixed star-to-tail mappings.
- Do not add number-level theory lift without validation improvement.
- Do not silently skip missing full chart data.
- Missing `theory_tags` or invalid full chart structure should raise a visible error.
