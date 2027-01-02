# Phase 8.6 original curriculum expansion
The 264 new short question/answer cards and 44 benchmark prompts are original
AI-assisted educational examples supplied for this project under CC0-1.0
(https://creativecommons.org/publicdomain/zero/1.0/). No third-party dataset,
book, recording, scraped website or private data was copied or downloaded.
The original source SHA-256 is pinned in sources.json. "reviewed" is the
existing manifest opt-in field; the material has been checked structurally
and against the existing exact prompts, but not independently human fact-checked.
Review before use.

There are 24 cards per category: 16 train, 4 validation, 4 test. Combined
with Phase 8.5, the default balanced mix has 616 rows (440/88/88).
The new 44 public benchmark cases (22 dev, 22 final) separate exact responses
from heuristic keyword screens. They are never training input. Split assignment
and exact-prompt deduplication do not guarantee semantic independence or lack
of pretraining overlap. Keep the final split reserved.

The planned 14,000 genuinely diversified examples remain a future data
acquisition and human review target. This expansion deliberately avoids
inflating the count with thousands of near-identical templates.
