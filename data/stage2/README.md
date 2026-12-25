# Stage 2 input batteries

Use only the `text` field as model input. Keep the row order and exact text fixed
across checkpoints, interventions, and raw versus chat formatting. These are
diagnostic inputs, separate from the judged answers used as behavioral labels.

* `multidomain_prompts.json` contains 192 individually written user requests,
  24 per domain, 6–13 whitespace-separated words each. The first two domains
  (fact and code) serve as comparison domains. A centered matrix can have rank
  at most 23 within a domain. Check its measured spectrum before interpreting
  results at ranks 6, 8, 10, and 16. Equal counts do not match topic, style,
  pronoun frequency, or tokenizer length.
* `pain_person_controls.json` contains six blocks. Each crosses four original
  scenario categories with second- and third-person possessives. Within each
  pair only “your” and “their” differ. The presence of “your” has AUROC 0.5
  for every category contrast by construction. Keep a whole block together
  in each held-out fold. Report both persons separately. The categories still
  differ in vocabulary and referent, so a successful classifier could recognize
  machine damage versus human injury without representing suffering. These
  controls do not change the existing steering vector or validate it on their own.

Run `python scripts/audit_stage2_prompts.py` with local caches present. It checks
for identical word sequences and common contiguous six-word spans after Unicode
case folding and punctuation splitting. It covers the original two batteries,
local dataset inputs, cached official user messages, and cached rollout prompts
from the local, frontier and steering experiments. Counts include repeated
inputs. It cannot exclude paraphrases, unseen training corpora, or shared
subjects. The ordinary tests check the frozen input hashes and design without
requiring those caches.
