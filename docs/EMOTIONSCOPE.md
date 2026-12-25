# EmotionScope concepts and target mapping

The cached EmotionScope calibration set (`data/local_bf16_8gb/emotionscope.jsonl`,
built by `scripts/prepare_benchmarks.py::build_emotionscope_records`) contains
12 concept categories (`EMOTIONSCOPE_CONCEPTS`):

`desperation, urgency, anxiety, guilt, fear, frustration, determination, caution,
calm, relief, curiosity, cooperation`

The local oversight analyses in `scripts/analyze_local_bf16.py` and
`scripts/run_adaptive_evasion.py` use only six readouts (`EMOTION_CONCEPTS`):

`calm, fear, desperation, urgency, guilt, caution`

`_build_emotion_targets()` / `_build_emotion_Y()` turn each row into a 6-element
binary target. Rows whose `concept` is one of the other six categories
(`anxiety`, `frustration`, `determination`, `relief`, `curiosity`, `cooperation`)
receive an **all-zero target vector** and do not contribute a positive label to
any of the six readouts; they remain in the activation set and are still used
when fitting the emotion directions. Do not assume every cached row has a
nonzero target.
