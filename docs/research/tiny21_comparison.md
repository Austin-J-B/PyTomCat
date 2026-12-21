# Tiny 2.1 and the CCC research model

Reference: [Tiny 2.1 repository](https://github.com/WollyMonjac/Tiny-2.1),
its [technical readme](https://github.com/WollyMonjac/Tiny-2.1/blob/main/README.TXT),
and [inference source](https://github.com/WollyMonjac/Tiny-2.1/blob/main/TINY.C).
The GitHub connector did not work; these public files were inspected directly.
The repository's claims have not been independently reproduced.

Tiny 2.1 is a real, extremely small causal transformer: the readme reports
367,000 parameters, four layers, width 96, a 128-character context and a
roughly 380 KB, row-wise 8-bit weight file. The source uses character tokens,
RMS-style normalization, learned position embeddings, ReLU feed-forward layers,
and cached attention keys/values that are also stored as bytes with scales.
Matrix accumulation and scaling use floating point; this is not an entirely
integer network. Its 97-token alphabet covers printable ASCII and a few control
tokens; the input cleanup discards non-ASCII, so it cannot directly represent
CCC's Unicode or server-specific emoji.

The readme says it was trained on about 3,500 facts expressed in many question
wordings. It reports about 61% on 780 unseen-wording/combinations and about 90%
on familiar wording, while acknowledging confident mistakes. Those are the
author's reported results; the question set, split construction, and evaluation
were not independently verified. The readme mentions a `TRAINKIT` zip, but a
training generator or dataset was not visible in the examined repository tree.
We cannot establish its data volume, full training recipe, or comparable
held-out performance from the published files inspected here. No license file
was visible in that tree; review permissions before reusing its code or weights.

This is narrower supervision than the first CCC generative pilot: Tiny receives
many examples of questions paired with their intended answers. Our initial
CCC model mostly predicts messages from weak channel neighbors, with no
established reply links. Tiny's results support testing task-shaped supervision
and compact inference; they do not demonstrate that any 367K model can carry
on arbitrary conversation, understand dates/stations, or safely write a
checklist. The original generator's 1.24M parameters and 128 *subword-token*
window are not directly comparable to Tiny's 367K parameters and 128
*characters*. Our current model is float32 and its standalone Python/PyTorch
overhead dwarfs the weight file. The modern research implementation now has a
KV cache, but its measured Windows timings, accuracy and memory cannot be
compared directly with a DOS machine or the claimed 380 KB file.

Tiny offers a deterministic decoding setting; the first CCC samples used
temperature 0.8 and top-k sampling. As a small check, the 8,000-step CCC model
was also run greedily on the six previously exposed synthetic prompts. An
independent agent judged all six responses incoherent and repetitive, and all
hit the 80-token cap. This tiny sample suggests that simply turning down
sampling randomness does not produce useful dialogue; it is not a broad
decoding benchmark.

An experiment should compare a meaningfully supervised model against a
CCC-pretrained model on independently reviewed, chronological CCC tasks.
Use genuinely human-authored examples or a data source whose model/service
terms permit the intended use. Tiny's attribution to a particular AI model is
not authorization to reuse another provider's outputs; see
[synthetic pilot provenance](ccc_synthetic_pilot_hold.md). Quantization,
smaller runtime implementations, and distillation may be useful only after a
candidate actually demonstrates useful behavior; each requires separate
accuracy and deployment measurements.
