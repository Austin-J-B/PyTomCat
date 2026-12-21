# Synthetic dialogue pilot: provenance and hold

This experiment is **on hold**. Before checking the relevant terms, a GPT-6
Luna agent authored 120 fictional prompt/response pairs and they were used in
two local fine-tuning experiments on the CCC-only 1.24M generator. One used only
synthetic pairs; the other mixed synthetic pairs and CCC messages equally by
sampled example. An independent Luna agent authored 24 fictional holdout
prompts, and a blinded agent reviewed one generated answer per prompt from each
candidate. No source Discord messages were intentionally submitted to a
third-party model service for this experiment; generated text, which may
reproduce training material, was reviewed by a Luna agent. The original
CCC-only checkpoint was not trained on these pairs.

The local generated training set and its derived checkpoints are marked with a
research hold in ignored cache: do not use them for further training, deployment,
or distribution unless independently authorized under the applicable terms.
The training script refuses to load a dataset in a directory with that hold
marker. Preserve the files locally for provenance. The original CCC-only model
is separate.

The [OpenAI Services Agreement](https://openai.com/policies/services-agreement/)
restricts using output to develop competing models, subject to a defined
exception for certain undistributed categorization/classification models and
other terms. [Anthropic's commercial terms](https://www.anthropic.com/legal/commercial-terms)
also restrict access to build competing products, including competing models,
unless expressly approved. Those documents may not be the user's actual
contract, and whether a narrowly scoped conversational bot is covered depends on
the agreement and circumstances. Calling AI-generated examples “hand crafted”
does not itself determine the answer. This note does not make a legal
determination.

For research provenance only, a single blinded agent judged 0 of 24 responses
coherent or responsive for each of the three candidates. This is a small,
model-authored, model-judged screen, not a human evaluation; its rubrics and
judgments need independent review. The CCC June next-token validation loss rose
from 2.679 for the original model to 3.357 after synthetic-only fine-tuning and
to 2.834 after the mixed run. Lower is better. These are single-seed results and
do not show that synthetic data as a general technique is ineffective.

Potential future sources include genuinely human-authored examples, existing
server data with appropriate permissions, or outputs from a model and service
whose license and actual terms permit the intended use. A candidate example is
[SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct),
whose model card lists Apache 2.0; model licensing and any hosting service's
terms both need checking for the actual workflow. Keep evaluation examples
separate and measure performance on real, independently reviewed CCC messages.
