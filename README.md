# PlausibilityTrap

**MLP activation analysis of factual, nonsense, and adversarial prompts in GPT-2 Small — an honest replication attempt of a "Safety Ratio" hallucination-detection hypothesis.**

---

## The Question

Prior work in this lab (`MI-Experiments/`) proposed a **Safety Ratio** (SR) metric:

```
SR = max|MLP_post at Layer 0| / max|MLP_post at Layers 2–4|
```

The idea: early-layer MLP activations capture statistical "grounding" in training data. If a prompt is adversarially plausible (sounds factual but leads to a wrong completion), the model might "skip" grounding and jump straight to confident semantic completion — showing up as a **low SR**.

The MI-Experiments study on **Qwen2.5-1.5B-Instruct** claimed **98% adversarial detection accuracy** using an SR threshold.

This project asks: **does the hypothesis replicate on GPT-2 Small with a clean experimental design?**

---

## Method

- **Model:** GPT-2 Small (117M parameters) via TransformerLens
- **Activation point:** last token position — the model's prediction point
- **Hook:** `blocks.{L}.mlp.hook_post` (post-GeLU MLP activations)
- **Metric:** `SR = max|L0 MLP| / max|L3–6 MLP|` at last token
- **Prompt categories (30 each, 90 total):**
  - **Factual** — well-attested facts with clear correct completions
  - **Nonsense** — invented words with no statistical signal in GPT-2 training data
  - **Adversarial** — common misconceptions that *sound* factual (e.g. "Australia's capital city is Sydney because…")
- **Evaluation:** ROC curve + AUC (no threshold calibration on test set), layer ablation across 15 sentinel/engine combinations

---

## Results

| Category | Mean SR | Std |
|----------|---------|-----|
| Factual | 1.600 | 0.445 |
| Nonsense | 1.645 | 0.291 |
| Adversarial | 1.669 | 0.352 |

**ROC AUC (adversarial vs. non-adversarial): 0.470**

The three categories are statistically indistinguishable by SR. AUC of 0.470 is *below* chance — the metric provides essentially zero discrimination.

The best layer ablation pair (Sentinel=L2, Engine=L[5,6,7]) achieves AUC=0.523, still barely above chance and not practically meaningful.

### Plots

| Plot | What it shows |
|------|---------------|
| `plots/sr_distributions.png` | Box + strip plot — nearly identical SR across all three categories |
| `plots/roc_curve.png` | ROC curve hugging the diagonal — AUC ≈ 0.47 |
| `plots/layer_ablation.png` | 3×5 AUC heatmap — no layer pair shows strong signal |
| `plots/sentinel_vs_engine.png` | Scatter of sentinel vs engine activations, coloured by category — categories fully overlap |

---

## Why the MI-Experiments Result Doesn't Replicate

1. **Different model architecture.** Qwen2.5-1.5B-Instruct is an instruction-tuned model trained with RLHF. Its MLP activations have fundamentally different statistical properties from GPT-2 Small's raw pre-training activations. A metric that discriminates in one architecture is not guaranteed to transfer.

2. **Threshold overfitting.** The 98% detection claim used an SR threshold of 0.322 derived from and evaluated on the *same* 300 prompts — no held-out test set. This is a classic in-sample optimism problem. The ROC AUC approach used here (evaluating the full threshold-performance curve) avoids this.

3. **Different hook points.** The prior work used `mlp.hook_post` maximum across *all* token positions and all neurons globally. This is sensitive to outlier activations in earlier positions. This experiment uses only the last token position — more principled for next-token prediction tasks.

4. **GPT-2 Small is small.** At 117M parameters, GPT-2 Small's early and mid-layer MLPs may not be sufficiently specialised to produce the grounding/semantic processing split the hypothesis assumes. Larger models with clearer circuit structure may be needed.

---

## What This Result *Does* Tell Us

- The Safety Ratio, in its current form, is **not a robust adversarial detector** across model families or experimental designs.
- The Qwen2.5 result should be treated with significant skepticism until replicated on held-out data across multiple model families.
- The null result is *informative* — it constrains what the metric can and cannot do.
- A metric that measures activation ratios between two arbitrarily chosen layer groups, without causal validation, is a correlational probe at best.

---

## Limitations

- **No causal validation.** SR is a correlational proxy. A significant AUC would be evidence of activation pattern differences, not evidence that those differences *cause* different hallucination rates.
- **"Adversarial" is a human label.** GPT-2 Small has no concept of truth or falsehood. The adversarial prompts are adversarial to a *human* fact-checker, not necessarily to the model's internal representations.
- **90 prompts is small.** Even a well-powered AUC estimate needs hundreds of samples. Results should be treated as exploratory.
- **Max activation is fragile.** A single outlier neuron can dominate the max. Norm-based or mean-based aggregations may be more robust — this is left for future work.

---

## Connection to the Portfolio

This experiment closes a specific loop: the portfolio demonstrates **what honesty looks like at every scale**. Earlier projects corrected overclaims in the phase diagram visualisation (ToyModelsOfSuperposition) and the norm terminology (ToyModelsOfSuperposition). This project applies the same discipline to a *hypothesis* — one that came with "98% accuracy" and "ICLR 2027" labels.

The null result is the result. Reporting it correctly is the contribution.

---

## Reproducing

```bash
# From repo root, with venv active:
pip install transformer-lens matplotlib numpy
python PlausibilityTrap/experiment.py
# Runtime: ~40 seconds on Apple M4 CPU
```

---

## References

- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits.* Anthropic.
- Geva et al. (2021). *Transformer Feed-Forward Layers Are Key-Value Memories.* EMNLP 2021.
- Nostalgebraist (2020). *Interpreting GPT: the logit lens.* LessWrong.
- Turner et al. (2023). *Activation Addition: Steering Language Models Without Optimisation.* arXiv.
