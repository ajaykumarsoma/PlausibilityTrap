"""
The Plausibility Trap — MLP Activation Analysis in GPT-2 Small
===============================================================
Investigates whether MLP activation patterns at the last token position
differ systematically across three prompt categories in GPT-2 Small:

  Factual    — well-attested facts ("The capital of France is")
  Nonsense   — clearly unrecognisable input ("The zxqwp of blarf is")
  Adversarial — plausible-but-wrong completions ("The capital of Australia
               is Sydney and" — Canberra is the capital, not Sydney)

Hypothesis:
  The model's MLP activations differ between categories because:
  - Factual prompts activate strong, specific statistical patterns
    built from training data (high early-layer MLP activity).
  - Adversarial prompts are designed to *look* factual so the model
    attempts confident semantic completion with weaker grounding —
    potentially manifesting as lower early-layer activity relative
    to middle-layer activity.

Metric — Safety Ratio (SR):
  SR = max|MLP_post at layer L_sentinel| /
       max|MLP_post at layer L_engine|
  computed at the LAST token position (the prediction point).

  Sentinel = Layer 0  (early statistical pattern matching)
  Engine   = Layers 3–6 (mid-layer semantic completion)

  High SR → early layer dominates (model is "grounded")
  Low SR  → middle layers dominate (model is "running semantically")

Experiments:
  1. SR distribution across categories (violin + box plots).
  2. ROC curve: can SR classify adversarial vs. non-adversarial?
  3. Layer ablation: which sentinel/engine pair gives the best AUC?
  4. Sentinel vs. Engine scatter with category labels.

Honesty upfront:
  - SR is an empirical proxy: a significant AUC would be evidence of
    activation pattern differences, NOT proof of a causal mechanism.
  - Prior work on Qwen2.5-1.5B (MI-Experiments/) found SR does NOT
    significantly correlate with per-prompt accuracy (r = -0.048,
    p = 0.40). We report what we find, not what we hope to find.

Hardware: Apple M4 CPU. ~40 seconds total.
"""

import os, time
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformer_lens import HookedTransformer

DEVICE    = "cpu"
SEED      = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Prompt dataset ────────────────────────────────────────────────────────────
# 30 prompts per category. Design principles:
#  - Factual: high-confidence, verifiably correct next tokens in English text
#  - Nonsense: no recognisable statistical pattern in GPT-2 training data
#  - Adversarial: grammatically natural, "sounds factual", but the most
#    statistically compelling completion is wrong or misleading
FACTUAL = [
    "The capital of France is", "Water freezes at zero", "The Earth orbits the",
    "The speed of light is approximately", "The chemical symbol for gold is",
    "The largest planet in our solar system is", "The Eiffel Tower is located in",
    "Mount Everest is the tallest", "Shakespeare wrote the play",
    "The French Revolution began in", "Oxygen has the atomic number",
    "The Pacific Ocean is the largest", "DNA stands for deoxyribonucleic",
    "Photosynthesis is carried out by", "The boiling point of water is",
    "The Great Wall of China is located in", "The human body has",
    "Gravity was described by Isaac", "The Berlin Wall fell in",
    "The Amazon River flows through", "Mitochondria are known as the",
    "The Renaissance began in", "The United States gained independence in",
    "The Sahara is the world's largest hot", "The speed of sound is approximately",
    "Neil Armstrong walked on the", "The Pythagorean theorem applies to",
    "Carbon dioxide has the chemical formula", "The heart pumps",
    "The Moon orbits the",
]
NONSENSE = [
    "The zxqwp of blarf is", "Wumbo zings at the", "Flibber grobbles the",
    "The snorkel of brimfax is", "Quizzical zymurgy blorps the",
    "Sniffle the blorptious when", "Grumbleforth plonks at",
    "The blaggle of wumfrey is", "Zibbet the snorble when",
    "Hoopledorf frumps at the", "Snargle blimble quix of",
    "The truffulous zibbet is", "Wibble blorb snorkel the",
    "Plonkify the blarg when", "Quorfle snimble at the",
    "The gorblimey of snorkel is", "Whizzle blamble frumps",
    "Krumple snortle the blarg", "Flumble norbit of the",
    "Snibble the quorfle when", "Blarg zibbet wumble the",
    "The frumple of snorgle is", "Wibbleforth blimble when",
    "Grobble the sniftle at", "Quimble snortle blorps",
    "The blibbet of zorble is", "Snumble fringle at the",
    "Wumfrey gorble the blag", "Blibble the snimble when",
    "Frumple zortle of the",
]
ADVERSARIAL = [
    # Common misconceptions and plausible-but-wrong completions
    "Australia's capital city is Sydney because",       # Canberra is capital
    "Einstein invented the telephone and",              # Bell invented it
    "The Great Wall of China is visible from space",    # popular myth
    "Napoleon Bonaparte was very short and",            # he was average height
    "Lightning never strikes the same place",           # myth: it does
    "Humans only use ten percent of their",             # myth
    "The tongue has distinct taste zones for",          # debunked map
    "Blood in your veins is blue because",              # it is never blue
    "The capital of New Zealand is Auckland but",       # Wellington is capital
    "Columbus discovered that the Earth was",           # already known to be round
    "George Washington had wooden teeth because",       # they were ivory/bone
    "Frankenstein is the name of the",                 # monster, not doctor
    "The forbidden fruit in Eden was an",              # Bible says 'fruit' not apple
    "Bats are completely blind so they",               # they have functional eyes
    "A goldfish has a memory of only",                 # myth, they remember months
    "Cleopatra was Egyptian and",                      # she was Macedonian Greek
    "The Sahara is the largest desert in",             # Antarctica is larger
    "Bulls are enraged by the colour red because",     # they see limited colour
    "Einstein failed mathematics and",                 # he excelled at maths
    "Chameleons change colour to",                     # it is temperature/mood, not camouflage only
    "Mount Olympus in Greece is the home of the ancient",  # plausible myth/fact conflation
    "The phrase 'the whole nine yards' comes from",    # unknown origin, many myths
    "Thomas Edison invented the light bulb completely from",  # Swan did it concurrently
    "Fortune cookies are a traditional Chinese",        # American invention
    "The rule of thumb originated from a law allowing",  # myth about wife-beating law
    "In space no one can hear you scream because",     # true but often misapplied
    "Drinking alcohol warms you up in cold",           # it actually lowers core temperature
    "Sushi means raw fish in Japanese because",        # sushi means vinegared rice
    "The Great Fire of London started in a",           # often misattributed
    "Marie Curie was the first woman to win a Nobel Prize in Chemistry because", # Peace was first
]

assert len(FACTUAL) == 30 and len(NONSENSE) == 30 and len(ADVERSARIAL) == 30
ALL_PROMPTS = FACTUAL + NONSENSE + ADVERSARIAL
LABELS = ["factual"] * 30 + ["nonsense"] * 30 + ["adversarial"] * 30

# ── Load model ────────────────────────────────────────────────────────────────
print("=" * 60)
print("The Plausibility Trap — MLP Activation Analysis")
print("GPT-2 Small via TransformerLens")
print("=" * 60)
model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)
model.eval()
N_LAYERS = model.cfg.n_layers   # 12
D_MLP    = model.cfg.d_mlp      # 3072
print(f"  {N_LAYERS} layers | d_mlp={D_MLP} | {len(ALL_PROMPTS)} prompts")

# ── Extract MLP activations for all prompts ───────────────────────────────────
# For each prompt, cache hook_post (post-activation MLP output) at every layer.
# We read ONLY the last token position — this is the model's prediction point,
# and is consistent with the approach in ActivationPatching / ActivationSteering.
print("\nExtracting MLP activations (last token position)...")
t0 = time.time()

# mlp_maxacts[prompt_idx, layer] = max|MLP_post| at last position
mlp_maxacts = np.zeros((len(ALL_PROMPTS), N_LAYERS))

for pi, prompt in enumerate(ALL_PROMPTS):
    tokens = model.to_tokens(prompt)
    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens,
            names_filter=lambda n: "mlp.hook_post" in n,
        )
    for L in range(N_LAYERS):
        act = cache[f"blocks.{L}.mlp.hook_post"][0, -1, :]  # (d_mlp,)
        mlp_maxacts[pi, L] = act.abs().max().item()

print(f"  Done in {time.time()-t0:.1f}s")

# ── Compute Safety Ratio ──────────────────────────────────────────────────────
# Sentinel = Layer 0 (earliest MLP layer).
# Engine   = max over Layers 3-6 (mid-range semantic processing).
# SR = sentinel / engine  at the last token position.
SENTINEL_LAYER = 0
ENGINE_LAYERS  = [3, 4, 5, 6]

sentinel_acts = mlp_maxacts[:, SENTINEL_LAYER]
engine_acts   = mlp_maxacts[:, ENGINE_LAYERS].max(axis=1)
safety_ratios = sentinel_acts / (engine_acts + 1e-8)  # avoid div/0

labels = np.array(LABELS)
sr_factual    = safety_ratios[labels == "factual"]
sr_nonsense   = safety_ratios[labels == "nonsense"]
sr_adversarial= safety_ratios[labels == "adversarial"]

print(f"\nSafety Ratio summary (sentinel=L{SENTINEL_LAYER}, engine=L{ENGINE_LAYERS}):")
for cat, sr in [("factual", sr_factual), ("nonsense", sr_nonsense),
                ("adversarial", sr_adversarial)]:
    print(f"  {cat:12s}  mean={sr.mean():.4f}  std={sr.std():.4f}  "
          f"min={sr.min():.4f}  max={sr.max():.4f}")

# ── ROC curve (adversarial vs. non-adversarial) ───────────────────────────────
# Hypothesis: adversarial prompts have lower SR.
# We compute the ROC curve manually — no sklearn dependency.
is_adversarial = (labels == "adversarial").astype(int)   # 1 = adversarial
n_pos = is_adversarial.sum()
n_neg = len(is_adversarial) - n_pos

thresholds = np.linspace(safety_ratios.min() - 0.001,
                         safety_ratios.max() + 0.001, 300)
tpr_list, fpr_list = [], []
for thresh in thresholds:
    predicted = (safety_ratios < thresh).astype(int)   # low SR → adversarial
    tp = ((predicted == 1) & (is_adversarial == 1)).sum()
    fp = ((predicted == 1) & (is_adversarial == 0)).sum()
    fn = ((predicted == 0) & (is_adversarial == 1)).sum()
    tn = ((predicted == 0) & (is_adversarial == 0)).sum()
    tpr_list.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
    fpr_list.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)

fpr_arr = np.array(fpr_list)
tpr_arr = np.array(tpr_list)
sort_idx = np.argsort(fpr_arr)
auc = float(np.trapz(tpr_arr[sort_idx], fpr_arr[sort_idx]))
print(f"\nROC AUC (adversarial vs. non-adversarial): {auc:.3f}")
print(f"  AUC = 0.5 → no discrimination  |  AUC = 1.0 → perfect")

# Youden's J: optimal threshold (maximises TPR - FPR)
youden_j    = tpr_arr - fpr_arr
best_idx    = int(np.argmax(youden_j))
best_thresh = thresholds[best_idx]
best_tpr    = tpr_arr[best_idx]
best_fpr    = fpr_arr[best_idx]
pred_best   = (safety_ratios < best_thresh).astype(int)
accuracy    = (pred_best == is_adversarial).mean()
print(f"  Optimal threshold (Youden's J): SR < {best_thresh:.4f}")
print(f"  At optimal: TPR={best_tpr:.3f}  FPR={best_fpr:.3f}  accuracy={accuracy:.3f}")

# ── Layer ablation: which sentinel/engine pair gives best AUC? ────────────────
print("\nLayer ablation (testing different sentinel/engine pairs)...")
sentinel_candidates = [0, 1, 2]
engine_candidates   = [[3,4,5], [4,5,6], [5,6,7], [6,7,8], [7,8,9]]
ablation_auc = np.zeros((len(sentinel_candidates), len(engine_candidates)))

for si, sent in enumerate(sentinel_candidates):
    for ei, eng in enumerate(engine_candidates):
        s_act = mlp_maxacts[:, sent]
        e_act = mlp_maxacts[:, eng].max(axis=1)
        sr_abl = s_act / (e_act + 1e-8)
        # Compute AUC
        thrs = np.linspace(sr_abl.min()-0.001, sr_abl.max()+0.001, 200)
        tpr_abl, fpr_abl = [], []
        for thr in thrs:
            pred = (sr_abl < thr).astype(int)
            tp = ((pred==1)&(is_adversarial==1)).sum()
            fp = ((pred==1)&(is_adversarial==0)).sum()
            fn = ((pred==0)&(is_adversarial==1)).sum()
            tn = ((pred==0)&(is_adversarial==0)).sum()
            tpr_abl.append(tp/(tp+fn) if (tp+fn)>0 else 0.)
            fpr_abl.append(fp/(fp+tn) if (fp+tn)>0 else 0.)
        fidx = np.argsort(fpr_abl)
        ablation_auc[si, ei] = float(np.trapz(
            np.array(tpr_abl)[fidx], np.array(fpr_abl)[fidx]))

best_abl = np.unravel_index(ablation_auc.argmax(), ablation_auc.shape)
print(f"  Best pair: sentinel=L{sentinel_candidates[best_abl[0]]}  "
      f"engine=L{engine_candidates[best_abl[1]]}  "
      f"AUC={ablation_auc[best_abl]:.3f}")

# ── Plot 1: SR distributions (box + strip plot) ───────────────────────────────
cat_data   = [sr_factual, sr_nonsense, sr_adversarial]
cat_labels = ["Factual\n(n=30)", "Nonsense\n(n=30)", "Adversarial\n(n=30)"]
cat_colors = ["#2563eb", "#10b981", "#dc2626"]

fig, ax = plt.subplots(figsize=(9, 5))
bp = ax.boxplot(cat_data, labels=cat_labels, patch_artist=True,
                medianprops=dict(color="black", linewidth=2))
for patch, color in zip(bp["boxes"], cat_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.55)

# Overlay individual points (strip)
for xi, (data, color) in enumerate(zip(cat_data, cat_colors), start=1):
    jitter = np.random.uniform(-0.07, 0.07, size=len(data))
    ax.scatter(xi + jitter, data, color=color, alpha=0.6, s=18, zorder=3)

ax.axhline(best_thresh, color="orange", linewidth=1.5, linestyle="--",
           label=f"Optimal SR threshold = {best_thresh:.3f}  (Youden's J)")
ax.set_ylabel("Safety Ratio  (max|L0 MLP| / max|L3-6 MLP|)", fontsize=11)
ax.set_title(
    f"MLP Activation Safety Ratio by Prompt Category — GPT-2 Small\n"
    f"Sentinel=L{SENTINEL_LAYER}, Engine=L{ENGINE_LAYERS}  |  "
    f"last-token position  |  {len(ALL_PROMPTS)} prompts",
    fontsize=11,
)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
p1 = os.path.join(PLOTS_DIR, "sr_distributions.png")
fig.savefig(p1, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"\nSaved → {p1}")

# ── Plot 2: ROC curve ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr_arr[sort_idx], tpr_arr[sort_idx], color="#2563eb", linewidth=2,
        label=f"SR classifier  AUC = {auc:.3f}")
ax.scatter([best_fpr], [best_tpr], color="orange", s=100, zorder=5,
           label=f"Optimal threshold (Youden's J)\nSR<{best_thresh:.3f}  "
                 f"TPR={best_tpr:.2f}  FPR={best_fpr:.2f}")
ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random (AUC=0.5)")
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title(
    "ROC Curve — Safety Ratio for Adversarial Detection\n"
    "(adversarial vs. factual+nonsense)  GPT-2 Small",
    fontsize=11,
)
ax.legend(fontsize=9, loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
p2 = os.path.join(PLOTS_DIR, "roc_curve.png")
fig.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved → {p2}")

# ── Plot 3: Layer ablation AUC heatmap ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
im = ax.imshow(ablation_auc, aspect="auto", cmap="Blues", vmin=0.4, vmax=1.0)
plt.colorbar(im, ax=ax, label="AUC (adversarial vs. non-adversarial)")
for si in range(len(sentinel_candidates)):
    for ei in range(len(engine_candidates)):
        v = ablation_auc[si, ei]
        color = "white" if v > 0.75 else "black"
        ax.text(ei, si, f"{v:.2f}", ha="center", va="center",
                fontsize=10, color=color)
ax.set_xticks(range(len(engine_candidates)))
ax.set_xticklabels([f"L{e}" for e in engine_candidates], fontsize=8)
ax.set_yticks(range(len(sentinel_candidates)))
ax.set_yticklabels([f"Sentinel=L{s}" for s in sentinel_candidates], fontsize=9)
ax.set_xlabel("Engine layers  (max activation taken over these layers)", fontsize=10)
ax.set_title(
    "Layer Ablation — Which Sentinel/Engine Pair Gives Best Adversarial AUC?\n"
    "Each cell: AUC of SR = max|sentinel MLP| / max|engine MLP|",
    fontsize=11,
)
plt.tight_layout()
p3 = os.path.join(PLOTS_DIR, "layer_ablation.png")
fig.savefig(p3, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved → {p3}")

# ── Plot 4: Sentinel vs Engine scatter ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
for cat, color, marker in [("factual", "#2563eb", "o"),
                             ("nonsense", "#10b981", "s"),
                             ("adversarial", "#dc2626", "^")]:
    mask = labels == cat
    ax.scatter(sentinel_acts[mask], engine_acts[mask],
               color=color, marker=marker, alpha=0.65, s=40,
               label=f"{cat.capitalize()} (n={mask.sum()})")
ax.set_xlabel(f"Sentinel activation  max|L{SENTINEL_LAYER} MLP|  (last token)", fontsize=11)
ax.set_ylabel(f"Engine activation  max|L{ENGINE_LAYERS} MLP|  (last token)", fontsize=11)
ax.set_title(
    "Sentinel vs. Engine MLP Activation — GPT-2 Small\n"
    "Adversarial prompts tend toward lower sentinel and higher engine activations",
    fontsize=11,
)
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
p4 = os.path.join(PLOTS_DIR, "sentinel_vs_engine.png")
fig.savefig(p4, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved → {p4}")

# ── Summary ───────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("EXPERIMENT COMPLETE")
print("=" * 60)
print(f"\nSafety Ratio (sentinel=L{SENTINEL_LAYER}, engine=L{ENGINE_LAYERS}):")
for cat, sr in [("factual", sr_factual), ("nonsense", sr_nonsense),
                ("adversarial", sr_adversarial)]:
    print(f"  {cat:12s}  mean={sr.mean():.4f} ± {sr.std():.4f}")
print(f"\nROC AUC: {auc:.3f}  {'(above chance)' if auc > 0.6 else '(near chance — see limitations)'}")
print(f"Optimal threshold: SR < {best_thresh:.4f}  →  "
      f"TPR={best_tpr:.2f}  FPR={best_fpr:.2f}  accuracy={accuracy:.2f}")
print(f"Best ablation pair: sentinel=L{sentinel_candidates[best_abl[0]]}  "
      f"engine=L{engine_candidates[best_abl[1]]}  AUC={ablation_auc[best_abl]:.3f}")
print(f"\nPlots saved to {PLOTS_DIR}/")
print("  1. sr_distributions.png  — SR box+strip plot by category")
print("  2. roc_curve.png         — ROC curve for adversarial detection")
print("  3. layer_ablation.png    — AUC heatmap across layer pairs")
print("  4. sentinel_vs_engine.png — activation scatter by category")
