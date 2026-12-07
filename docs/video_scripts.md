# Video scripts

Required lengths: **demo 3 to 5 minutes**, **walkthrough 5 to 10 minutes**. Aim for about 4 and about 8 minutes so you land safely inside both ranges. Speak in your own words; the bracketed notes say what to show. Numbers below are from your run (`results/summary.md`).

## Demo video (non-technical, no code; target 4 minutes, must be 3 to 5)

**0:00 Problem (45 s).** [Show a clear cervix photo and a blurry one, side by side.]
"Cervical cancer is one of the most preventable cancers, but screening in many places relies on a photo of the cervix taken with a phone-based device during a short visit. If the photo is blurry, too dark, or the opening of the cervix (the os) is hidden, the visit can be wasted, and both clinicians and AI tools can be misled."

**0:45 What the tool does (90 s).** [Open the web app. Upload a usable image, then a limited one, then an unusable one.]
"You upload a photo and in a few seconds it tells you whether it is usable, limited, or unusable, and why. Limited means the os is visible but partly hidden, here by glare. Unusable means you should retake it, here because it is out of focus. For good photos it also marks where the cervix, the os and the red columnar tissue are."

**2:15 What I discovered (60 s).** [Show the comparison table as a simple bar or the 'ViT right, rules wrong' gallery.]
"Guidelines tell people what a good photo needs: sharp, well lit, os visible. I compared a checker built from rules like those with a model that learned only from my labels. The learned model was clearly better: it agreed with my own judgment almost as well as I agree with myself. The written-style rules were too strict, rejecting two out of three good photos over a tiny bit of glare or one sharpness cut-off, while the learned model judged blur and glare more gradually, the way a person does. That suggests written image-quality guidelines need to be more graded than simple pass/fail thresholds."

**3:15 Why it matters and limits (45 s; ends about 4:00).**
"A check like this could run at the moment a photo is taken, so a nurse can retake it while the patient is still there. This is a course research demo trained on about 650 photos I labeled myself, not a medical device."

## Technical walkthrough (target 8 minutes, must be 5 to 10)

**0:00 Goal and pipeline (45 s).** Show the README pipeline diagram. State the research question. Explain the three classes and the os-visibility definition of "limited".

**0:45 Data and labeling (1 min).** Show `labeling/labeler.html` and `guidelines.md`. Sampling from train plus additional sets, perceptual-hash deduplication, the 70/15/15 stratified split, 653 class labels and 377 boxed images, and the blind re-labeling of 50 images (QWK 0.661, 72% exact agreement), which is the ceiling for any model. Explain that synthetic images go only into training.

**1:45 Detector and explicit parameters (1 min 15 s).** Open `src/detect/yolo.py` and `src/features/quality.py`. YOLO11n fine-tuned for three box classes (mAP@0.5: cervix 0.84, os 0.50, columnar 0.56). Walk through two parameters: Laplacian variance for sharpness, and os-glare fraction (bright, low-saturation pixels inside the expanded os box). Then `src/models/rules.py`: thresholds chosen on train only, including whether a missing os means limited or unusable.

**3:00 How the ViT works (1 min 15 s; this earns the architecture item).** Open `src/models/vit.py`.
- The image is cut into 14x14 pixel patches; each patch is linearly projected into a vector, and a learned position embedding is added.
- A CLS token is prepended. Twelve transformer blocks apply multi-head self-attention, so every patch can weigh information from every other patch (for example, glare far from the os versus glare on it), then an MLP.
- DINOv2 was pretrained without labels by self-distillation: a student network learns to match a teacher (a moving average of itself) across different crops of the same image, so it learns general visual features.
- I add two linear heads on the CLS embedding: three quality classes, and ten reason tags with sigmoid outputs.

**4:15 Training choices (45 s).** Open `src/train.py` and `src/data/dataset.py`. Lower backbone learning rate, warm-up plus cosine schedule, mixed precision, gradient clipping, class weights, early stopping on validation QWK. Explain why blur and darkening augmentations are forbidden here (they change the label), and how `degrade.py` turns that into synthetic training data instead.

**5:00 Results (1 min 15 s).** Show the comparison table, the ablation table and the training curves. Fine-tuned ViT QWK 0.588 vs rules 0.388 vs forest 0.556, against my own ceiling of 0.661. Final model: an ensemble of ViT and forest with thresholds tuned on validation, which doubled limited recall (0.18 to 0.41) and cut unusable-accepted-as-usable from 6.2% to 1.5%. Ablations: fine-tuning is the big win (frozen 0.301); the reason head adds +0.05; synthetic data did not help (negative result); cropping was slightly better but within noise. Tradeoff: ViT-B beat ViT-S on validation (0.464 vs 0.378) at the cost of CPU latency (about 275 ms vs much faster for ViT-S), still under half a second per photo.

**6:15 Discovery and errors (1 min 15 s).** SHAP: detector confidence for the cervix matters more than any sharpness or glare measure; the "ViT right, rules wrong" gallery and your themes; concept probes (fine-tuning increased sharpness R² 0.52 to 0.60 and brightness 0.46 to 0.53, but glare over the os is not encoded, which matches the weak limited recall of 0.18); counterfactual sweeps (rules flip at the first mild step, ViT degrades gradually); shortcut tests; and the most confident mistakes with why they are hard.

**7:30 Synergy and close (30 s; ends about 8:00).** How the pieces connect: detector boxes feed the parameters, the parameters make the rules and forest, and their disagreement with the ViT answers the research question. Then name one next step.

# Submission checklist

- [ ] `results/` and `models/` from Kaggle unzipped into the repo; `python scripts/update_readme.py` run
- [ ] README: Improvement Log "why" column, Key Findings, Design Decisions numbers, Space link and video links filled in
- [ ] `results/disagreement_cases.csv` theme column filled in for the disagreement images
- [ ] ATTRIBUTION.md: your own debugging notes added at the TODO
- [ ] All `TODO` comments removed (`grep -rn TODO .`)
- [ ] No stale files: delete `space/`, `work/` and test outputs; keep `tests/make_fake_data.py`
- [ ] Hugging Face Space works when you upload a new photo
- [ ] Both videos uploaded (unlisted is fine) and linked; demo 3:00 to 5:00 and walkthrough 5:00 to 10:00 (check the actual runtimes)
- [ ] Self-assessment: name, NetID, repo link and the three reflection answers filled in; uncheck anything you did not do; saved as .docx
- [ ] Repository is accessible to the graders
