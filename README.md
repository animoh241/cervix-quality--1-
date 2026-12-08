# Cervical Image Quality: Explicit Criteria vs a Learned Model
This is a real-time quality check for phone-based colposcopy photos that labels each image usable, limited or unusable for cervical cancer diagnosis, explains the categorization, and locates the cervix and os. The goal is to alert a provider in real time if a woman's cervix needs to be reimaged. The program compares guideline-style rules, a random forest and a fine-tuned DINOv2 vision transformer, and combines the best two into the final checker.

## What it Does

This project builds a quality check for colposcopy (cervix) photos taken on low-cost mobile devices. Given a photo, it predicts whether the image is **usable** (os fully visible, in focus, well lit), **limited** (os visible but partly hidden by mucus, blood, the speculum, glare, angle or framing) or **unusable** (os not visible, or too blurry or dark), explains why with reason tags such as "blur" or "os hidden", and, for usable images, locates the cervix, the os and the columnar epithelium. The research question is whether explicit, guideline-style quality criteria (sharpness, exposure, glare, color, framing, os visibility) capture what makes an image usable, or whether a vision transformer trained only on my usability labels learns cues those criteria miss. To answer it, the project compares threshold rules, a random forest on the same explicit parameters, and a fine-tuned DINOv2 model, then studies where they disagree with SHAP, Grad-CAM, concept probes and counterfactual degradation sweeps.

## Quick Start

**Try the demo:** https://huggingface.co/spaces/animoh241/cervix-image-quality-checker (upload a cervix photo; research demo only; the first prediction takes about 30 seconds while the models load).

**Run locally with the trained models** (the 343 MB `models/vit_best.pt` is too large for GitHub; it is in the release assets of this repository, or recreate it with `scripts/run_all.py`):

```bash
pip install -r requirements.txt
python app/app.py            # opens the Gradio app at http://127.0.0.1:7860 (add --share for a public link)
```

**Reproduce every result** (GPU recommended; about 45 minutes on a Kaggle T4):

```bash
python scripts/run_all.py --img-dir to_label --labels labeling/labels.csv --boxes labeling/boxes.csv \
    --relabel labeling/relabel.csv --manifest to_label/manifest.csv
python scripts/ensemble.py --img-dir to_label --labels labeling/labels.csv   # ensemble + thresholds (CPU is fine)
python scripts/update_readme.py   # refreshes the Evaluation section below
```

Full step-by-step instructions, including data download and labeling, are in [SETUP.md](SETUP.md).

## Video Links

- **Demo video (non-technical):**  https://youtu.be/bhIOOkRBPLI
- **Technical walkthrough:** https://youtu.be/QRYFLrX_U1Q

## Research Question and Motivation

Visual screening for cervical precancer in low-resource settings increasingly relies on photos taken with phone-based colposcopes. Poor photos (blurry, dark, glare over the os, os hidden by mucus) waste a visit and mislead both clinicians and automated tools; blur has been reported as the most common obstacle to adequate images. Image acquisition guidelines list what a good image needs, but experienced reviewers may also rely on cues nobody has written down.

**Question:** Do explicit image-quality criteria capture what makes a colposcopy image usable, or does a model trained only on usability labels learn additional factors?

This builds on NIH work on [image quality classification for automated visual evaluation of cervical precancer](https://pmc.ncbi.nlm.nih.gov/articles/PMC9614805) (MICCAI 2022 workshop), which combined cervix detection with quality classification. This project adds (1) a three-level scheme defined by os visibility, (2) reason tags, (3) a controlled comparison of explicit criteria against a learned model, and (4) analysis of what the learned model uses that the criteria do not.

## Data and Labeling

- **Source:** images from the [Intel & MobileODT Cervical Cancer Screening](https://www.kaggle.com/c/intel-mobileodt-cervical-cancer-screening) Kaggle competition (mobile colposcope photos). The competition's labels (cervix type) are **not** used; all quality labels are my own.
- **Sampling:** about half from the main training set and half from the noisier "additional" sets, so every quality level is represented. Unreadable files and near-duplicates (perceptual hash distance of 4 or less) were removed; images were resized to a 1024 px maximum side. See `scripts/prepare_labeling_set.py`.
- **Labeling:** I labeled every image with a class and reason tags, and drew cervix, os and columnar-epithelium boxes on a subset, using a purpose-built browser tool (`labeling/labeler.html`) and written guidelines (`labeling/guidelines.md`), with class definitions agreed with my research lab.
- **Consistency check:** at the end of labeling I re-labeled 50 random images blind, in random order. Agreement between the two passes (Evaluation, table 2) is the practical ceiling for any model.
- **Split:** 70% train, 15% validation, 15% test, stratified by class, fixed seed (`results/splits.csv`). Synthetic degraded images are added to **training only**; all evaluation uses real images.

## Approach

```
photo ─► YOLO11n (fine-tuned) ─► cervix / os / columnar boxes ─┬─► explicit parameters ─► A. threshold rules
                                                                │                         └► B. random forest (+ SHAP)
photo ──────────────────────────────────────────────────────────┴─► C. DINOv2 ViT, class head + reason head (+ Grad-CAM)
                                                                    ↓
                                                                    D. hybrid: ViT embedding + explicit parameters
```

1. **Detector:** YOLO11n fine-tuned on my boxes to find the cervix, the os and the columnar epithelium (`src/detect/yolo.py`).
2. **Explicit parameters** (`src/features/quality.py`): sharpness (Laplacian variance, Tenengrad), brightness, dark and saturated fractions, glare (bright, low-saturation pixels), color balance (red/green ratio, Lab), cervix framing, and os visibility (found, confidence, touching the image edge, glare or dark red over the os). This is where "limited" becomes measurable.
3. **A. Threshold rules** (`src/models/rules.py`): guideline-style rules whose thresholds are chosen on the training split only.
4. **B. Random forest** (`src/models/forest.py`) on the same parameters, tuned with 5-fold cross-validation; SHAP explains which parameters matter.
5. **C. Fine-tuned DINOv2 ViT** (`src/models/vit.py`, `src/train.py`; ViT-S/14 and ViT-B/14 compared, ViT-B/14 selected on validation) with two heads: the three-level class (class-weighted cross-entropy) and reason tags (binary cross-entropy). AdamW with a 10x lower backbone learning rate, warm-up plus cosine schedule, mixed precision, gradient clipping, dropout, weight decay and early stopping on validation QWK.
6. **Label-safe augmentation:** blur, darkening and strong color jitter would change the true label, so training uses only flips, small rotations, small crops that keep the os in view, and very mild jitter (`src/data/dataset.py`).
7. **Synthetic degradation** (`src/data/degrade.py`): usable training images are degraded on purpose (severe or mild blur, darkening, overexposure, glare on the os, os pushed to the edge) and labeled by the guideline rules.
8. **Ensemble** (`scripts/ensemble.py`; applied at inference in `src/pipeline.py`): the ViT and forest probabilities are averaged with a weight, and the usable/limited decision thresholds are shifted; both are chosen on the validation split only, then scored once on test. The app's final verdict uses this ensemble.
9. **Columnar epithelium readout (experimental)** (`scripts/columnar_eval.py`): the detector's columnar-epithelium box gives presence (threshold chosen on validation) and an approximate visible extent (columnar box area / cervix box area: small, moderate or extensive). The degree of visible columnar epithelium matters clinically when judging the transformation zone; here it is box-based and reported with its accuracy.
10. **Discovery analysis:** disagreement cases between rules and ViT with Grad-CAM; SHAP; linear concept probes from the ViT embedding to each explicit parameter (pretrained vs fine-tuned); counterfactual sweeps that degrade usable images step by step; and shortcut tests (resolution, JPEG, borders).

## Design Decisions

- **DINOv2 ViT-B over ViT-S (accuracy vs latency):** on validation, ViT-B reached QWK 0.464 against 0.378 for ViT-S at the same settings (and 0.451 for ViT-S at 448 px). The cost is speed: the ViT-B step takes about 275 ms per image on CPU (415 ms for the whole pipeline), against about 35 ms on a T4 GPU. Under half a second on a laptop CPU is still fast enough for a check at capture time, so the accuracy gain was worth it. Self-supervised DINOv2 was chosen over ImageNet-supervised backbones because its features transfer well with few labels; the frozen-backbone run (test QWK 0.30) shows those features alone are not enough, and fine-tuning roughly doubles QWK.
- **Rules and forest alongside the ViT:** rules are transparent and measure physical properties, so they may transfer better across devices; the ViT may be more accurate on this device but is opaque. Comparing them answers the research question rather than just maximizing accuracy.
- **Full image rather than a cervix crop as ViT input:** framing problems (cervix or os at the edge) are part of overall quality, so cropping could hide them. This was decided before testing, so an intentional decision was made not to change this afterwards (even if this would improve testing scores). Ablation run B (crop) actually scored slightly higher on test (QWK 0.616 vs 0.588), but with 98 test images that gap is within noise, and the final model was kept as pre-specified rather than picked on the test set.
- **Quadratic weighted kappa as the headline metric:** the classes are ordered, and calling an unusable image usable is worse than a near miss.

## Improvement Log

The model was developed as a planned sequence; at each step the evaluation decided what was kept. Validation numbers drove every choice; test numbers are shown for reference.

| Iteration | What changed | What the evaluation showed | Test QWK |
| --- | --- | --- | --- |
| 1 | DINOv2 frozen, linear head only | Pretrained features alone give QWK 0.30; usable and limited recall only 0.27, so the generic features do not separate my classes | 0.301 |
| 2 | Fine-tune the backbone (class head only; synthetic data included) | Large gain. The tuning sweep also showed the most cautious learning rate (1e-5) barely learned (val QWK 0.11), so the learning rate was raised to 3e-5 and the larger ViT-B selected (val QWK 0.46) | 0.536 |
| 3 | Add the reason-tag head (multi-task) | Telling the network *why* an image is poor also improves the class prediction (+0.05 QWK; ablation A vs C) | 0.588 |
| 4 | Check: remove synthetic degradation | No loss without it (0.595 vs 0.588, within noise). With 304 real unusable training images, synthetic unusable/limited examples did not fix the weak "limited" class; reported as a negative result. The final model keeps them because that was the pre-specified design | 0.595 |
| 5 | Ensemble ViT + random forest, with class thresholds tuned on validation (`scripts/ensemble.py`) = final | Limited recall was the main weakness (0.18), and the forest makes different mistakes. The validation-selected ensemble (w_vit 0.8, limited bias +0.75) doubles limited recall to 0.41, raises macro F1 to 0.572 and cuts unusable-accepted-as-usable to 1.5% | 0.593 |

## Key Findings

- **Combining the learned and explicit models gives the best results on the costliest errors** The final model averages the ViT and random forest and shifts the decision thresholds, with both chosen on the validation split only. On the test set it doubles recall for the hard "limited" class (0.18 to 0.41), raises macro F1 from 0.531 to 0.572, and cuts the costliest error, an unusable photo accepted as usable, from 6.2% to 1.5%. Overall accuracy stays at 65%. Other combinations reached 68 to 69% test accuracy, but they were not the ones validation picked, so they are reported only for comparison.
- **The learned model beats explicit criteria, and nearly reaches my own labeling consistency** On the test set the fine-tuned ViT reached QWK 0.588, against 0.388 for guideline-style threshold rules and 0.556 for a random forest on the same explicit parameters. My blind re-labeling of 50 images agreed with my first pass at QWK 0.661, so the ViT reaches about 89% of the practical ceiling.
- **Explicit rules' cutoffs are too sharp** The fitted rules rejected more than half of genuinely usable images (usable recall 0.45) because they collapse sharpness into a single cut-off and treat any glare near the os as a problem. In the counterfactual sweeps the rules flip almost every usable image to "not usable" at the first, mildest step of blur or glare, while the ViT degrades gradually (P(not usable) rises from 0.40 to 0.86 as blur sigma goes from 0 to 6).
- **The explicit model relies on anatomy being found, not sharpness** SHAP shows the forest's strongest parameters are the detector's cervix confidence, cervix area and columnar-epithelium area, ahead of every sharpness, exposure and glare measure. Detector confidence acts as an integrated quality signal that no single written criterion captures.
- **The ViT learns sharpness, brightness and color on its own, but is unable to do so with local os glare** Concept probes show fine-tuning increased how well sharpness (R² 0.52 → 0.60) and brightness (0.46 → 0.53) can be read from the embedding, while glare over the os could not be read at all (negative R²). That matches its main weakness: the "limited" class, defined by a partly hidden os, has recall of only 0.18 for the ViT (0.46 for the rules).
- **Where the models disagree:** Of 98 test images, the ViT was right where the rules were wrong on 17, and the reverse on 14. The ViT's wins appear to be mostly unusable images that passed the rules' single sharpness threshold (subtle blur) and usable images the rules penalized for a little glare or framing; the rules' wins are mostly "limited" images with the os at the edge of the frame, which the ViT called usable.
- **Columnar epithelium can be roughly sized, but not yet reliably detected** Against my boxes, presence was right on 62% of test images (F1 0.57), only a little above always saying "not visible" (56%). When the detector does find it, the extent level is within one step of mine 75% of the time (Spearman 0.53 on 14 images). Box-based labels and about 190 training examples are the limit; traced outlines are the obvious next step.
- **No obvious shortcuts were taken by the model** Predictions are stable when only resolution changes (1% flip), and change on 6 to 8% of images under JPEG compression, black borders or flips. Accuracy is similar across the main and "additional" Kaggle sources (0.62 and 0.70), so the model is not simply detecting the source.

## Evaluation

<!-- EVAL:START -->
All numbers are on the held-out **test split** unless noted. Full tables and every figure: [`results/summary.md`](results/summary.md).

### 1. Approach comparison: explicit rules vs learned model

Quadratic weighted kappa (QWK) is the headline metric because the classes are ordered. `unusable_passed_as_usable` is the costliest error (a bad photo accepted).

| approach | qwk | macro_f1 | accuracy | recall_usable | recall_limited | recall_unusable | unusable_passed_as_usable | ece |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline: always majority class | 0.000 | 0.266 | 0.663 | 0.000 | 0.000 | 1.000 | 0.000 |  |
| A. Threshold rules (explicit parameters) | 0.388 | 0.521 | 0.622 | 0.455 | 0.455 | 0.708 | 0.108 |  |
| B. Random forest (explicit parameters) | 0.556 | 0.548 | 0.663 | 0.545 | 0.227 | 0.831 | 0.015 | 0.161 |
| C1. DINOv2 frozen + linear head | 0.301 | 0.404 | 0.551 | 0.273 | 0.273 | 0.692 | 0.123 | 0.085 |
| C2. DINOv2 fine-tuned (two heads) | 0.588 | 0.531 | 0.653 | 0.818 | 0.182 | 0.785 | 0.062 | 0.101 |
| D. Hybrid (ViT embedding + explicit parameters) | 0.497 | 0.503 | 0.612 | 0.545 | 0.273 | 0.738 | 0.046 | 0.273 |

### 1b. Ensemble and class thresholds (fit on validation, scored once on test)

p = w * p_ViT + (1 - w) * p_forest, then argmax(log p + bias); w and the usable/limited biases were chosen on validation only. Produced by `scripts/ensemble.py`.

| model | val_macro_f1 | val_qwk | test_accuracy | test_balanced_accuracy | test_macro_f1 | test_qwk | test_recall_usable | test_recall_limited | test_recall_unusable | test_unusable_passed_as_usable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned ViT alone (current model) | 0.515 | 0.470 | 0.653 | 0.595 | 0.531 | 0.588 | 0.818 | 0.182 | 0.785 | 0.062 |
| Random forest alone | 0.391 | 0.344 | 0.663 | 0.534 | 0.548 | 0.556 | 0.545 | 0.227 | 0.831 | 0.015 |
| Ensemble, weight tuned (w_vit=0.6) | 0.506 | 0.512 | 0.694 | 0.600 | 0.577 | 0.604 | 0.727 | 0.227 | 0.846 | 0.031 |
| ViT + tuned thresholds (b_usable=-0.25, b_limited=+0.00) | 0.539 | 0.487 | 0.684 | 0.630 | 0.585 | 0.620 | 0.818 | 0.273 | 0.800 | 0.046 |
| Ensemble + tuned thresholds (w_vit=0.8, b_usable=+0.00, b_limited=+0.75) = FINAL | 0.601 | 0.499 | 0.653 | 0.569 | 0.572 | 0.593 | 0.545 | 0.409 | 0.754 | 0.015 |

### 2. My own labeling consistency (ceiling for any model)

| n_images | exact_agreement | quadratic_weighted_kappa |
| --- | --- | --- |
| 50 | 0.720 | 0.661 |

### 3. Ablation study (one design choice changed per run)

| run | change | qwk | macro_f1 | accuracy | recall_unusable | unusable_passed_as_usable |
| --- | --- | --- | --- | --- | --- | --- |
| A_full | full image, reason head, synthetic data, fine-tuned | 0.588 | 0.531 | 0.653 | 0.785 | 0.062 |
| B_cervix_crop | input cropped to cervix | 0.616 | 0.605 | 0.724 | 0.846 | 0.077 |
| C_no_reason_head | no reason head (class only) | 0.536 | 0.514 | 0.643 | 0.769 | 0.077 |
| D_no_synthetic | no synthetic degradation | 0.595 | 0.561 | 0.673 | 0.800 | 0.031 |
| E_frozen_backbone | backbone frozen (linear head only) | 0.301 | 0.404 | 0.551 | 0.692 | 0.123 |

### 4. Reason tags (F1 on limited and unusable test images)

| reason | support | F1_Rules | F1_Random forest | F1_Fine-tuned ViT |
| --- | --- | --- | --- | --- |
| blur | 64 | 0.286 | 0.818 | 0.690 |
| dark | 3 | 0.182 | 0.250 | 0.111 |
| overexposed | 2 | 0.000 | 0.000 | 0.000 |
| glare | 9 | 0.316 | 0.000 | 0.163 |
| mucus | 15 | 0.000 | 0.105 | 0.333 |
| blood | 4 | 0.000 | 0.000 | 0.067 |
| speculum | 46 | 0.000 | 0.723 | 0.731 |
| frame | 48 | 0.431 | 0.643 | 0.417 |
| os_hidden | 23 | 0.425 | 0.294 | 0.424 |
| other | 0 |  |  |  |

### 5. Detector (fine-tuned YOLO11n)

| class | precision | recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| cervix | 0.770 | 0.736 | 0.842 | 0.529 |
| os | 0.544 | 0.500 | 0.497 | 0.166 |
| columnar | 0.566 | 0.500 | 0.555 | 0.264 |
| all | 0.627 | 0.579 | 0.632 | 0.320 |

### 6. What the models rely on

**SHAP, random forest (top parameters):**

| parameter | unusable | overall |
| --- | --- | --- |
| cervix_conf | 0.195 | 0.130 |
| cervix_area_frac | 0.059 | 0.041 |
| columnar_area_frac | 0.043 | 0.030 |
| os_conf | 0.030 | 0.025 |
| cervix_found | 0.035 | 0.023 |
| lab_b | 0.025 | 0.018 |
| glare_frac | 0.011 | 0.018 |
| brightness | 0.018 | 0.016 |

**Concept probes (test R², how well each parameter can be read from the ViT embedding):**

| parameter | R2_pretrained_frozen | R2_fine_tuned |
| --- | --- | --- |
| sharp_lapvar | 0.316 | 0.363 |
| sharp_tenengrad | 0.515 | 0.604 |
| brightness | 0.464 | 0.534 |
| frac_dark | 0.261 | 0.330 |
| frac_saturated | 0.206 | 0.085 |
| glare_frac | 0.146 | 0.194 |
| red_green_ratio | 0.748 | 0.755 |
| lab_a | 0.773 | 0.819 |
| lab_b | 0.672 | 0.730 |
| cervix_area_frac | 0.530 | 0.564 |
| os_conf | 0.154 | 0.199 |
| os_glare_frac | -0.606 | -0.862 |
| os_dark_red_frac | -5.5e-03 | 5.7e-03 |

**Where rules and the ViT disagree:**

| case | n_test_images |
| --- | --- |
| Both right | 47 |
| Both wrong | 20 |
| ViT right, rules wrong | 17 |
| Rules right, ViT wrong | 14 |

![Counterfactual sweeps](results/figures/counterfactual_sweeps.png)

![SHAP](results/figures/shap_unusable.png)

![ViT right, rules wrong](results/figures/disagree_vit_right.png)

### 6b. Columnar epithelium presence and visible extent (experimental)

From the fine-tuned YOLO detector, scored against my own boxes (presence threshold chosen on validation; extent = columnar box area / cervix box area, levels from tertiles of my labeled extent on training images).

| split | n_images | share_with_columnar | accuracy | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- |
| validation | 64 | 0.422 | 0.734 | 0.656 | 0.778 | 0.712 |
| test | 55 | 0.436 | 0.618 | 0.560 | 0.583 | 0.571 |

| test_images | level_agreement | within_one_level | n_both_present | spearman_extent | median_abs_extent_error |
| --- | --- | --- | --- | --- | --- |
| 55 | 0.527 | 0.745 | 14 | 0.530 | 0.052 |

### 7. Error analysis by input type

| true_reason_tag | n_test | vit_accuracy | rules_accuracy |
| --- | --- | --- | --- |
| blur | 64 | 0.656 | 0.656 |
| dark | 3 | 0.667 | 0.667 |
| overexposed | 2 | 1.000 | 0.500 |
| glare | 9 | 0.556 | 0.556 |
| mucus | 15 | 0.333 | 0.467 |
| blood | 4 | 0.500 | 0.500 |
| speculum | 46 | 0.674 | 0.674 |
| frame | 48 | 0.500 | 0.646 |
| os_hidden | 23 | 0.696 | 0.739 |
| (class usable) | 11 | 0.818 | 0.455 |
| (class limited) | 22 | 0.182 | 0.455 |
| (class unusable) | 65 | 0.785 | 0.708 |
| (source additional) | 46 | 0.696 | 0.696 |
| (source train) | 52 | 0.615 | 0.558 |

![Most confident mistakes](results/figures/errors_most_confident.png)

### 8. Shortcut tests and edge cases

| perturbation | prediction_flip_rate |
| --- | --- |
| half_resolution_then_upscaled | 0.010 |
| jpeg_quality_35 | 0.061 |
| black_border_8pct | 0.082 |
| horizontal_flip | 0.082 |

| group | n_test | mean_vit_confidence |
| --- | --- | --- |
| Images I labeled differently on the two passes | 3 | 0.593 |
| All other test images | 95 | 0.710 |

### 9. Hyperparameter tuning (validation set) and training curves

| config | backbone | img_size | lr | dropout | weight_decay | val_qwk | val_loss | epochs_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tune_b224_lr3e-5 | vitb | 224 | 3.0e-05 | 0.200 | 0.050 | 0.464 | 0.957 | 8 |
| tune_s448_lr3e-5 | vits | 448 | 3.0e-05 | 0.200 | 0.050 | 0.451 | 0.978 | 14 |
| tune_s224_lr1e-4 | vits | 224 | 1.0e-04 | 0.200 | 0.050 | 0.425 | 1.131 | 14 |
| tune_s224_lr3e-5 | vits | 224 | 3.0e-05 | 0.200 | 0.050 | 0.378 | 1.086 | 12 |
| tune_s224_lr3e-5_drop0.4 | vits | 224 | 3.0e-05 | 0.400 | 0.100 | 0.302 | 1.148 | 12 |
| tune_s224_lr1e-5 | vits | 224 | 1.0e-05 | 0.200 | 0.050 | 0.107 | 1.296 | 12 |

![Training curves](results/figures/training_curves_best.png)

### 10. Inference time

| device | detector_ms | features_ms | rules_ms | forest_ms | vit_ms | total_ms |
| --- | --- | --- | --- | --- | --- | --- |
| cuda | 20.135 | 19.677 | 3.278 | 96.287 | 34.465 | 173.842 |
| cpu | 21.003 | 19.134 | 3.179 | 97.053 | 274.798 | 415.167 |
<!-- EVAL:END -->

## Limitations

- Single annotator (me); labels reflect my judgment under written guidelines, checked by a blind re-labeling of 50 images rather than a second expert.
- One device family (MobileODT EVA); the cross-device question is studied with counterfactual degradations and shortcut tests, not a second real device.
- 653 labeled images, two thirds of them unusable (434), so the test set has only 11 usable and 22 limited images and every metric has wide confidence intervals.
- My own labels are only moderately consistent (blind re-label QWK 0.661, exact agreement 72%), mainly at the usable/limited boundary; this caps any model and is a finding in itself about how fuzzy the "limited" category is.
- The columnar-epithelium readout is box-based and experimental: rectangles overstate the area of an irregular region, and presence detection is only modestly better than chance.
- The os detector is the weakest part of the explicit pipeline (os mAP@0.5 0.50 vs 0.84 for the cervix), which limits how well the rules can measure os visibility.
- Research demo only. This has not been validated for clinical use.

## Repository Structure

```
labeling/       labeler.html (browser labeling tool), guidelines.md, exported CSVs
notebooks/      01_prepare_labeling_set.ipynb, 02_train_and_evaluate.ipynb (Kaggle)
scripts/        prepare_labeling_set.py, run_all.py (every experiment), update_readme.py, make_space.py
src/            config, data (labels, dataset, degrade), detect (YOLO), features, models (rules, forest, vit),
                train, evaluate, explain (gradcam, probe, counterfactual), pipeline (inference)
app/app.py      Gradio demo
results/        all tables (.csv), summary.md and figures/ produced by run_all.py
models/         exported weights used by the app
docs/           video_scripts.md (what each video covers, with links)
tests/          make_fake_data.py for a quick smoke test (python scripts/run_all.py --quick ...)
data/           README.md: where the images come from and how to rebuild the labeling set
videos/         README.md: links to the demo and technical walkthrough video
```
