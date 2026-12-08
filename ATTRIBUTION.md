# Attribution

## Data

- **Intel & MobileODT Cervical Cancer Screening** (Kaggle competition, 2017): https://www.kaggle.com/c/intel-mobileodt-cervical-cancer-screening. Images only; used under the competition's data rules. No images are redistributed in this repository or in the demo app. The competition's cervix-type labels are not used.
- **All quality labels, reason tags and boxes** were created by me for this project (see `labeling/guidelines.md`). Class definitions were agreed with my research lab.

## Pretrained models

- **DINOv2 ViT-B/14** (final model) and **ViT-S/14** (compared during tuning) (Oquab et al., 2023, Meta AI), loaded through `timm` as `vit_base_patch14_dinov2.lvd142m` and `vit_small_patch14_dinov2.lvd142m`. Apache-2.0 license.
- **YOLO11n** (Ultralytics), fine-tuned on my boxes. AGPL-3.0 license.

## Libraries

PyTorch and torchvision (BSD), timm (Apache-2.0), Ultralytics (AGPL-3.0), scikit-learn (BSD), SHAP (MIT), pytorch-grad-cam (MIT), OpenCV (Apache-2.0), pandas, NumPy, Matplotlib, Pillow, imagehash (BSD), py7zr (LGPL), Gradio (Apache-2.0).

## References

- Image quality classification for automated visual evaluation of cervical precancer. Medical Image Learning with Limited and Noisy Data (MILLanD 2022, MICCAI workshop). https://pmc.ncbi.nlm.nih.gov/articles/PMC9614805
- Xue Z. et al. Analysis of digital noise and reduction methods on classifiers used in automated visual evaluation in cervical cancer screening. SPIE Medical Imaging 2022.
- Sellors J.W., Sankaranarayanan R. *Colposcopy and treatment of cervical intraepithelial neoplasia: a beginners' manual*. IARC. Used for the visual descriptions of the os and columnar epithelium in the labeling guidelines.
- Oquab M. et al. DINOv2: Learning Robust Visual Features without Supervision. 2023.
- Selvaraju R.R. et al. Grad-CAM. ICCV 2017. Lundberg S.M., Lee S.-I. A Unified Approach to Interpreting Model Predictions (SHAP). NeurIPS 2017.

## Use of AI development tools

I used **Claude (Anthropic)** as a coding and planning assistant throughout. Files that are mostly AI-generated say so in their module docstring or header comment.

### What was generated

- **Project planning:** Claude helped me narrow the project idea (from transformation-zone classification, to columnar epithelium segmentation, to the final image-quality study) and draft the rubric mapping. The research question, the decision to compare explicit criteria against a learned model, and the definition of the "limited" class (os visible but partly hidden) were mine, developed with my lab.
- **Code:** Claude generated the first versions of essentially all code: the browser labeling tool (`labeling/labeler.html`), the data-preparation script, every module in `src/`, `scripts/run_all.py`, the Gradio app, the README updater and the Kaggle notebooks.
- **Documentation:** Claude drafted the README, SETUP.md, this file and the labeling guidelines. I edited them and wrote the improvement log, the key findings and the interpretation of the results.

### What I did myself

- Defined the classes and tie-breaker rules with my lab, and labeled every image, reason tag and box.
- Ran the data preparation and all training and evaluation on Kaggle.
- Read the results, looked through the disagreement and error galleries, wrote the themes, and wrote the findings and improvement log.
- Recorded both videos and wrote the self-reflection.

### What had to be debugged, fixed or reworked

Found during the smoke test of the generated code, before any real training:

- After seeing that the "limited" class had recall of only 0.18, I asked for an ensemble with validation-tuned thresholds (`scripts/ensemble.py`); Claude wrote it and I ran it on my validation and test images.
- I asked for a columnar-epithelium presence and extent readout in the app; Claude wrote `scripts/columnar_eval.py` and the app section, and the accuracy was measured against my own boxes.
- `run_all.py` built ViT configs without the default settings, so the tuning table crashed with a `KeyError: 'dropout'`. Fixed by merging `DEFAULT_CFG` into every configuration.
- The first version of the rules treated "os not detected" as automatically unusable. With an imperfect detector that pushed almost everything to unusable. The rule now learns, from the training data, whether a missing os means limited or unusable.
- Learning rates were printed as `0.000` in the result tables; the table formatter now uses scientific notation for small values.
- The labeling tool's folder picker could not be driven by a list of files in testing, so testing used a directory input instead.
- Pushing to GitHub failed with HTTP 408 because large model files were in the history and the repository root was the wrong folder. I re-initialized the repository in the project folder and moved the 343 MB `vit_best.pt` to a GitHub release instead.
- After the tuning sweep showed the 1e-5 learning rate barely learned (validation QWK 0.11), I raised the learning rate to 3e-5 and switched to ViT-B.
- I corrected SETUP.md directly on GitHub after checking each step against my own setup.
