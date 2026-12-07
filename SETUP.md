# Setup

There are two ways to use this project: run the trained demo, or reproduce everything from scratch. Reproducing needs a free Kaggle account (for the data and a GPU) and about 3 hours, most of it labeling.

## A. Run the demo app locally (about 5 minutes)

1. Install Python 3.10 to 3.12 (tested on 3.12).
2. Clone the repository and install the dependencies:
   ```bash
   git clone https://github.com/animoh241/cervix-quality--1-.git cervix-quality && cd cervix-quality
   python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Make sure `models/` contains `yolo_best.pt`, `vit_best.pt`, `rules.json`, `forest.joblib`, `meta.json`, `ensemble.json` and `columnar.json`. Everything except `vit_best.pt` is in the repository. `vit_best.pt` (343 MB) is too large for GitHub: download it from the [v1.0 release](https://github.com/animoh241/cervix-quality--1-/releases/tag/v1.0) and put it in `models/`, or run part B to recreate it.
4. Start the app and open the printed URL (usually http://127.0.0.1:7860):
   ```bash
   python app/app.py
   ```
5. Upload a colposcopy photo. You will get the quality class, reasons, the cervix, os and columnar-epithelium boxes, a columnar epithelium presence and extent readout, a Grad-CAM heatmap and the measured parameters.

## B. Reproduce all results

### 1. Get the data and the images to label (Kaggle, about 20 minutes)

1. Sign in to Kaggle, open https://www.kaggle.com/c/intel-mobileodt-cervical-cancer-screening, open the **Data** tab and accept the competition rules.
2. From the competition page, create a new Notebook so the data is attached. Import `notebooks/01_prepare_labeling_set.ipynb` (File, then Import Notebook). Settings: Internet **ON**, no GPU needed.
3. Run All. It samples about 660 images, removes unreadable files and near-duplicates, resizes them and writes `to_label.zip`. Download it from the Output panel and unzip it.

### 2. Label (about 2.5 hours)

1. Read `labeling/guidelines.md`.
2. Open `labeling/labeler.html` in Chrome or Edge (no installation needed) and choose the `to_label` folder.
3. For each image, press 1, 2 or 3 (usable, limited, unusable), toggle reasons with the letter keys, draw boxes for about 150 images (C cervix, O os, E columnar epithelium, then drag) and press Enter. Progress autosaves in the browser.
4. After labeling, click **Start consistency check (50)** and re-label the 50 images it shows.
5. Click **Export CSVs** to get `labels.csv`, `boxes.csv` and `relabel.csv`. Copy them into `labeling/`.

### 3. Train and evaluate (Kaggle GPU, about 45 minutes)

1. Create a private Kaggle Dataset containing `to_label.zip`, `labels.csv`, `boxes.csv`, `relabel.csv` and a zip of this repository.
2. Create a new Notebook, import `notebooks/02_train_and_evaluate.ipynb`, attach the dataset (Add Input), and set Accelerator to **GPU T4** and Internet **ON**.
3. Run All. It runs `scripts/run_all.py`, which trains and evaluates everything and writes `results/` (tables, figures, `summary.md`) and `models/` (weights for the app).
4. Download `outputs.zip`, unzip it into the repository root (replacing `results/` and `models/`), fit the ensemble and the columnar readout (a few minutes on a laptop CPU), then refresh the README tables:
   ```bash
   python scripts/ensemble.py --img-dir path/to/to_label --labels labeling/labels.csv
   python scripts/columnar_eval.py --boxes labeling/boxes.csv
   python scripts/update_readme.py
   ```

To run the same pipeline on your own GPU instead:

```bash
python scripts/run_all.py --img-dir to_label --labels labeling/labels.csv --boxes labeling/boxes.csv \
    --relabel labeling/relabel.csv --manifest to_label/manifest.csv
```

### 4. Deploy the demo to Hugging Face Spaces (about 15 minutes)

1. Run `python scripts/make_space.py`. It creates `space/` with `app.py`, `src/`, `models/`, a pinned `requirements.txt` and the Space README.
2. On https://huggingface.co, choose New Space, select the **Gradio** SDK and **CPU basic** hardware, then create it.
3. In the Space, choose Files, then Add file, then Upload files, and drag in everything inside `space/`. Commit. The build takes about 5 to 10 minutes.
4. Put the Space URL in the README Quick Start section.

## Quick smoke test (no data needed, CPU, about 5 minutes)

```bash
python tests/make_fake_data.py /tmp/fake
python scripts/run_all.py --quick --yolo-epochs 20 --img-dir /tmp/fake/to_label --labels /tmp/fake/labels.csv \
    --boxes /tmp/fake/boxes.csv --relabel /tmp/fake/relabel.csv --out /tmp/smoke/results \
    --work /tmp/smoke/work --models /tmp/smoke/models
```

This uses synthetic shapes and random weights, so the numbers are meaningless; it only checks that every stage runs.
