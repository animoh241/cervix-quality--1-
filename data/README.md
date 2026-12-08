
Images come from the [Intel & MobileODT Cervical Cancer Screening](https://www.kaggle.com/c/intel-mobileodt-cervical-cancer-screening) Kaggle competition; pre-provided labels were not used for these images

`scripts/prepare_labeling_set.py` samples, de-duplicates and resizes them into `to_label/`

My quality labels and boxes are in `labeling/` (labels.csv, boxes.csv, relabel.csv). 

See SETUP.md for the full steps.
