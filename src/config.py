"""Shared constants and paths. AI-generated (Claude, Anthropic); see ATTRIBUTION.md."""
from dataclasses import dataclass, field
from pathlib import Path

CLASSES = ["usable", "limited", "unusable"]          # ordered: best -> worst
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
REASONS = ["blur", "dark", "overexposed", "glare", "mucus", "blood", "speculum", "frame", "os_hidden", "other"]
BOX_NAMES = ["cervix", "os", "columnar"]
SEED = 42


@dataclass
class Paths:
    img_dir: Path                      # folder with the labeled images (to_label/)
    labels_csv: Path                   # export from labeler.html
    boxes_csv: Path
    relabel_csv: Path | None = None
    manifest_csv: Path | None = None
    out: Path = Path("results")        # tables and figures (committed to git)
    work: Path = Path("work")          # checkpoints, caches (not committed)
    models: Path = Path("models")      # exported weights for the app

    def __post_init__(self):
        for p in (self.out, self.work, self.models):
            Path(p).mkdir(parents=True, exist_ok=True)
        (Path(self.out) / "figures").mkdir(exist_ok=True)
