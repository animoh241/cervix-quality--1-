# Labeling guidelines: cervical image quality

These rules define the dataset. Apply them the same way to every image. If a rule changes partway through, note the date and the change at the bottom of this file and re-check the images already labeled.

## Classes

Judge the image as if you had to assess the cervix from this photo alone, after acetic acid.

| Class | Key | Rule |
| --- | --- | --- |
| Usable | 1 | The cervix is in focus and adequately lit, and the os is fully visible. Minor glare or mucus that does not cover the os or the area around it is fine. |
| Limited | 2 | The os is visible but part of it is hidden or cut off by mucus, blood, the speculum, glare, the camera angle or the framing. Also use this for mild blur when the os is fully visible. Something can still be judged. |
| Unusable | 3 | The os is not visible at all, the cervix cannot be identified or is mostly out of frame, or the image is too blurry, dark or overexposed to assess. Retake needed. |

**Tie-breakers**

- When torn between two classes, pick the worse one.
- Severe blur is always unusable, even if the os is in frame.
- Images that are not of a cervix (for example a test photo or the speculum only) are unusable, tagged "other".
- Green-filter or iodine images: judge quality the same way and tag "other".

## Reason tags

For limited and unusable images, tick every reason that applies. For usable images, leave them blank.

| Tag | Key | Use when |
| --- | --- | --- |
| Blur | B | Out of focus or motion blur |
| Too dark | K | Underexposed; detail lost in shadow |
| Overexposed | V | Washed out; detail lost in white |
| Glare | G | Specular reflection over important areas |
| Mucus | M | Mucus covering the os or surrounding tissue |
| Blood | L | Blood obscuring the view |
| Speculum | S | Speculum blade, swab or instrument blocking the view |
| Frame | F | Cervix partly outside the image |
| Os hidden | H | Os partly or fully hidden for any reason |
| Other | T | Anything else; note examples below |

## Boxes (377 images, mostly usable and limited)

- **Cervix (C):** a tight box around the visible cervix.
- **Os (O):** a tight box around the external os opening.
- **Columnar epithelium (E):** a box around the visible dark red, grape-like columnar epithelium around the os. Skip it if none is visible. One box covering the whole region is enough.

## Consistency check

After labeling at least 100 images, and ideally at the end of the session, click "Start consistency check (50)". The tool shows 50 random images you already labeled, in random order, with your earlier labels hidden. Label them again without looking back. The agreement between the two passes is reported as your consistency score.

## Notes and rule changes

- No rule changes were made during labeling. All 653 images were labeled under the rules above.
