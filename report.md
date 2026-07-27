# Mini-Project Report — Tomato Leaf Classifier (Healthy vs. Bacterial Spot)

**Dataset:** We used the public PlantVillage dataset (Hughes & Salathé, 2015), restricting it to
the `Tomato___healthy` and `Tomato___Bacterial_spot` classes — real photographs of tomato leaves,
split 70/15/15 into train/validation/test sets.

**Application:** The deployed Streamlit app lets a user upload a tomato leaf photo; the model
(MobileNetV2, transfer-learned and fine-tuned) returns a predicted class with a confidence score
and basic care guidance, with an adjustable decision threshold in the sidebar.

**Challenges & solutions:** Class imbalance between the two folders was addressed with computed
class weights during training. Overfitting on a relatively small dataset was mitigated using data
augmentation (flips, rotation, zoom, contrast) and dropout, plus a two-phase fine-tuning schedule
with early stopping. Model file size for GitHub was handled by saving only the final `.h5` weights
rather than full checkpoints.

**Possible improvements:** Collecting field-condition (non-lab-background) images, adding Grad-CAM
explainability, and expanding to multi-class disease detection.
