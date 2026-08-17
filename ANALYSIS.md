# Analysis

The six K-Means groups are learned from standardized latitude, longitude, and median income, so no feature dominates because of its units. The resulting map is geographically coherent: coastal metropolitan blocks separate from inland regions, while median income further divides nearby areas. Test points are assigned with the fitted training model and appear in the same regions instead of refitting the clustering on unseen data.

A Random Forest is trained to reproduce the K-Means labels. This is appropriate for the non-linear geographic boundaries and interactions between income and position. `data/eval/metrics.json` reports holdout accuracy and macro-F1 against the K-Means labels, while `data/eval/clusters.png` overlays train clusters and test predictions. The supervised model is a convenient low-latency approximation; K-Means remains the source of the labels.
