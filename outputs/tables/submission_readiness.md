# Submission readiness

The code is ready to submit as a reproducible implementation. The original known-attack split is retained as a benchmark, but the strict generalisation outputs should be used to discuss realism and limitations.

Recommended reporting position:

- Known-attack within-device results show the pipeline can learn the PT-737E attack patterns.
- Unseen-family and leave-one-attack-category-out results are the stronger evidence for deployment realism.
- The Random Forest perfect score is not the main claim; it is a sign that the known-attack split is easy.
- The TFLite MLP is the deployable artefact because it keeps high detection performance with much smaller model size.
