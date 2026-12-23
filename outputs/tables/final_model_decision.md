# Final model decision

Recommended deployable model: `model_float16.tflite` generated from the compact MLP.

Reason: the Random Forest is strongest on the easy known-attack benchmark, but the project objective is an edge-oriented deployable detector. The float16 TFLite MLP preserves the MLP test performance while reducing the deployment artefact to roughly 22 KB.

TFLite best compact result: `model_float16.tflite` with F1 `0.999650`, PR-AUC `0.999986`, FPR `0.001502`, median latency `0.008875 ms`, size `21936` bytes.

Deduplicated known-attack check: best model `random_forest` reached F1 `0.999983`. This confirms high known-attack separability remains after exact duplicate removal, but it is still not an unseen-attack claim.

Unseen-family realism check: worst case `train_mirai_test_unseen_bashlite` with `logistic_regression` reached F1 `0.494603` and recall `0.328553`. This should be discussed as the main limitation.

Leave-one-attack-category-out check: mean F1 `0.983541`, worst case `holdout_mirai_udp_plain` with F1 `0.853468`.

Submission claim to use: the implementation is complete and reproducible; results are excellent for known PT-737E attacks, but generalisation to unseen botnet families is mixed, so deployment claims must be limited to decision-support under dataset-specific constraints.
