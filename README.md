# Lightweight-Deep-Learning-for-Real-Time-Anomaly-Detection-in-IoT-Sensor-Data

> **Claim boundary:** The selected TensorFlow Lite `float16` MLP is a compact, high-scoring decision-support prototype for **known N-BaIoT Provision PT-737E** traffic patterns. It is **not** yet validated as a universally generalisable detector or a target-edge-benchmarked real-time system.

## Research Question & Success Criteria

**Research Question:** Can a lightweight model trained on N-BaIoT Provision PT-737E traffic achieve F1 and recall $\ge 0.9900$, $\text{FPR} \le 0.0050$, and a deployment file $\le 100\text{ KB}$, while targeting end-to-end p95 latency $\le 100\text{ ms}$ on target edge hardware?

| Criterion | Target | Status |
| :--- | :--- | :--- |
| Detection quality | F1 & recall $\ge 0.9900$ | Available (met on known-attack benchmark) |
| False alerts | $\text{FPR} \le 0.0050$ | Available (met by selected MLP / TFLite variants) |
| Storage cost | File size $\le 100\text{ KB}$ | Available (met; `float16` is 21,936 B) |
| Real-time response | p95 $\le 100\text{ ms}$ end-to-end | Not completed (model-only timings saved) |
| Validity | Supported / qualified claims | Partly available (bounded scope documented) |

## Dataset & Leakage Audit

- **Source:** Public **N-BaIoT** network-traffic dataset (Provision PT-737E security camera subset; accessed via Kaggle `mkashifn` with UCI provenance context).
- **Scale & Features:** 262,153 audited rows; 115 numeric features across benign, Mirai, and BASHLITE traffic families.
- **Duplicate & Split Audit:** 253,962 unique feature rows, 8,191 duplicate feature rows, 2,327 hashes crossing splits, and 7,966 affected rows.
- **Pipeline Controls:** Training-only preprocessing, validation-based threshold selection, locked test evaluation, and ordered train/validation/test splits.

## Architecture & Inference Contract

1. **Data layer:** Acquire, validate, and label PT-737E records.
2. **Preparation layer:** Split data and fit `StandardScaler` on training data only.
3. **Model layer:** Train classical baselines and compact neural architectures.
4. **Evaluation layer:** Compute metrics, audit duplicates/generalisation, and profile artefacts.
5. **Deployment layer:** Convert to TensorFlow Lite and run thresholded inference.

**Inference contract:** Validate 115 numeric features $\rightarrow$ reorder to saved feature list $\rightarrow$ apply saved `StandardScaler` $\rightarrow$ invoke TensorFlow Lite interpreter $\rightarrow$ return probability $\rightarrow$ apply locked threshold $\rightarrow$ return label.

## Models Compared (Known-Attack Benchmark)

| Model | Configuration | Notes / Role | F1 | Recall | FPR |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Logistic Regression | Class-weighted, max 1,000 iter | Linear baseline | 0.9995 | 0.9998 | 0.0024 |
| Random Forest | 100 trees, max depth 16 | Nonlinear baseline | 1.0000 | 1.0000 | 0.0000 |
| Compact MLP | `115-64-32-1`, dropout 0.2, 9,537 params | Primary neural candidate | 0.9997 | 0.9998 | 0.0015 |
| 1D-CNN | Conv1D (16, 32) + global pooling | Compact nonlinear comparator | 0.9990 | 0.9997 | 0.0059 |
| Autoencoder | `115-64-16-64-115`, 17,027 params | Benign-only comparator | 0.9978 | 0.9982 | 0.0087 |

## TensorFlow Lite Compression Results

| Variant | Artefact Size | F1 | FPR | Median Latency (Model-Only) |
| :--- | :---: | :---: | :---: | :---: |
| MLP Keras | 147,452 B | 0.9997 | 0.0015 | — |
| TFLite `float32` | 40,216 B | 0.9997 | 0.0015 | 0.0091 ms |
| TFLite `float16` (**selected**) | 21,936 B (-45.5% vs `float32`) | 0.9997 | 0.0015 | 0.0089 ms |
| TFLite `INT8` | 14,504 B | 0.9996 | 0.0017 | 0.0110 ms |

*Latency note:* Saved timing measurements are model-only and exclude file I/O, preprocessing, and output formatting.

## Verification & Testing Summary

- **ST-01:** Saved artefacts load without error (`Pass`)
- **ST-02:** Single valid row returns probability, label, and threshold (`Pass`)
- **ST-03:** Batch prediction preserves row order (`Pass`)
- **ST-04 to ST-06:** Missing, extra, non-numeric, and non-finite inputs handled (`Pass`)
- **ST-07:** All 3 TensorFlow Lite variants load and produce output (`Pass`)
- **ST-08:** Target-hardware end-to-end p95 latency (`Not completed`)

## Generalisation Findings & Limitations

- **Cross-family transfer:** Traditional holdouts showed weaker transfer when trained on Mirai and evaluated on unseen BASHLITE (worst F1 around `0.4946`).
- **Scope limits:** Single camera device (PT-737E), merged binary attack framing, no repeated-seed uncertainty intervals, incomplete provenance fields, and selected MLP not yet evaluated on strict neural unseen-family holdouts.

## Ethics, Governance & AI Transparency

- **Ethics:** UREC2 no-participant route using public secondary network-traffic data; no personal or identifiable participant data collected.
- **AI Declaration:** Aligns with **AITS Level 2 (AI for Shaping)**—AI assistance was limited to brainstorming, structural outlining, and language refinement. Research framing, pipeline code, experiments, and interpretation are the author's own work.

## Acknowledgements & References

Academic supervision and guidance: **Raymond Mawanda** (Sheffield Hallam University).

Key references cited in the project deck:
1. Adhikari, S., et al. (2024). *IEEE Access*.
2. Azimjonov, J., & Kim, T. (2024). Lightweight intrusion detection using feature-selected machine learning for N-BaIoT traffic.
3. Han, S., Mao, H., & Dally, W. J. (2016). *ICLR*.
4. Jacob, B., et al. (2018). *CVPR*.
5. Meidan, Y., et al. (2018). *IEEE Pervasive Computing*, 17(3), 12–22.
6. Mirsky, Y., et al. (2018). *NDSS*.
7. Sculley, D., et al. (2015). *NeurIPS*.
8. UCI Machine Learning Repository (2018). *Detection of IoT botnet attacks N-BaIoT*.
9. Wardana, A. A., et al. (2024). *Scientific Reports*, 14, 3878.
10. Zakariyya, I., Kalutarage, H., & Al-Kadri, M. O. (2023). *Computers & Security*, 133, 103388.

## Future Work

- Deduplicate prior to splitting and expand across additional N-BaIoT devices and newer IoT datasets.
- Benchmark full end-to-end p95 latency (including preprocessing) on Raspberry Pi-class edge hardware.
- Run strict unseen-family neural holdouts, compare `float16` vs `INT8` under drift, and add calibrated confidence/abstention.
