# CardioScan

Multi-label ECG classification on PTB-XL: NORM (normal), MI (myocardial infarction), STTC (ST/T changes), CD (conduction disturbance), HYP (hypertrophy).

Research prototype. Not a medical device.

**Team:** Nasrallah Djihane, Bagha Tasnim, Djeribi Lyna Noor. **Supervisor:** Pr. Kouahla Zine Eddine.

## 1. Run the app (Windows PowerShell)

```
git clone https://github.com/BaghaTasnim/cardioscan-ecg.git
cd cardioscan-ecg
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The trained models are **not on GitHub**. Ask Tasnim for these files and put them in `weights/`:

- `ResNet1D.pt`, `ResNet1D_results.json`
- `CNN-BiLSTM.pt`, `CNN-BiLSTM_results.json`

To classify, upload the `.hea` and `.dat` files of one 500 Hz record together (PTB-XL `records500`), with the demo switch off.

## 2. Files

| File | Role |
|---|---|
| `app.py` | Streamlit interface |
| `core.py` | Preprocessing, R-peak detection, both models |
| `train.py` | Training and evaluation |
| `docs/` | Literature review shown in the app |

## 3. Method (for the report)

- **Data:** PTB-XL v1.0.3, 12 leads, 10 s, 500 Hz. The full dataset has 21,799 recordings from 18,869 patients. Records without a diagnostic superclass are excluded.
- **Split:** official folds. 1–8 training, 9 validation, 10 test (2,158 records).
- **Preprocessing:** 0.05 Hz high-pass Butterworth (order 2, zero-phase), then per-lead standardization using 1,000 training records.
- **ResNet1D:** first convolution (64 filters), 4 residual blocks (64, 128, 256, 256), global average pooling, 5 outputs.
- **CNN-BiLSTM:** 3 convolutions (64, 128, 128) with max pooling, BiLSTM (64 units per direction), temporal mean, dropout 0.3, 5 outputs.
- **Training:** sigmoid outputs with binary cross-entropy, AdamW (learning rate 0.001, weight decay 0.01), batch 64, at most 30 epochs, early stopping after 6 epochs without improvement. Google Colab, Tesla T4.
- **Thresholds:** one per class, chosen to maximize F1 on fold 9.
- **Confidence interval:** 1,000 bootstrap samples of the test records.
- **Heart rate:** simplified Pan–Tompkins detector, not the full algorithm. It was not evaluated.

## 4. Test results (fold 10)

| Metric | ResNet1D | CNN-BiLSTM |
|---|---|---|
| Macro-AUROC (95% CI) | 0.930 (0.923–0.936) | 0.927 (0.920–0.933) |
| Macro-F1 | 0.751 | 0.744 |
| F1 NORM | 0.869 | 0.859 |
| F1 MI | 0.764 | 0.754 |
| F1 STTC | 0.757 | 0.763 |
| F1 CD | 0.731 | 0.742 |
| F1 HYP | 0.634 | 0.602 |

| Class | ResNet1D sensitivity / specificity | CNN-BiLSTM sensitivity / specificity |
|---|---|---|
| NORM | 0.934 / 0.827 | 0.940 / 0.799 |
| MI | 0.758 / 0.922 | 0.773 / 0.905 |
| STTC | 0.881 / 0.858 | 0.814 / 0.899 |
| CD | 0.667 / 0.952 | 0.720 / 0.934 |
| HYP | 0.657 / 0.943 | 0.592 / 0.948 |

Confusion counts (TP, FP, FN, TN) are in the app and the `.json` files.

**Interpretation:** the two models perform very similarly. No statistical test compared them, so do not call ResNet1D significantly better.

## 5. Limitations to state

- CNN-BiLSTM training was interrupted at epoch 13. The model kept is from epoch 10 (validation macro-AUROC 0.9306).
- One training run per model (one random seed).
- Tested on PTB-XL only, so generalization to other hospitals is unknown.
- HYP has the lowest F1. MI sensitivity is about 76–77%, so roughly one MI in four is missed.
- The app has no explainability (it does not show why a class was detected).

## 6. To fix in the report

- Replace the CNN-BiLSTM figure: it comes from a grasp-type study (“8 Grasp Types”), not ECG. Draw our architecture, with 5 sigmoid outputs.
- Delete the internal remark “It is therefore preferable to cite the WHO…” and the figures it criticizes.
- Use the v1.0.3 numbers (21,799 recordings, 18,869 patients), not 21,837 and 18,885.

## 7. To fix in the literature review (`docs/`)

- M4: remove the sentence written in Darija.
- M5: complete the authors.
- M1, M3, M4, M5: check the journal ranking marked “à vérifier”.

## 8. Retrain (optional)

```
python train.py --data path/to/ptb-xl --model ResNet1D
python train.py --data path/to/ptb-xl --model CNN-BiLSTM
```

Use a GPU. On Windows, set `num_workers=0` in `train.py`.
