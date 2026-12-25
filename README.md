# CardioScan
ECG processing and multi-label classification on PTB-XL (NORM, MI, STTC, CD, HYP).

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Train
Download PTB-XL v1.0.3 from https://physionet.org/content/ptb-xl/1.0.3/ then:

    python train.py --data path/to/ptb-xl --model ResNet1D
    python train.py --data path/to/ptb-xl --model CNN-BiLSTM

Folds 1-8 train, 9 validation, 10 test. 0.05 Hz high-pass, 500 Hz.
Records without a diagnostic superclass are excluded.

## Team
Nasrallah Djihane, Bagha Tasnim, Djeribi Lyna Noor. Supervisor: Pr. Kouahla Zine Eddine.

Research prototype, not for medical use.
