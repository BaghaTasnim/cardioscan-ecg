import numpy as np, torch, torch.nn as nn
from scipy.signal import butter, sosfiltfilt, find_peaks

FS = 500
LEADS = "I II III aVR aVL aVF V1 V2 V3 V4 V5 V6".split()
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
NAMES = ["Normal ECG", "Myocardial infarction", "ST/T changes", "Conduction disturbance", "Hypertrophy"]

def preprocess(x):  # x: (samples, 12) in mV
    sos = butter(2, 0.05, "highpass", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=0).astype("float32")

def r_peaks(lead):
    """Simplified Pan-Tompkins: band-pass, derivative, square, integrate."""
    f = sosfiltfilt(butter(2, [5, 15], "bandpass", fs=FS, output="sos"), lead)
    e = np.convolve(np.gradient(f) ** 2, np.ones(75) / 75, "same")
    return find_peaks(e, height=0.3 * np.percentile(e, 98), distance=int(0.25 * FS))[0]

def conv(i, o, k=7, s=1):
    return nn.Sequential(nn.Conv1d(i, o, k, s, k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU())

class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.body = nn.Sequential(conv(i, o, s=2), nn.Dropout(0.2),
                                  nn.Conv1d(o, o, 7, padding=3, bias=False), nn.BatchNorm1d(o))
        self.skip = nn.Sequential(nn.Conv1d(i, o, 1, 2, bias=False), nn.BatchNorm1d(o))
    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))

class ResNet1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(12, 64, 15, 2), Block(64, 64), Block(64, 128),
                                 Block(128, 256), Block(256, 256),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(256, 5))
    def forward(self, x):
        return self.net(x)

class CNNBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(conv(12, 64, 15, 2), nn.MaxPool1d(2), conv(64, 128),
                                 nn.MaxPool1d(2), conv(128, 128), nn.MaxPool1d(4))
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 5))
    def forward(self, x):
        out, _ = self.lstm(self.cnn(x).transpose(1, 2))
        return self.head(out.mean(1))

MODELS = {"ResNet1D": ResNet1D, "CNN-BiLSTM": CNNBiLSTM}
