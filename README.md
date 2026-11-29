[readme.md](https://github.com/user-attachments/files/35582694/readme.md)
# Forehead BCI Signal Separator Simulator

A real-time Python simulator that demonstrates how a single forehead EEG channel (`Fp1`) at **500 Hz** can be separated into three independent signals using real `SciPy` Butterworth bandpass filters:

| Lane | Band | Purpose |
|---|---|---|
| **Blink Detector** | `1–4 Hz` | Detects slow, high-voltage eye blinks and flashes the **Blink** icon |
| **Facial Muscle Detector** | `70–110 Hz` | Detects high-frequency jaw/brow tension and lights up the **Muscle** icon |
| **Thinking / Mood Meter** | `15–30 Hz` | Estimates Relaxed-to-Intense activity and **pauses automatically** during artifacts |

## Quick Start

```bash
git clone [https://github.com/YOUR_USERNAME/forehead-bci-simulator.git](https://github.com/YOUR_USERNAME/forehead-bci-simulator.git)
cd forehead-bci-simulator
pip install -r requirements.txt
python bci_simulator.py
