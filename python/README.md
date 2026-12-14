# Hand Gesture Chords: Linear Algebra Behind a Hand-Tracking Instrument

Show 1–5 fingers to the webcam and the laptop plays a chord. Tilt your hand to swap major/minor, and raise or lower it to change the volume.
Inspired by Gesture Synth by Eric Wei (indecisiveeric.com). This is our own implementation.

## Setup (Python 3.10–3.12)

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
The MediaPipe hand model (`hand_landmarker.task`) downloads automatically on first run.

## How to run

| Step | Command | What it does |
|---|---|---|
| 0 (optional) | `python make_fake_data.py` then `python train.py --data data/fake_landmarks.csv` | Tests the pipeline on fake hands |
| 1 | `python capture.py --person <name>` | Records labelled hand landmarks (keys 0–5, q to quit) to `data/landmarks.csv` |
| 2 | `python train.py` | Runs PCA + nearest-centroid classifier, prints accuracy, saves `model.npz` + `figures/` |
| 3 | `python synth.py` | Tests sound: plays C–G–Am–F |
| 4 | `python demo.py` | Live demo |

To test on a person the model never saw: `python train.py --test-person <name>`.

## Pipeline and the linear algebra in each step

1. **Landmarks** (MediaPipe, a neural network we treat as a black box): 21 points × (x, y, z), so each hand is a vector in ℝ⁶³.
2. **Normalization** (`hand.py: normalize`):
   - Translation: p ← p − p_wrist
   - Scaling: p ← p / ‖p_middle-knuckle‖
   - Rotation: p ← R(a) p, where R(a) = [[cos a, −sin a, 0], [sin a, cos a, 0], [0, 0, 1]] and a = atan2(vₓ, v_y). This maps the palm vector onto the +y axis.
3. **Features from dot products** (`hand.py: finger_states`): a finger is straight if cos θ = u·w / (‖u‖‖w‖) > 0.5 for its two segments. The tilt angle a controls major/minor.
4. **PCA via SVD** (`train.py: pca_fit`):
   - Center the data matrix: X_c = X − μ
   - Take its SVD: X_c = U S Vᵀ. The rows of Vᵀ are the "eigen-hands".
   - The fraction of variance explained by component i is s_i² / Σ s_j².
   - Keep k components and project each hand: z = V_k (x − μ).
5. **Classification**: assign each hand to the gesture with the nearest class centroid in ℝᵏ (Euclidean distance).
6. **Sound** (`synth.py`):
   - Frequency of MIDI note m: f = 440 · 2^((m−69)/12)
   - A chord is the sum of three sine waves (root, third, fifth).
   - Volume is a linear map of hand height.

## Files
- `hand.py` holds the shared code: tracker, normalization, features
- `capture.py`, `train.py`, `synth.py`, `demo.py` are steps 1–4
- `make_fake_data.py` generates synthetic data for testing only. Don't report its results.
