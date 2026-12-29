# DeepShield: Cloud-Based Deepfake Detection and Identity Verification

B.Tech (Hons.) CSE major project, UPES. Team: Ayush Rawat, Ishan Negi, Ashmeet Negi, Devansh Tomar.
Mentor: Dr. Pankaj Dadure.

DeepShield checks whether a face image is real or AI-generated, and separately checks whether two
photos show the same person. It looks at the image in several ways, combines them, shows where the
model focused (Grad-CAM) and returns UNCERTAIN when the evidence is weak or conflicting.
Scores are model outputs, not proof. Images only; video is future scope.

## What it does
- **Deepfake detection:** three EfficientNet-B0 checks (colour/texture, pixel-noise residual,
  neighbouring-pixel NPR-style) combined by logistic regression.
  A frequency (FFT) check is shown but not used in the verdict, because it did not improve results.
- **Verdict:** MANIPULATION INDICATORS DETECTED / NO INDICATORS FOUND / UNCERTAIN.
  The UNCERTAIN band (fused score 0.2 to 0.8, or checks disagreeing) is hand-chosen, not calibrated.
- **Grad-CAM:** where the colour/texture check focused (attention, not proof of an artifact).
- **Identity verification (separate tool):** MTCNN + FaceNet (VGGFace2) embeddings, cosine similarity,
  cut-off 0.5 (a default checked on a few photo pairs, not calibrated).
- **API and cloud:** FastAPI service, tested on AWS EC2 (CPU) through an SSH tunnel.

## Project structure
```
api/main.py             FastAPI service (/health, /analyze, /verify)
app/app.py              Streamlit app, runs the models locally
app/app_client.py       Streamlit client that calls the API
app/evidence_ui.py      plain-language detection evidence display
app/identity_ui.py      identity result display
src/preprocessing/      subset building and sanity check
src/training/           training scripts (baseline, JPEG augmentation, branches, multi-generator, NPR)
src/evaluation/         evaluation, JPEG robustness, unseen-generator test, report tables
src/forensics/          Grad-CAM, fusion, frequency and noise experiments
src/identity/verify.py  identity verification
models/                 trained checkpoints and fusion models
results/                metrics (json/txt), plots, heatmaps
```

## Install (Windows, Python 3.11, NVIDIA GPU)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install facenet-pytorch --no-deps
```
- Install `facenet-pytorch` with `--no-deps`: it pins old torch and numpy versions, and pip prints a
  dependency warning that can be ignored.
- Always use `python -m pip`. For CPU only, use `https://download.pytorch.org/whl/cpu` for torch.
- The first identity run downloads the FaceNet weights, so it needs internet.

## Run
Option 1, everything in one app:
```powershell
python -m streamlit run app\app.py
```
Option 2, API and client (two terminals):
```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
python -m streamlit run app\app_client.py
```
Open http://localhost:8501. API docs: http://127.0.0.1:8000/docs

Note: many scripts contain the path `S:\DeepShield`. If your folder is different, edit the paths at the top
of each script. `api/main.py` uses relative paths.

## Data (not included in this repository)
- "140k Real and Fake Faces" (Kaggle): FFHQ real faces and StyleGAN fakes.
  Subset used (seed 42): train 10k + 10k, valid 2k + 2k, test 2k + 2k. No duplicate images across splits (MD5).
- SFHQ part 4 (Stable Diffusion v2.1 faces): a 700-image sample, split 400 train / 100 valid / 200 test.
  Images were downscaled from 1024 px to 256 px.
- Build the StyleGAN subset with `src/preprocessing/build_subset.py` after downloading the dataset.

## Key results (measured; details in `results/`)
| Experiment | Result |
|---|---|
| StyleGAN test, RGB model | 99.65% accuracy, AUC 0.9999 (14 errors in 4,000) |
| JPEG quality 70, no augmentation | 65.0% accuracy |
| JPEG quality 70, with augmentation | 99.1% accuracy |
| Unseen generator (Stable Diffusion), StyleGAN-only RGB model | 61.7% accuracy, 24% of fakes caught |
| Unseen generator, NPR-style branch | AUC 0.944 clean, 0.854 at JPEG 70 |
| After adding 400 SD images, held-out SD test | RGB 99.5%, noise 99.3%, NPR 98.3% (seen generator) |
| Fusion (RGB + noise), StyleGAN test | 99.85% vs 99.50% for RGB alone |
| Frequency branch | AUC 0.929 on StyleGAN, 0.60 on SD, no fusion gain |

## Limitations
- Trained on two generators only (StyleGAN, Stable Diffusion). Others, face-swaps and edited photos are untested.
- A StyleGAN-only model missed about 76% of unseen Stable Diffusion faces at the default threshold.
- SD images were resized and the SD test set is small (400 images), so part of the accuracy may be a shortcut.
- UNCERTAIN band and identity cut-off are not calibrated. JPEG tests are simulated.
- Grad-CAM shows model attention, not a measured artifact. Detection is sensitive to face framing.

## Cloud deployment (AWS EC2, CPU)
Zip `api`, `src` and `models`, upload with `scp`, create a venv on the server, install CPU torch,
the packages in `requirements.txt` (use `opencv-python-headless`) and `facenet-pytorch --no-deps`, then run
`python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`. From the laptop open a tunnel:
`ssh -N -i KEY.pem -L 8001:127.0.0.1:8000 ubuntu@SERVER_IP` and set the client's API address to
`http://127.0.0.1:8001`. The API has no authentication and was reachable only through the tunnel.

## Datasets and references
FFHQ; 140k Real and Fake Faces (Kaggle); SFHQ (Synthetic Faces High Quality) part 4;
FaceForensics++ (ICCV 2019); F3-Net (ECCV 2020); Towards Universal Fake Image Detectors (CVPR 2023);
NPR, Tan et al. (CVPR 2024); EfficientNet (ICML 2019); Grad-CAM (ICCV 2017); FaceNet (CVPR 2015).