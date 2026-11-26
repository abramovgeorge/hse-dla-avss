# Audio-Visual Source Separation

<p align="center">
  <a href="#about">About</a> •
  <a href="#installation">Installation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#demo">Demo</a>
</p>

## About

This project separates the speech of two speakers. RTFS-Net uses video of a speaker’s lip movements to isolate that speaker’s voice from the audio mixture.

## Installation

### 1. Get the repository and create a virtual environment
Clone the repository

```text
git clone https://github.com/abramovgeorge/hse-dla-avss.git
cd hse-dla-avss
```
Create a virtual environment
```text
pip install uv
uv venv --python 3.12
```
Activate the virtual environment

```bash
source .venv/bin/activate
```
### 2. Install requirements
```text
uv pip install numpy==1.26.4 Cython==3.0.12 setuptools==75.8.0 wheel
uv pip install --no-build-isolation-package pesq -r requirements.txt
python -c "import torch, torchaudio; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```
### 3. Download the pretrained weights

```text
python download_weights.py --url "https://drive.google.com/file/d/11zpLXfthzIicY5GiGVH35q-RdmNRfUs-/view?usp=sharing"
```
## How To Use
### 1. Run inference with your dataset

Set `DATA_DIR` to the directory containing `audio/` and `mouths/`. Each mixture filename must contain the two speaker IDs in order, separated by an underscore.

```text
NameOfTheDirectoryWithUtterances/
├── audio/
│   ├── mix/
│   │   ├── FirstSpeakerID1_SecondSpeakerID1.wav
│   │   ├── FirstSpeakerID2_SecondSpeakerID2.wav
│   │   └── ...
│   ├── s1/  # Optional reference audio for the first speaker
│   │   ├── FirstSpeakerID1_SecondSpeakerID1.wav
│   │   ├── FirstSpeakerID2_SecondSpeakerID2.wav
│   │   └── ...
│   └── s2/  # Optional reference audio for the second speaker
│       ├── FirstSpeakerID1_SecondSpeakerID1.wav
│       ├── FirstSpeakerID2_SecondSpeakerID2.wav
│       └── ...
└── mouths/  # One mouth-crop video per speaker ID
    ├── FirstSpeakerID1.npz
    ├── SecondSpeakerID1.npz
    ├── FirstSpeakerID2.npz
    ├── SecondSpeakerID2.npz
    └── ...
```

Audio files can use `.wav`, `.flac`, or `.mp3`. For each mixture, provide both corresponding `.npz` files. Reference directories `s1/` and `s2/` are optional for inference. To evaluate the predictions, provide both reference tracks with the same filename, including the extension, as the mixture.

```bash
export MPLBACKEND=Agg
DATA_DIR="PATH_TO_DATASET" # for example "$PWD/dataset"
OUTPUT_DIR="PATH_TO_PREDICTIONS" # for example "$PWD/predictions"

python inference.py datasets=custom_dir \
  "datasets.custom.dataset_root=\"$DATA_DIR\"" \
  "inferencer.save_path=\"$OUTPUT_DIR\"" \
  dataloader.batch_size=1 'metrics.inference=[]'
```
### 2. Evaluate the predictions
Place clean reference tracks in `s1/` and `s2/` alongside `mix/`. Use the original mixture filename for both tracks. Pass the directory containing `mix/`, `s1/`, and `s2/` to `--gt_dir`.

```text
python calc_metrics.py --gt_dir "$DATA_DIR/audio" --pred_dir "$OUTPUT_DIR/custom"
```
### 3. Training
By default, `train.py` looks for the training and validation data under `data/dla_dataset/`.

Run the commands from the repository root after setting up the virtual environment and training dataset.

```text
python train.py writer.run_name=rtfs_baseline
```
## Demo
Open `demo.ipynb` in a **fresh Google Colab runtime** for an example of how to run the inference and evaluation scripts.

## Links

See our [Comet ML project](https://www.comet.com/abramov-g-evg/hse-dla-avss/) for experiment runs and results.
