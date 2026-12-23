<!-- <div align="center"> -->

<h1 align="center">
  [AAAI 2027] WaveFreqAnchor: Wave-Structural Anchoring and Frequency Correction Diffusion for Training-Free Face Restoration
</h1>

<p align="center">
  <b>Zelin Du</b><sup>1</sup>,
  <b>Wenjie Li</b><sup>2</sup>,
  <b>Zhengxue Wang</b><sup>3</sup>,
  <b>Juncheng Li</b><sup>4</sup>,
  <b>Cailing Wang</b><sup>1</sup>,
  <b>Guangwei Gao</b><sup>3†</sup>
</p>

<p align="center">
  <sup>1</sup>Nanjing University of Posts and Telecommunications<br>
  <sup>2</sup>Beijing University of Posts and Telecommunications<br>
  <sup>3</sup>Nanjing University of Science and Technology<br>
  <sup>4</sup>East China Normal University
</p>

<p align="center">
  <a href="">
    <img src="https://img.shields.io/badge/Project-Page-1f72ff?style=for-the-badge&logo=githubpages&logoColor=white" alt="Project Page">
  </a>
  <a href="https://arxiv.org/abs/2608.06717">
    <img src="https://img.shields.io/badge/arXiv-2605.12013-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv">
  </a>
</p>

⭐ If WaveFreqAnchor is helpful for your research, please consider starring this repository or citing our paper. Thanks! 🤗

---

### Method Overview

<p align="center">
  <img src="./assets/framework.png" width="100%" alt="Overview of WaveFreqAnchor">
</p>

### Visual Results

#### Synthetic Face Super-Resolution

<p align="center">
  <img src="./assets/synthetic.png" width="100%" alt="Synthetic face super-resolution results">
</p>

#### Real-World Face Restoration

<p align="center">
  <img src="./assets/realworld.png" width="100%" alt="Real-world face restoration results">
</p>


### Dependencies and Installation

- Python 3.10
- PyTorch 2.7.1
- CUDA 12.8

```bash
git clone https://github.com/Klive017/WaveFreqAnchor.git
cd WaveFreqAnchor

conda create -n wavefreqanchor python=3.10 -y
conda activate wavefreqanchor

pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install facenet-pytorch==2.6.0 --no-deps
```

### Quick Inference

#### Download Pre-trained Model

Download the pre-trained FFHQ diffusion model (`ffhq_10m.pt`) from [DPS](https://github.com/DPS2022/diffusion-posterior-sampling) and place it in `./models/`.

#### Prepare Testing Data

- **Synthetic Face Super-Resolution:** We use a fixed subset of 1,000 images from [CelebA-HQ](https://github.com/tkarras/progressive_growing_of_gans) at 256 × 256 resolution (random seed 17). Bicubic downsampling with anti-aliasing followed by bicubic upsampling is performed during inference.
- **Real-World Face Restoration:** Following [CodeFormer](https://github.com/sczhou/CodeFormer), we evaluate on LFW-Test, WIDER-Test and WebPhoto-Test. Please download LFW-Test and WebPhoto-Test from [GFP-GAN](https://xinntao.github.io/projects/gfpgan) and WIDER-Test from [CodeFormer](https://shangchenzhou.com/projects/CodeFormer/).

Please organize the testing data as follows:

```text
data/
├── synthetic/
│   └── HR/
└── realworld/
    ├── LFW/
    ├── Wider-Test/
    └── WebPhoto_cropped_faces/
```

#### Testing

**Synthetic Face Super-Resolution (4×, 8×, 16×)**

```bash
python scripts/run_synthetic.py
```

**Real-World Face Restoration**

```bash
python scripts/run_realworld.py
```

**Single Image Inference**

```bash
# Synthetic face super-resolution
python inference.py --img_path ./data/synthetic/HR/example.jpg --mode synthetic --scale 4

# Real-world face restoration
python inference.py --img_path ./data/realworld/LFW/example.png --mode real
```

The restored images will be saved in `./results/`.

### Acknowledgements

Our work is based on [guided-diffusion](https://github.com/openai/guided-diffusion), [DPS](https://github.com/DPS2022/diffusion-posterior-sampling) and [WaveFormer](https://github.com/ZishanShu/WaveFormer). We thank the authors for their excellent work.


### Citation
If this work is helpful for your research, please consider citing the following BibTeX entry.

    @inproceedings{du2027wavefreqanchor,
      title={WaveFreqAnchor: Wave-Structural Anchoring and Frequency Correction Diffusion for Training-Free Face Restoration},
      author={Du, Zelin and Li, Wenjie and Wang, Zhengxue and Li, Juncheng and Wang, Cailing and Gao, Guangwei},
      booktitle={AAAI},
      year={2027}
    }

