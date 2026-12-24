<h1><picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/banner-dark.svg">
  <img src=".github/banner-light.svg" alt="TB classifier: reads a chest X-ray as healthy, sick or TB" width="100%">
</picture></h1>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25599671.svg)](https://doi.org/10.5281/zenodo.25599671)

**Sorts chest X-rays into healthy, sick (not TB) or tuberculosis,** using a VGG16 network pre-trained on ImageNet and a small classifier trained on the public TBX11K dataset.

> For research and learning only. It is not a medical device and must not be used for diagnosis.

## Results

The [training report](reports/documentation.md) records **98.53% accuracy** on 680 test X-rays:

| Class | Precision | Recall | Test images |
|---|---|---|---|
| Healthy | 97.71% | 99.67% | 300 |
| Sick, not TB | 99.33% | 99.00% | 300 |
| TB | 98.67% | 92.50% | 80 |

## Try it

The trained model and 30 sample X-rays are included. You need Python and 7-Zip (`brew install p7zip` or `apt install p7zip-full`).

```sh
git clone --depth 1 https://github.com/BSSE23029/VGG16-Transfer-Learning
cd VGG16-Transfer-Learning
7z x model/model.zip -omodel/
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python classify_images.py
```

Each image in `input/` is labelled with a confidence score and copied to `output/health`, `output/sick` or `output/tb`. To test your own, drop them into `input/`.

## How it works

```mermaid
flowchart LR
  X[X-ray, 224 × 224] --> V[VGG16, frozen] -->|25,088 features| D[Dense 256] --> O[Dropout] --> S[Healthy, sick or TB]
```

VGG16 already knows edges, textures and shapes, so only the small classifier at the end needs training. Mixed precision (`float16`) keeps training memory down.

The [report](reports/documentation.md) covers the full-size 512 × 512 training run, with every curve. To explore the logs yourself:

```sh
tensorboard --logdir artifacts/logs
```

## Team

Adil Shahzad, Mukarram Raza and Uzair Abdullah, supervised by [Dr. Muhammad Asif](https://itu.edu.pk/faculty-itu/muhammad-asif/) at Information Technology University, Lahore.

## Data credit

The sample X-rays in `input/` come from the [TBX11K dataset](https://mmcheng.net/tb/) by Yun Liu, Yu-Huan Wu, Yunfeng Ban, Huifang Wang and Ming-Ming Cheng, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The GPL license below covers the code, not these images.

The published paper is on the [research page](https://razadev.pages.dev/research/) of Mukarram Raza, software engineer.

## License

[GPL-3.0](LICENSE)
