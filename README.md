# Deep Learning Course

Hands-on PyTorch coursework and experiments covering image classification, sequence modeling, generative models, knowledge distillation, and computer vision.

## Current Contents

Six chapters contain coursework implementations and exercises that I worked on during learning and practice. These are educational experiments, including adaptations and exercises; they are presented as coursework rather than original research contributions.

| Chapter | Topic | Current contents |
| --- | --- | --- |
| [01](chapter_01_mlp_regression/) | MLP & Regression | Planned - placeholder |
| [02](chapter_02_mlp_classification/) | MLP Classification | Planned - placeholder |
| [03](chapter_03_cnn/) | CNNs | CIFAR-10 CNN and feature maps; MNIST exercise |
| [04](chapter_04_rnn/) | RNN / LSTM / GRU | HAR sequence models and a regression exercise |
| [05](chapter_05_transformer/) | Transformers | HAR Transformer and learning-rate experiments |
| [06](chapter_06_gan/) | GANs | MNIST generation and conditional GAN exercise |
| [07](chapter_07_knowledge_distillation/) | Knowledge Distillation | CIFAR-10 teacher/student models and distillation |
| [08](chapter_08_computer_vision/) | Computer Vision | Stanford Dogs / ResNet-18 setup and image preprocessing |
| [09](chapter_09_nlp/) | NLP | Planned - placeholder |
| [10](chapter_10_audio_processing/) | Audio Processing | Planned - placeholder |
| [11](chapter_11_gnn/) | GNNs | Planned - placeholder |

Imported code has been organized and syntax-checked. Some entry points run exploratory steps, visualization, or checkpoint-dependent workflows rather than full training. End-to-end execution and performance have not been revalidated; each chapter README describes its current requirements.

## Setup

Create and activate a Python virtual environment, then install the packages listed in [requirements.txt](requirements.txt):

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements list is derived from source imports and is not a tested version lock. PyTorch and torchvision must be compatible with each other and with the intended CPU/CUDA environment.

## Data and Execution

Datasets and checkpoints are stored locally. Prepare the data described in the chosen chapter's README; many dataset constructors use `download=False`.

Run each script from its own chapter directory, because its imports and paths are chapter-local:

```bash
cd chapter_04_rnn
python -c "from pathlib import Path; Path('Saved_Model').mkdir(exist_ok=True)"
python main.py
```

The RNN example requires the UCI HAR Dataset under `chapter_04_rnn/Data/UCI HAR Dataset/`. The CNN, GAN, and distillation chapters have additional checkpoint or dataset requirements; review their READMEs before running.

Some scripts open Matplotlib windows and retain a standard-library `turtle` import, so a desktop Python installation with Tk support may be required. Older whole-model checkpoint loads may need review when changing PyTorch versions.

## Source Organization

| Topic | Chapter directory |
| --- | --- |
| Convolutional neural networks | `chapter_03_cnn` |
| Recurrent neural networks | `chapter_04_rnn` |
| Transformers | `chapter_05_transformer` |
| Generative adversarial networks | `chapter_06_gan` |
| Knowledge distillation | `chapter_07_knowledge_distillation` |
| Computer vision | `chapter_08_computer_vision` |

Files use descriptive names such as `models.py`, `dataset.py`, `training.py`, and `exercise.py`. Local imports were updated to match. See [docs/code-manifest.json](docs/code-manifest.json) for the organized file list, content hashes, and transformation records.

Dataset copies, saved weights, Python caches, and duplicate local scaffolding were not included in this import. Existing unimplemented chapters remain marked as planned.

## License

See the existing [MIT License](LICENSE).
