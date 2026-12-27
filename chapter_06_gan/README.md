# Generative Adversarial Networks

MNIST generation using generator/discriminator models, with a conditional GAN exercise.

## Files

- `main.py`: original lesson or experiment entry point.
- `exercise.py`: the chapter's practice exercise.
- `models.py`: model definitions; some earlier lesson models are retained.
- `dataset.py`: dataset and preprocessing helpers.
- `training.py`: training and evaluation helpers.
- `learning_steps.py`: forward/backward checks and learning-rate experiments.
- `metrics.py`: running metrics and, where applicable, the distillation loss.

`settings.py` contains the GAN loss-history lists used by `main.py`.

## Data and Checkpoints

MNIST must be available in Data/mnist because the scripts use download=False. exercise.py attempts to load Saved_Model/tamrin_G_model.pth and tamrin_D_model.pth; review its checkpoint-loading section before a new training run.

Data, model checkpoints, and generated outputs are kept out of Git. These are coursework scripts with some commented experiment sections; review the active workflow before running.

## Running

Install the dependencies described in the [root README](../README.md), prepare the required data and checkpoints, then run from this chapter's directory:

```bash
cd chapter_06_gan
python -c "from pathlib import Path; Path('Saved_Model').mkdir(exist_ok=True)"
python main.py
# For the separate exercise, after reviewing its data/checkpoint requirements:
# python exercise.py
```

The local imports and data paths expect the chapter directory as the working directory. Scripts can start data loading or training when executed or imported.

## Status and Origin

Coursework and exercises worked on by Iman Gandomi. File names and local imports were standardized during organization; training logic and experimental choices were retained. See [the code manifest](../docs/code-manifest.json) for file-level organization records.

All imported Python files pass syntax compilation and static local import checks. End-to-end training and reported model performance have not been revalidated in this organized version.
