# Knowledge Distillation

Teacher/student CNNs on CIFAR-10, a distillation loss, and training helpers.

## Files

- `main.py`: original lesson or experiment entry point.
- `exercise.py`: the original `Main_Tamrin.py` exercise.
- `models.py`: model definitions; some earlier lesson models are retained.
- `dataset.py`: dataset and preprocessing helpers.
- `training.py`: training and evaluation helpers.
- `learning_steps.py`: forward/backward checks and learning-rate experiments.
- `metrics.py`: running metrics and, where applicable, the distillation loss.

## Data and Checkpoints

CIFAR-10 must be available in Data/cifar10. main.py loads Saved_Model/Teacher_model_81_52.pth before student training. Train or supply a compatible teacher first. exercise.py is a carried-over MNIST CNN exercise, rather than a separate distillation experiment.

Data, model checkpoints, and generated outputs are kept out of Git. These are coursework scripts with some commented experiment sections; review the active workflow before running.

## Running

Install the dependencies described in the [root README](../README.md), prepare the required data and checkpoints, then run from this chapter's directory:

```bash
cd chapter_07_knowledge_distillation
python -c "from pathlib import Path; Path('Saved_Model').mkdir(exist_ok=True)"
python main.py
# For the separate exercise, after reviewing its data/checkpoint requirements:
# python exercise.py
```

The local imports and data paths expect the chapter directory as the working directory. Scripts can start data loading or training when executed or imported.

## Status and Origin

Imported from `Codes_for_Hosam/Fasl_Learning`, identified by Iman Gandomi as code he worked on. Names and local imports were standardized during organization; training logic and experimental choices were retained. See [the source map](../docs/source-map.json) for file-level provenance.

All imported Python files pass syntax compilation and static local import checks. End-to-end training and reported model performance have not been revalidated in this organized version.
