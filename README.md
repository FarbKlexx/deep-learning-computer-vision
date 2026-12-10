# Deep Learning for Computer Vision: Bildklassifikation mit ViT und CNN

Uni-Projekt im Modul *Deep Learning for Computer Vision*. Bildklassifikation mit Vision Transformern und CNNs in PyTorch.

## Setup

Voraussetzung ist Python 3.13 oder neuer. Installation entweder mit [uv](https://docs.astral.sh/uv/) oder mit pip.

**uv** (nutzt `pyproject.toml` und `uv.lock`):

```bash
uv sync
```

**pip** (nutzt `requirements.txt`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Neue Abhängigkeiten in beiden Dateien eintragen: mit `uv add <paket>` in `pyproject.toml` und von Hand in `requirements.txt`.

## Ordner-Struktur

- `data/`: Datensätze (nicht im Repo)
- `src/data/`: Dataset-Klassen und Transforms
- `src/models/`: Modell-Code
- `src/training/`: Trainer und Evaluation
- `src/utils/`: Hilfsfunktionen
- `scripts/`: ein Skript pro Experiment, direkt ausführen per Bash
- `notebooks/`: Exploration
- `results/station1/` bis `results/station3/`: Metriken und Plots (Checkpoints werden nicht committet)
- `report/station1/`: LaTeX-Ausarbeitung

## Architektur

### Generische Files

Die folgenden Dateien sind generisch und enthalten wiederverwendbare Funktionen die von allen Modell-Trainingsläufen benutzt werden, um vergleichbare Ergebnisse sicherzustellen. Sie abstrahieren die konkrete implementation:

- `loading.py`: Lädt den gewählten Datensatz (tanganke/sun397) von Huggingface und bereitet DataLoaders für das Training vor
- `trainer.py`: Enthält die Trainingsloop
- `evaluation.py`: Evaluierung eines Modells
- `experiment.py`: Abstrakte Klasse von der jedes Modell erbt, damit die Struktur gleich bleibt unabhängig vom Modell
- `seed.py`: Setzt den Seed für einen Trainingslauf (Initialisierung, Reihenfolge der Batches, Augmentierung). Der Seed für den Train/Val-Split in `loading.py` bleibt davon unberührt

### Modelle

Die folgenden Dateien enthalten die eigentlichen Modelle, sie erben alle von `experiment.py`:

- `linear_probing.py`
- `vit_lora.py`
- `cnn.py`
- `distillation.py`: Student (ViT-Ti) mit und ohne Knowledge Distillation. Mit `alpha=1` wird nur mit Cross Entropy trainiert, mit `alpha<1` kommt der Teacher dazu

`teacher.py` lädt den Teacher für die Distillation. Das ist der beste Lauf aus Station 1 (ViT-B mit LoRA), der Adapter wird dafür in die Gewichte gemerged.

Die Trainingsparameter werden in dem Ausführungs-Skript eines  entsprechenden Modells gesetzt. Um sie zu verändern müssen diese Dateien direkt bearbeitet werden. Nur `distill.py` bekommt Lernrate, Temperatur, alpha, Seed und optional die Anzahl der Epochen (Standard 10) als Argumente.

## Skripte ausführen

Aus dem Projektordner:

```bash
uv run python -m scripts.<name>   # mit uv
python -m scripts.<name>          # mit pip, bei aktivierter .venv
```

Beispiel für den CNN-Lauf:

```bash
uv run python -m scripts.cnn_finetune
python -m scripts.cnn_finetune
```

WICHTIG: Für die Datenanalyse und -bereinigung das Jupyter Notebook unter `notebooks/dataset_analysis.ipynb` VOR dem Training ausführen. Es erzeugt die Datei `drop.json`, die beschreibt welche Datenpunkte beim Training ausgelassen werden. Wenn der Seed verändert wird muss das Skript auf jeden Fall erneut gestartet werden. Ansonsten liegt die Datei für den Seed 67 im Repo vor.

### Station 2

Die Ergebnisse landen in `results/station2/`. Reihenfolge:

```bash
# Teacher auf Val und Test auswerten
uv run python -m scripts.teacher_eval

# Student trainieren: Lernrate, Temperatur, alpha, Seed, optional Epochen
uv run python -m scripts.distill 3e-4 1 1 0      # ohne KD (alpha=1, Temperatur wird nicht benutzt)
uv run python -m scripts.distill 3e-4 2 0.5 0    # mit KD
uv run python -m scripts.distill 3e-4 2 0.5 0 20 # mit KD, 20 Epochen

# Parameter, FLOPs und Durchsatz der Modelle messen
uv run python -m scripts.benchmark
```

Alle Läufe für Station 2 auf einmal (Sweeps, Wiederholungen mit drei Seeds, längere Läufe mit 20 Epochen, Teacher und Benchmark):

```bash
uv run python -m scripts.sweep
```

Das Skript startet die Läufe parallel auf den GPUs aus `GPUS` und wählt nach jeder Stufe die beste Konfiguration über die Val-Accuracy von Seed 0. Läufe, deren Ergebnis schon in `results/station2/` liegt, werden übersprungen.

## ML-Server

Wir trainieren auf dem ML2 Server der HSBI.

`ml2-ifm-min.ad.fh-bielefeld.de` (Ubuntu 24.04)

- GPU: 8× NVIDIA A16 15 GB VRAM
- CPU: AMD EPYC 9124, 16 Kerne / 32 Threads
- RAM: 188 GB
- Speicher: 6,4 TB frei

## Quellen

Der Quellcode dieses Projektes orientiert sich an den folgenden Quellen, sowie den offiziellen Dokus der verwendeten Bibliotheken.

### PyTorch- und Huggingface Dokumentationen

#### Generische Architektur

- [Python abc](https://docs.python.org/3/library/abc.html)
- [Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)

#### Trainings- und Evaluationsloop

- [Training with PyTorch](https://docs.pytorch.org/tutorials/beginner/introyt/trainingyt.html)
- [Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [Optimizing Model Parameter](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
- [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

#### Optimizer, Scheduler, etc

- [torch.optim](https://docs.pytorch.org/docs/2.15/optim.html)
- [AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html)
- [CosineAnnealingLR](https://docs.pytorch.org/docs/2.15/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)

#### Daten und Augmentierung

- [Datasets](https://huggingface.co/docs/datasets/main/en/index)
- [DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)
- [Transforms v2](https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_getting_started.html)

#### ViT

- [timm](https://huggingface.co/docs/timm/index)

#### LoRA

- [PEFT-LoRA](https://huggingface.co/docs/peft/package_reference/lora)
- [Apply LoRA on timm-Model](https://huggingface.co/docs/peft/developer_guides/custom_models)

#### Knowledge Distillation

- [Knowledge Distillation for Computer Vision](https://huggingface.co/docs/transformers/tasks/knowledge_distillation_for_image_classification)
- [Knowledge Distillation Tutorial](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
- [KLDivLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.KLDivLoss.html)

#### Teacher und Student

- [PeftModel.from_pretrained](https://huggingface.co/docs/peft/package_reference/peft_model)
- [LoRA merge_and_unload](https://huggingface.co/docs/peft/developer_guides/lora)
- [timm Quickstart](https://huggingface.co/docs/timm/quickstart)
- [vit_tiny_patch16_224.augreg_in21k_ft_in1k](https://huggingface.co/timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k)
- [vit_base_patch16_224.augreg2_in21k_ft_in1k](https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k)

#### Reproduzierbarkeit

- [Reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html)
- [Randomness in multi-process data loading](https://docs.pytorch.org/docs/2.15/data.html)

#### Effizienz

- [PyTorch Benchmark](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)
- [torch.utils.benchmark](https://docs.pytorch.org/docs/2.15/benchmark_utils.html)
- [FlopCounterMode](https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py)

#### Auswertung

- [pandas.crosstab](https://pandas.pydata.org/docs/reference/api/pandas.crosstab.html)

### Hyperparameter der Distillation

Die Werte für Temperatur und alpha sind nicht selbst gewählt, sondern stammen aus den folgenden Quellen. alpha ist bei uns das Gewicht der Cross Entropy, in den Quellen heißt das Gewicht des Distillation-Terms meist lambda (alpha = 1 - lambda).

- [Hinton et al. 2015, Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531): Temperatur und Faktor T², T = 1 ist die normale Softmax
- [Touvron et al. 2021, DeiT](https://arxiv.org/abs/2012.12877): T = 3 und lambda = 0.1 (alpha = 0.9)
- [Knowledge Distillation for Computer Vision](https://huggingface.co/docs/transformers/tasks/knowledge_distillation_for_image_classification): T = 5 und lambda = 0.5 (alpha = 0.5)
- [Knowledge Distillation Tutorial](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html): T = 2 und Gewicht der Cross Entropy 0.75 (alpha = 0.75)
- [Beyer et al. 2022, A good teacher is patient and consistent](https://arxiv.org/abs/2106.05237): Teacher und Student bekommen dasselbe augmentierte Bild

Die Lernraten für den Student sind dieselben wie bei Linear Probing und ResNet50 in Station 1.

## AI-Disclaimer

In diesem Projekt wurde an einigen Stellen generative KI genutzt, unter anderem um das Projekt-Setup (Ordner- und Klassenstruktur, Hilfsklassen wie `device.py` und `uv`/`pip` Setup), sowie eine saubere und einheitliche Dokumentation des Codes zu erstellen. Das gesamte Projekt stammen aus den eigenen Händen der Autoren und orientiert sich an den offiziellen Dokumentationen.
