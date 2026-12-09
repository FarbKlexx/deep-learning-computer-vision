import json
from pathlib import Path

import timm
from torch import nn

from src.data.loading import load_raw, make_loaders
from src.models.teacher import load_teacher
from src.training.evaluation import evaluate, predict
from src.utils.device import get_device

OUT = Path("results/station2")

# main-guard for macOS
if __name__ == "__main__":
    device = get_device()
    train_hf, val_hf, test_hf = load_raw()
    teacher = load_teacher(train_hf.features["label"].num_classes).to(device)

    eval_tf = timm.data.create_transform(**timm.data.resolve_model_data_config(teacher), is_training=False)
    _, val_dl, test_dl = make_loaders(train_hf, val_hf, test_hf, eval_tf, eval_tf)  # train_dl wird nicht gebraucht

    criterion = nn.CrossEntropyLoss()
    val = evaluate(teacher, val_dl, criterion, device)
    test = evaluate(teacher, test_dl, criterion, device)
    result = {"name": "teacher", "val_acc": val["acc"], "test_acc": test["acc"], "test_loss": test["loss"]}
    print(result)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "teacher.json").write_text(json.dumps(result, indent=2))
    (OUT / "teacher_test_preds.json").write_text(json.dumps(predict(teacher, test_dl, device)))
