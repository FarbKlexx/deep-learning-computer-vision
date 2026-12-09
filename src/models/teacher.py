from pathlib import Path

import timm
from peft import PeftModel

TEACHER_NAME = "vit_base_patch16_224"
TEACHER_DIR = Path(__file__).resolve().parents[2] / "results/station1/lr_check/vit_lora_r4_qkv-proj" # bester Lauf aus Station 1


def load_teacher(num_classes):
    vit = timm.create_model(TEACHER_NAME, pretrained=True, num_classes=num_classes)
    model = PeftModel.from_pretrained(vit, TEACHER_DIR)  # Adapter ist eingefroren
    model = model.merge_and_unload()  # LoRA in die Gewichte mergen
    return model.eval()
