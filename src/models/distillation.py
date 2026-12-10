import timm
import torch
import torch.nn.functional as F
from torch import nn

from src.data.augmentation import train_transform
from src.models.experiment import Experiment
from src.models.teacher import load_teacher
from src.utils.device import get_device

STUDENT_NAME = "vit_tiny_patch16_224"


class Distillation(Experiment):
    def __init__(self, lr, T=1.0, alpha=1.0, epochs=10, student=STUDENT_NAME):
        self.lr = lr
        self.T = T
        self.alpha = alpha
        self.student = student
        self.loss_function = nn.KLDivLoss(reduction="batchmean")
        short = student.split("_patch")[0]  # z. B. vit_tiny
        if alpha == 1:
            self.name = f"{short}_lr{lr:g}"  # ohne KD
        else:
            self.name = f"{short}_kd_T{T:g}_a{alpha:g}_lr{lr:g}"
        if epochs != 10:
            self.name += f"_e{epochs}"  # 10 Epochen ohne Zusatz im Namen
        self.config = {"student": student, "lr": lr, "T": T, "alpha": alpha, "epochs": epochs}

    def build_model(self, num_classes):
        vit = timm.create_model(self.student, pretrained=True, num_classes=num_classes)
        self.data_cfg = timm.data.resolve_model_data_config(vit)
        # Teacher nur für KD laden, nicht Teil des Students
        if self.alpha < 1:
            self.teacher = load_teacher(num_classes).to(get_device())
        return vit

    def transforms(self):
        size = self.data_cfg["input_size"][-2:]
        train_tf = train_transform(size, self.data_cfg["mean"], self.data_cfg["std"])
        eval_tf = timm.data.create_transform(**self.data_cfg, is_training=False)
        return train_tf, eval_tf

    def param_groups(self, model):
        # ganzes Netz wird mit einer Lernrate trainiert
        return [{"params": list(model.parameters()), "lr": self.lr}]

    def train_loss(self, model, images, labels):
        student_logits = model(images)
        student_target_loss = F.cross_entropy(student_logits, labels)
        if self.alpha == 1:
            return student_target_loss

        # Teacher bekommt denselben Batch, ohne Gradienten
        with torch.no_grad():
            teacher_logits = self.teacher(images)

        soft_teacher = F.softmax(teacher_logits / self.T, dim=-1)
        soft_student = F.log_softmax(student_logits / self.T, dim=-1)
        distillation_loss = self.loss_function(soft_student, soft_teacher) * (self.T ** 2)

        return self.alpha * student_target_loss + (1 - self.alpha) * distillation_loss
