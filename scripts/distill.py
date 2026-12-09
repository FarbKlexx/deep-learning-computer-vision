from src.models.distillation import Distillation
import sys

# main-guard for macOS
if __name__ == "__main__":
    lr, T, alpha, seed = sys.argv[1:]
    Distillation(
        lr=float(lr),        # Lernrate für das ganze Netz
        T=float(T),          # Temperatur
        alpha=float(alpha),  # Gewicht der Cross Entropy, 1 = ohne KD
    ).run(out="results/station2", epochs=10, seed=int(seed))
