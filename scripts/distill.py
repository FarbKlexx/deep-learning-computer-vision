from src.models.distillation import Distillation
import sys

# main-guard for macOS
if __name__ == "__main__":
    lr, T, alpha, seed = sys.argv[1:5]
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 10  # optional, Standard 10
    Distillation(
        lr=float(lr),        # Lernrate für das ganze Netz
        T=float(T),          # Temperatur
        alpha=float(alpha),  # Gewicht der Cross Entropy, 1 = ohne KD
        epochs=epochs,
    ).run(out="results/station2", epochs=epochs, seed=int(seed))
