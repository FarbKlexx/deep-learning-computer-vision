import json
import os
import subprocess
import sys
from pathlib import Path

OUT = Path("results/station2")
GPUS = [1, 2, 3, 4, 5, 6, 7]  # ein Lauf pro GPU
LRS = [3e-5, 1e-4, 3e-4, 1e-3]
TEMPERATURES = [1, 2, 3, 5]
ALPHAS = [0.5, 0.75, 0.9, 0.25, 0]
SEEDS = [1, 2]  # Seed 0 kommt aus den Sweeps
EPOCHS = 10
LONG_EPOCHS = 20  # beste Konfiguration zusätzlich länger trainiert


# alle fertigen Läufe des Students
def results():
    paths = [p for p in OUT.glob("vit_*.json") if not p.stem.endswith(("_history", "_test_preds"))]
    return [json.loads(p.read_text()) for p in paths]


def key(r):
    return (r["lr"], r["T"], r["alpha"], r["seed"], r.get("epochs", EPOCHS))  # ältere Ergebnisse ohne Eintrag


# startet die Läufe parallel und wartet bis alle fertig sind, fertige Läufe werden übersprungen
def run(configs):
    done = [key(r) for r in results()]
    procs = []
    for gpu, (lr, T, alpha, seed, epochs) in zip(GPUS, [c for c in configs if c not in done]):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        cmd = [sys.executable, "-m", "scripts.distill", str(lr), str(T), str(alpha), str(seed), str(epochs)]
        procs.append(subprocess.Popen(cmd, env=env))
    if any([p.wait() != 0 for p in procs]):
        sys.exit("ein Lauf ist fehlgeschlagen")


# bester Lauf nach Val-Accuracy
def best(configs):
    return max([r for r in results() if key(r) in configs], key=lambda r: r["best_val_acc"])


# main-guard for macOS
if __name__ == "__main__":
    # Student ohne KD, Lernraten-Sweep
    sweep = [(lr, 1, 1, 0, EPOCHS) for lr in LRS]
    run(sweep)
    lr = best(sweep)["lr"]

    # Student mit KD, erst die Temperatur, dann alpha bei der besten Temperatur
    sweep = [(lr, T, ALPHAS[0], 0, EPOCHS) for T in TEMPERATURES]
    run(sweep)
    T = best(sweep)["T"]
    sweep += [(lr, T, alpha, 0, EPOCHS) for alpha in ALPHAS[1:]]
    run(sweep)
    alpha = best(sweep)["alpha"]

    # beste Konfiguration mit und ohne KD mit den restlichen Seeds
    run([(lr, 1, 1, seed, EPOCHS) for seed in SEEDS] + [(lr, T, alpha, seed, EPOCHS) for seed in SEEDS])

    # dieselben Konfigurationen mit allen Seeds länger trainiert
    run([(lr, 1, 1, seed, LONG_EPOCHS) for seed in [0] + SEEDS] + [(lr, T, alpha, seed, LONG_EPOCHS) for seed in [0] + SEEDS])

    # Teacher und Benchmark auf einer GPU, wenn sonst nichts mehr läuft
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(GPUS[0])}
    if not (OUT / "teacher.json").exists():
        subprocess.run([sys.executable, "-m", "scripts.teacher_eval"], env=env, check=True)
    if not (OUT / "benchmark.json").exists():
        subprocess.run([sys.executable, "-m", "scripts.benchmark"], env=env, check=True)
