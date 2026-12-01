import subprocess
import re
import os
import pandas as pd
import matplotlib.pyplot as plt

EXE_PATH = "./mandelbrot.exe"
RESULTS_DIR = "benchmark_results_mandelbrot"
THREADS_LIST = [2, 3, 4, 5, 6, 7, 8, 16]
VIEWS = [1, 2]

def run_mandelbrot(threads: int, view: int):
    cmd = [EXE_PATH, "-t", str(threads), "-v", str(view)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Ошибка при запуске {' '.join(cmd)}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    out = res.stdout

    serial_match = re.search(r"\[mandelbrot serial\]:\s*\[([0-9.]+)\]\s*ms", out)
    thread_match = re.search(r"\[mandelbrot thread\]:\s*\[([0-9.]+)\]\s*ms", out)
    speedup_match = re.search(r"\(([0-9.]+)x speedup from \d+ threads\)", out)
    per_thread_matches = re.findall(r"\[thread (\d+)\]:\s*([0-9.]+)\s*ms", out)

    if not (serial_match and thread_match and speedup_match):
        raise ValueError(f"Не удалось распарсить вывод для threads={threads}, view={view}:\n{out}")

    serial_ms = float(serial_match.group(1))
    thread_ms = float(thread_match.group(1))
    speedup = float(speedup_match.group(1))

    # В main.cpp мандат вызывается 5 раз подряд; берем последний прогон (последние `threads` записей)
    last_run_times = [float(t) for _, t in per_thread_matches[-threads:]] if per_thread_matches else []

    return {
        "View": view,
        "Threads": threads,
        "Serial_ms": serial_ms,
        "Thread_ms": thread_ms,
        "Speedup": speedup,
        "MinWorker_ms": min(last_run_times) if last_run_times else None,
        "MaxWorker_ms": max(last_run_times) if last_run_times else None,
        "ImbalanceRatio": (max(last_run_times) / min(last_run_times)) if last_run_times and min(last_run_times) > 0 else None,
        "PerThread_ms": ";".join(f"{t:.3f}" for t in last_run_times),
    }

def build_plots(df: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # График 1: Speedup vs Threads для View 1 и View 2
    ax1 = axes[0]
    for view in VIEWS:
        sub = df[df["View"] == view].sort_values("Threads")
        ax1.plot(sub["Threads"], sub["Speedup"], marker="o", linewidth=2, label=f"View {view}")

    max_t = max(THREADS_LIST)
    ideal_x = list(range(1, 9))
    ax1.plot(ideal_x, ideal_x, linestyle="--", color="gray", alpha=0.7, label="Ideal Linear (1..8)")
    ax1.set_title("Speedup vs Number of Threads")
    ax1.set_xlabel("Number of Threads")
    ax1.set_ylabel("Speedup (Serial / Parallel)")
    ax1.set_xticks(THREADS_LIST)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    # График 2: Разброс времени между самым быстрым и самым медленным потоком (балансировка нагрузки)
    ax2 = axes[1]
    for view in VIEWS:
        sub = df[df["View"] == view].sort_values("Threads")
        if sub["ImbalanceRatio"].notna().any():
            ax2.plot(sub["Threads"], sub["ImbalanceRatio"], marker="s", linewidth=2, label=f"View {view} (Max/Min worker)")

    ax2.axhline(1.0, linestyle="--", color="gray", alpha=0.7, label="Ideal Balance (1.0)")
    ax2.set_title("Thread Load Imbalance (Max / Min Worker Time)")
    ax2.set_xlabel("Number of Threads")
    ax2.set_ylabel("Max Worker Time / Min Worker Time")
    ax2.set_xticks(THREADS_LIST)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plot_path = os.path.join(out_dir, "mandelbrot_benchmark_plot.png")
    plt.savefig(plot_path, dpi=200)
    print(f"График сохранен: {plot_path}")

def main():
    if not os.path.exists(EXE_PATH):
        raise FileNotFoundError(f"Исполняемый файл {EXE_PATH} не найден. Сначала выполните 'make'.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    records = []

    for view in VIEWS:
        print(f"=== Запуск бенчмарка для View {view} ===")
        for t in THREADS_LIST:
            row = run_mandelbrot(t, view)
            records.append(row)
            print(
                f"View {view} | Threads={t:2d} | Serial={row['Serial_ms']:7.3f} ms | "
                f"Parallel={row['Thread_ms']:7.3f} ms | Speedup={row['Speedup']:5.2f}x | "
                f"Imbalance={row['ImbalanceRatio']:.2f}" if row["ImbalanceRatio"] else
                f"View {view} | Threads={t:2d} | Serial={row['Serial_ms']:7.3f} ms | "
                f"Parallel={row['Thread_ms']:7.3f} ms | Speedup={row['Speedup']:5.2f}x"
            )

    df = pd.DataFrame(records)
    csv_path = os.path.join(RESULTS_DIR, "mandelbrot_benchmark_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nCSV-отчет сохранен: {csv_path}")

    build_plots(df, RESULTS_DIR)

if __name__ == "__main__":
    main()
