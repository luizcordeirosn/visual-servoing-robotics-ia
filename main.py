from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from src.vision_lib.geometry_service import GeometryService

geometry = GeometryService()


def process_labels(label_path):
    path = Path(label_path)
    if not path.exists():
        print(f"WARN: Folder {label_path} not found.")
        return

    txt_files = list(path.glob("*.txt"))
    print(f"Processing {len(txt_files)} files in: {label_path}")

    for txt_file in txt_files:
        with open(txt_file, "r") as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            obb_line = geometry.get_obb_from_yolo(line)
            if obb_line:
                new_lines.append(obb_line)

        with open(txt_file, "w") as f:
            f.write("\n".join(new_lines))


def plot_log(log_file):
    raw_data = geometry.read_log(log_file)

    data = np.array(raw_data)

    error_u = data[:, 1]
    error_v = data[:, 2]
    error_depth = data[:, 3]

    t = np.linspace(0, len(data) / 30, len(data))

    fig1, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]}
    )

    ax_top.plot(t, error_u, label="Error U", color="royalblue", linewidth=1.5)
    ax_top.plot(t, error_v, label="Error V", color="orange", linewidth=1.5)
    ax_top.set_title("Visual Servoing: Translation Errors Over Time")
    ax_top.set_ylabel("Error (pixels)")
    ax_top.legend(loc="upper right")
    ax_top.grid(True, linestyle="--", alpha=0.7)

    ax_bot.plot(
        t,
        error_depth,
        label="Error Depth",
        color="forestgreen",
        linewidth=1.5,
    )
    ax_bot.set_title("Visual Servoing: Depth/Scale Convergence")
    ax_bot.set_xlabel("Time (s)")
    ax_bot.set_ylabel("Scale Error")
    ax_bot.legend(loc="upper right")
    ax_bot.grid(True, linestyle="--", alpha=0.7)

    plt.show()


def main():
    # base_path = Path("coco")

    # folders_to_process = ["labels/train2017", "labels/val2017"]

    # for folder in folders_to_process:
    #     full_path = base_path / folder
    #     process_labels(full_path)

    # print("Conversion completed successfully!")
    plot_log("visual_servoing_log.txt")


if __name__ == "__main__":
    main()
