#graphs.py

import matplotlib.pyplot as plt

def graph_weight_time(data):
    plt.figure(figsize=(12, 5))
    plt.plot(data["PC_Elapsed_ms"], data["Weight_g"])
    plt.xlabel("Time (ms)")
    plt.ylabel("Weight (g)")
    plt.title("Weight vs Time")
    plt.grid(True)
    plt.show()


def graph_PT_total_time(data):
    plt.figure(figsize=(12, 5))
    plt.plot(data["PC_Elapsed_ms"], data["PT_Total"])
    plt.xlabel("Time (ms)")
    plt.ylabel("PT_Total Value")
    plt.title("PT_Total vs Time")
    plt.grid(True)
    plt.show()


def graph_16PT_time(data):
    plt.figure(figsize=(14, 7))

    for i in range(1, 17):
        plt.plot(
            data["PC_Elapsed_ms"],
            data[f"PT{i}"],
            label=f"PT{i}"
        )

    plt.xlabel("Time (ms)")
    plt.ylabel("Phototransistor Reading")
    plt.title("Phototransistor Readings vs Time")
    plt.legend(ncol=4)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def graph_training_loss(history):
    plt.figure(figsize=(12, 5))
    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title("MLP Training and Validation Loss")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()