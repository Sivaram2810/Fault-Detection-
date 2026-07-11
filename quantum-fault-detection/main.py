"""Quantum Intelligence-based Fault Detection and Isolation for electrical networks.

This script builds a synthetic fault dataset, trains a PennyLane QNN with angle
encoding, trains a classical SVM baseline, and saves comparison plots to the
results/ folder.
"""

from pathlib import Path

import matplotlib

# Use a non-interactive backend so the script runs in headless environments.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC


# Global configuration for reproducibility and plot outputs.
SEED = 42
CLASS_NAMES = ["Normal", "Line Fault", "Load Fault", "Generation Fault"]
RESULTS_DIR = Path("results")


# Generate a synthetic dataset that mimics electrical network fault conditions.
def generate_synthetic_fault_data(samples_per_class: int = 75, seed: int = SEED):
    rng = np.random.default_rng(seed)

    class_specs = [
        # Normal operating region.
        {
            "mean": [1.00, 0.95, 50.00, 0.98],
            "std": [0.03, 0.05, 0.10, 0.01],
            "clip": [(0.85, 1.15), (0.70, 1.20), (49.50, 50.50), (0.90, 1.00)],
        },
        # Line faults tend to reduce voltage and power factor while increasing current.
        {
            "mean": [0.78, 1.55, 49.40, 0.68],
            "std": [0.05, 0.12, 0.25, 0.08],
            "clip": [(0.55, 1.00), (1.10, 2.20), (48.50, 50.00), (0.40, 0.90)],
        },
        # Load faults typically show a moderate drop in voltage and a rise in current.
        {
            "mean": [0.88, 1.25, 49.75, 0.80],
            "std": [0.04, 0.10, 0.18, 0.06],
            "clip": [(0.70, 1.05), (0.90, 1.80), (49.10, 50.30), (0.55, 0.95)],
        },
        # Generation faults often produce over-voltage and frequency deviations.
        {
            "mean": [1.10, 0.78, 50.55, 0.90],
            "std": [0.04, 0.08, 0.20, 0.05],
            "clip": [(0.95, 1.25), (0.50, 1.10), (50.00, 51.20), (0.75, 1.00)],
        },
    ]

    features, labels = [], []

    for label, spec in enumerate(class_specs):
        class_samples = rng.normal(loc=spec["mean"], scale=spec["std"], size=(samples_per_class, 4))

        # Keep the synthetic samples in realistic electrical ranges.
        for column, (low, high) in enumerate(spec["clip"]):
            class_samples[:, column] = np.clip(class_samples[:, column], low, high)

        features.append(class_samples)
        labels.append(np.full(samples_per_class, label, dtype=int))

    X = np.vstack(features)
    y = np.concatenate(labels)
    return X, y


# Build the quantum circuit used as a feature extractor for classification.
def build_qnn(n_qubits: int = 4, n_layers: int = 2):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="autograd")
    def quantum_feature_map(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return qml.probs(wires=range(n_qubits))

    return quantum_feature_map


# Convert quantum probabilities into class logits with a trainable readout layer.
def qnn_forward(sample, quantum_model, quantum_weights, readout_weights, readout_bias):
    quantum_probs = quantum_model(sample, quantum_weights)
    return pnp.dot(quantum_probs, readout_weights) + readout_bias


# Softmax is used to convert logits into class probabilities.
def softmax(logits):
    shifted = logits - pnp.max(logits)
    exp_values = pnp.exp(shifted)
    return exp_values / pnp.sum(exp_values)


# Cross-entropy loss for the QNN training loop.
def qnn_loss(quantum_model, quantum_weights, readout_weights, readout_bias, X_batch, y_batch):
    total_loss = 0.0
    for sample, label in zip(X_batch, y_batch):
        logits = qnn_forward(sample, quantum_model, quantum_weights, readout_weights, readout_bias)
        probs = softmax(logits)
        total_loss = total_loss - pnp.log(probs[int(label)] + 1e-10)
    return total_loss / len(X_batch)


# Predict class labels with the trained QNN.
def qnn_predict(quantum_model, quantum_weights, readout_weights, readout_bias, X_data):
    probabilities = []
    for sample in X_data:
        logits = qnn_forward(sample, quantum_model, quantum_weights, readout_weights, readout_bias)
        probabilities.append(np.asarray(softmax(logits), dtype=float))

    probabilities = np.vstack(probabilities)
    predictions = np.argmax(probabilities, axis=1)
    return predictions, probabilities


# Save the accuracy comparison chart.
def plot_accuracy_comparison(qnn_acc, svm_acc, results_dir: Path):
    fig, ax = plt.subplots(figsize=(7, 5))
    model_names = ["QNN", "SVM"]
    scores = [qnn_acc, svm_acc]
    bars = ax.bar(model_names, scores, color=["#4f46e5", "#f97316"], width=0.6)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Comparison")
    ax.grid(axis="y", alpha=0.2)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.02,
            f"{score:.2%}",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    fig.tight_layout()
    fig.savefig(results_dir / "accuracy_comparison_bar_chart.png", dpi=200)
    plt.close(fig)


# Save the confusion matrix for QNN predictions.
def plot_qnn_confusion_matrix(y_true, y_pred, results_dir: Path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("QNN Confusion Matrix")
    fig.tight_layout()
    fig.savefig(results_dir / "qnn_confusion_matrix.png", dpi=200)
    plt.close(fig)


# Save the training loss curve for the QNN optimizer.
def plot_loss_curve(loss_history, results_dir: Path):
    fig, ax = plt.subplots(figsize=(7, 5))
    epochs = np.arange(1, len(loss_history) + 1)
    ax.plot(epochs, loss_history, color="#7c3aed", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("QNN Loss Curve")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "qnn_loss_curve.png", dpi=200)
    plt.close(fig)


# Train the hybrid QNN using gradient descent.
def train_qnn(X_train_q, y_train, seed: int = SEED):
    n_qubits = 4
    n_layers = 2
    n_classes = len(CLASS_NAMES)
    n_readout_features = 2**n_qubits

    quantum_model = build_qnn(n_qubits=n_qubits, n_layers=n_layers)
    rng = np.random.default_rng(seed)

    quantum_weights = pnp.array(
        rng.normal(loc=0.0, scale=0.3, size=(n_layers, n_qubits, 3)), requires_grad=True
    )
    readout_weights = pnp.array(
        rng.normal(loc=0.0, scale=0.4, size=(n_readout_features, n_classes)), requires_grad=True
    )
    readout_bias = pnp.array(np.zeros(n_classes), requires_grad=True)

    X_train_q = pnp.array(X_train_q, requires_grad=False)
    y_train = pnp.array(y_train, requires_grad=False)

    optimizer = qml.GradientDescentOptimizer(stepsize=0.12)
    loss_history = []
    num_epochs = 25

    def objective(w_quantum, w_readout, b_readout):
        return qnn_loss(quantum_model, w_quantum, w_readout, b_readout, X_train_q, y_train)

    for epoch in range(1, num_epochs + 1):
        (quantum_weights, readout_weights, readout_bias), loss_value = optimizer.step_and_cost(
            objective, quantum_weights, readout_weights, readout_bias
        )
        loss_history.append(float(loss_value))

        # Print a short progress update so training is easy to monitor in terminal.
        if epoch == 1 or epoch % 5 == 0 or epoch == num_epochs:
            print(f"Epoch {epoch:02d}/{num_epochs} | QNN Loss: {float(loss_value):.4f}")

    return quantum_model, quantum_weights, readout_weights, readout_bias, loss_history


# Main execution pipeline.
def main():
    np.random.seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Create the synthetic fault dataset and split it into train and test sets.
    X, y = generate_synthetic_fault_data(samples_per_class=75, seed=SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=SEED,
        stratify=y,
    )

    # Scale data for the QNN so features map cleanly to rotation angles.
    quantum_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
    X_train_q = quantum_scaler.fit_transform(X_train)
    X_test_q = quantum_scaler.transform(X_test)

    # Train the classical SVM baseline on the same split.
    svm_model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale"))
    svm_model.fit(X_train, y_train)
    svm_predictions = svm_model.predict(X_test)
    svm_accuracy = accuracy_score(y_test, svm_predictions)

    # Train the QNN with gradient descent.
    quantum_model, quantum_weights, readout_weights, readout_bias, loss_history = train_qnn(
        X_train_q, y_train, seed=SEED
    )

    # Evaluate the QNN on the test set.
    qnn_predictions, _ = qnn_predict(
        quantum_model,
        quantum_weights,
        readout_weights,
        readout_bias,
        X_test_q,
    )
    qnn_accuracy = accuracy_score(y_test, qnn_predictions)

    # Save the requested plots for reporting and presentation use.
    plot_accuracy_comparison(qnn_accuracy, svm_accuracy, RESULTS_DIR)
    plot_qnn_confusion_matrix(y_test, qnn_predictions, RESULTS_DIR)
    plot_loss_curve(loss_history, RESULTS_DIR)

    # Print the final accuracies in the terminal.
    print("\nFinal Test Accuracy")
    print(f"QNN: {qnn_accuracy:.4f}")
    print(f"SVM: {svm_accuracy:.4f}")
    print(f"Plots saved to: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
