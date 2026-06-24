#Lab 2: Data Poisoning Attack and Defense
#Iris dataset + SVM (multiclass)

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
TEST_SIZE = 0.30
LABEL_POISON_RATE = 0.20
FEATURE_POISON_RATE = 0.20
NOISE_STD = 0.50
DEFENSE_CONTAMINATION_VALUES = [0.05, 0.10, 0.15, 0.20]

OUTPUT_DIR = Path(__file__).resolve().parent


# ==================================================
# POISONING FUNCTIONS
# ==================================================
def poison_multiclass_labels(y, poison_rate=0.20, random_state=42):
    
    y_poisoned = y.copy()
    classes = np.unique(y)
    n_poison = int(poison_rate * len(y))

    rng = np.random.default_rng(random_state)
    poisoned_indices = rng.choice(len(y), size=n_poison, replace=False)

    for index in poisoned_indices:
        possible_wrong_labels = classes[classes != y[index]]
        y_poisoned[index] = rng.choice(possible_wrong_labels)

    return y_poisoned, poisoned_indices


def inject_feature_noise(X, poison_rate=0.20, noise_std=0.50, random_state=42):
    # Gaussian noise added to selected training examples
    X_poisoned = X.astype(float).copy()
    n_poison = int(poison_rate * len(X))

    rng = np.random.default_rng(random_state)
    poisoned_indices = rng.choice(len(X), size=n_poison, replace=False)
    noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=X_poisoned[poisoned_indices].shape,
    )
    X_poisoned[poisoned_indices] += noise

    return X_poisoned, poisoned_indices


def make_svm_model():
    #Create a scaled RBF-kernel SVM classifier
    return make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE),
    )


def evaluate_defense(X_attacked, y_attacked, X_test, y_test, contamination):
    #Detect feature outliers, remove them, train SVM, and evaluate.
    isolation_scaler = StandardScaler()
    X_attacked_scaled = isolation_scaler.fit_transform(X_attacked)

    isolation_forest = IsolationForest(
        contamination=contamination,
        random_state=RANDOM_STATE,
    )
    outlier_predictions = isolation_forest.fit_predict(X_attacked_scaled)
    normal_mask = outlier_predictions != -1

    X_clean = X_attacked[normal_mask]
    y_clean = y_attacked[normal_mask]

    defended_model = make_svm_model()
    defended_model.fit(X_clean, y_clean)
    defended_prediction = defended_model.predict(X_test)
    defended_accuracy = accuracy_score(y_test, defended_prediction)

    return {
        "contamination": contamination,
        "samples_removed": int((~normal_mask).sum()),
        "samples_remaining": int(normal_mask.sum()),
        "defended_model": defended_model,
        "defended_prediction": defended_prediction,
        "defended_accuracy": defended_accuracy,
    }


# ==================================================
# LOAD IRIS DATASET
# ==================================================
data = load_iris()
X = data.data
y = data.target

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
print("Dataset                 : Iris")
print("Number of samples       :", X.shape[0])
print("Number of features      :", X.shape[1])
print("Feature names           :", list(data.feature_names))
print("Classes                 :", list(data.target_names))


# ==================================================
# SPLIT DATASET
# ==================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\nTraining samples       :", len(X_train))
print("Testing samples         :", len(X_test))


# ==================================================
# BASELINE SVM MODEL
# ==================================================
baseline_model = make_svm_model()
baseline_model.fit(X_train, y_train)
baseline_prediction = baseline_model.predict(X_test)
baseline_accuracy = accuracy_score(y_test, baseline_prediction)


# ==================================================
# LABEL-POISONING ATTACK
# ==================================================
y_train_label_poisoned, label_poisoned_indices = poison_multiclass_labels(
    y_train,
    poison_rate=LABEL_POISON_RATE,
    random_state=RANDOM_STATE,
)

label_poisoned_model = make_svm_model()
label_poisoned_model.fit(X_train, y_train_label_poisoned)
label_poisoned_prediction = label_poisoned_model.predict(X_test)
label_poisoned_accuracy = accuracy_score(y_test, label_poisoned_prediction)


# ==================================================
# FEATURE-NOISE ATTACK
# ==================================================
X_train_noisy, feature_poisoned_indices = inject_feature_noise(
    X_train,
    poison_rate=FEATURE_POISON_RATE,
    noise_std=NOISE_STD,
    random_state=RANDOM_STATE,
)

feature_noise_model = make_svm_model()
feature_noise_model.fit(X_train_noisy, y_train)
feature_noise_prediction = feature_noise_model.predict(X_test)
feature_noise_accuracy = accuracy_score(y_test, feature_noise_prediction)


# ==================================================
# COMBINED ATTACK
# ==================================================
y_train_combined_poisoned, combined_poisoned_indices = poison_multiclass_labels(
    y_train,
    poison_rate=LABEL_POISON_RATE,
    random_state=RANDOM_STATE,
)
X_train_combined_noisy, _ = inject_feature_noise(
    X_train,
    poison_rate=FEATURE_POISON_RATE,
    noise_std=NOISE_STD,
    random_state=RANDOM_STATE,
)

combined_model = make_svm_model()
combined_model.fit(X_train_combined_noisy, y_train_combined_poisoned)
combined_prediction = combined_model.predict(X_test)
combined_accuracy = accuracy_score(y_test, combined_prediction)


# ==================================================
# ISOLATION FOREST DEFENSE PARAMETER COMPARISON
# ==================================================
defense_results = []
for contamination in DEFENSE_CONTAMINATION_VALUES:
    defense_results.append(
        evaluate_defense(
            X_train_combined_noisy,
            y_train_combined_poisoned,
            X_test,
            y_test,
            contamination,
        )
    )

# Choose the highest test accuracy. If tied, choose the smaller contamination
# because it discards fewer training samples.
best_defense = sorted(
    defense_results,
    key=lambda result: (-result["defended_accuracy"], result["contamination"]),
)[0]


# ==================================================
# PRINT RESULTS
# ==================================================
print("\n" + "=" * 60)
print("DATA-POISONING ATTACK RESULTS")
print("=" * 60)
print(f"\nBaseline SVM accuracy   : {baseline_accuracy:.4f}")

print("\nLabel-Poisoning Attack")
print("-" * 45)
print(f"Poisoning rate           : {LABEL_POISON_RATE * 100:.0f}%")
print(f"Poisoned labels          : {len(label_poisoned_indices)}")
print(f"Accuracy                 : {label_poisoned_accuracy:.4f}")
print(f"Accuracy drop            : {baseline_accuracy - label_poisoned_accuracy:.4f}")

print("\nFeature-Noise Attack")
print("-" * 45)
print(f"Poisoning rate           : {FEATURE_POISON_RATE * 100:.0f}%")
print(f"Noisy samples            : {len(feature_poisoned_indices)}")
print(f"Noise standard deviation : {NOISE_STD}")
print(f"Accuracy                 : {feature_noise_accuracy:.4f}")
print(f"Accuracy drop            : {baseline_accuracy - feature_noise_accuracy:.4f}")

print("\nCombined Attack")
print("-" * 45)
print(f"Accuracy                 : {combined_accuracy:.4f}")
print(f"Accuracy drop            : {baseline_accuracy - combined_accuracy:.4f}")

print("\n" + "=" * 60)
print("ISOLATION FOREST DEFENSE PARAMETER COMPARISON")
print("=" * 60)
print("Contamination | Removed | Remaining | Accuracy | Recovery")
print("-" * 60)
for result in defense_results:
    recovery = result["defended_accuracy"] - combined_accuracy
    print(
        f"{result['contamination']:13.2f} | "
        f"{result['samples_removed']:7d} | "
        f"{result['samples_remaining']:9d} | "
        f"{result['defended_accuracy']:.4f}  | {recovery:+.4f}"
    )

print("\nBest defense setting")
print("-" * 45)
print(f"Isolation Forest contamination : {best_defense['contamination']:.2f}")
print(f"Samples removed                : {best_defense['samples_removed']}")
print(f"Accuracy before defense        : {combined_accuracy:.4f}")
print(f"Accuracy after defense         : {best_defense['defended_accuracy']:.4f}")
print(
    f"Accuracy recovery              : "
    f"{best_defense['defended_accuracy'] - combined_accuracy:+.4f}"
)
print(
    f"Difference from baseline       : "
    f"{baseline_accuracy - best_defense['defended_accuracy']:.4f}"
)

print("\nFirst 20 original labels:")
print(y_train[:20])
print("\nFirst 20 multiclass-poisoned labels:")
print(y_train_label_poisoned[:20])

print("\n" + "=" * 60)
print("BASELINE SVM CLASSIFICATION REPORT")
print("=" * 60)
print(
    classification_report(
        y_test,
        baseline_prediction,
        target_names=data.target_names,
        zero_division=0,
    )
)

print("\n" + "=" * 60)
print("COMBINED ATTACK CLASSIFICATION REPORT")
print("=" * 60)
print(
    classification_report(
        y_test,
        combined_prediction,
        target_names=data.target_names,
        zero_division=0,
    )
)

print("\n" + "=" * 60)
print("BEST DEFENSE CLASSIFICATION REPORT")
print("=" * 60)
print(
    classification_report(
        y_test,
        best_defense["defended_prediction"],
        target_names=data.target_names,
        zero_division=0,
    )
)


# ==================================================
# TABLES FOR REPORT
# ==================================================
comparison_table = pd.DataFrame(
    {
        "Model Condition": [
            "Baseline SVM",
            "Label Poisoning Only",
            "Feature Noise Only",
            "Combined Poisoning",
            "After Best Defense",
        ],
        "Accuracy": [
            baseline_accuracy,
            label_poisoned_accuracy,
            feature_noise_accuracy,
            combined_accuracy,
            best_defense["defended_accuracy"],
        ],
    }
)
comparison_table["Accuracy Percentage"] = (
    comparison_table["Accuracy"] * 100
).round(2)
comparison_table["Change from Baseline (%)"] = (
    (comparison_table["Accuracy"] - baseline_accuracy) * 100
).round(2)


defense_table = pd.DataFrame(
    {
        "Contamination": [result["contamination"] for result in defense_results],
        "Samples Removed": [result["samples_removed"] for result in defense_results],
        "Samples Remaining": [result["samples_remaining"] for result in defense_results],
        "Accuracy": [result["defended_accuracy"] for result in defense_results],
    }
)
defense_table["Accuracy Percentage"] = (defense_table["Accuracy"] * 100).round(2)
defense_table["Recovery vs Combined (%)"] = (
    (defense_table["Accuracy"] - combined_accuracy) * 100
).round(2)

print("\n" + "=" * 60)
print("FINAL COMPARISON TABLE")
print("=" * 60)
print(comparison_table.to_string(index=False))

print("\n" + "=" * 60)
print("DEFENSE PARAMETER TABLE")
print("=" * 60)
print(defense_table.to_string(index=False))

comparison_table.to_csv(OUTPUT_DIR / "iris_svm_accuracy_comparison.csv", index=False)
defense_table.to_csv(OUTPUT_DIR / "iris_svm_defense_parameter_comparison.csv", index=False)


# ==================================================
# PLOTS REQUIRED FOR REPORT
# ==================================================
plt.figure(figsize=(9, 5))
bars = plt.bar(
    comparison_table["Model Condition"],
    comparison_table["Accuracy Percentage"],
)
plt.title("Iris Dataset: SVM Accuracy Before and After Poisoning/Defense")
plt.xlabel("Model Condition")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=18, ha="right")
for bar, accuracy in zip(bars, comparison_table["Accuracy Percentage"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{accuracy:.2f}%",
        ha="center",
    )
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "iris_svm_accuracy_comparison.png", dpi=300)

plt.figure(figsize=(8, 5))
plt.plot(
    defense_table["Contamination"],
    defense_table["Accuracy Percentage"],
    marker="o",
)
plt.title("Effect of Isolation Forest Contamination on Defense Accuracy")
plt.xlabel("Isolation Forest contamination")
plt.ylabel("Accuracy after defense (%)")
plt.xticks(defense_table["Contamination"])
plt.ylim(0, 100)
for contamination, accuracy in zip(
    defense_table["Contamination"], defense_table["Accuracy Percentage"]
):
    plt.text(contamination, accuracy + 1, f"{accuracy:.2f}%", ha="center")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "iris_svm_defense_parameter_comparison.png", dpi=300)

print("\nSaved report files:")
print("- iris_svm_accuracy_comparison.csv")
print("- iris_svm_defense_parameter_comparison.csv")
print("- iris_svm_accuracy_comparison.png")
print("- iris_svm_defense_parameter_comparison.png")
