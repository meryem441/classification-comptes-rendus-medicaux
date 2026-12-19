"""Fonctions d'évaluation communes, importées par les notebooks des phases 8, 10 et 12."""
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score


def calculer_scores(model, x, y):
    """Accuracy, F1 macro, F1 pondéré et top-3 accuracy d'un modèle entraîné."""
    y_pred = model.predict(x)
    # Le SVM ne donne pas de probabilités : ses scores de décision suffisent pour classer les spécialités
    proba = model.predict_proba(x) if hasattr(model, "predict_proba") else model.decision_function(x)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro"),
        "f1_pondere": f1_score(y, y_pred, average="weighted"),
        "top3_accuracy": top_k_accuracy_score(y, proba, k=3, labels=model.classes_),
    }


def tracer_confusion(y, y_pred, classes, titre, chemin):
    """Matrice de confusion : classes réelles en lignes, classes prédites en colonnes."""
    mat = confusion_matrix(y, y_pred, labels=classes)
    plt.figure(figsize=(11, 9))
    sns.heatmap(mat, annot=True, square=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.xlabel("Spécialité prédite")
    plt.ylabel("Spécialité réelle")
    plt.title(titre)
    plt.tight_layout()
    plt.savefig(chemin, dpi=150)
    plt.show()
    return mat
