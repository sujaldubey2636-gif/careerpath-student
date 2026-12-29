import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score
from .data_processing import ROLES, SEED
from .train_model import models, split


def evaluate(df):
    train, test, y_train, y_test = split(df)
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    fitted = models()
    scores, matrices, weights = {}, {}, {}
    for name, pipe in fitted.items():
        cv = cross_val_score(pipe, train, y_train, cv=folds, scoring="f1_macro")
        pipe.fit(train, y_train)
        pred = pipe.predict(test)
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
        scores[name] = {"Train accuracy": pipe.score(train, y_train),
                        "Test accuracy": accuracy_score(y_test, pred),
                        "Precision": p, "Recall": r, "F1": f,
                        "CV F1": cv.mean(), "CV SD": cv.std()}
        labels = ROLES.index
        matrices[name] = pd.DataFrame(confusion_matrix(y_test, pred, labels=labels),
                                      index=labels, columns=labels)
        weights[name] = pd.Series(pipe[-1].feature_importances_,
                                  index=pipe[0].get_feature_names_out()).sort_values()
    results = pd.DataFrame(scores).T
    return results, matrices, weights, fitted, results["CV F1"].idxmax()


if __name__ == "__main__":
    from .data_processing import load
    print(evaluate(load())[0].to_string())
