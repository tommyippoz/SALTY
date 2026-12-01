# Answers RQ2.
#  RQ2. Is ensemble learning crafting base-learners that show a low occurrence of common-mode failures
#  i.e., promote failure diversity?

import copy
import os
import typing
from pathlib import Path

import matplotlib.pyplot as plt
import numpy
import pandas
import sklearn.metrics
from confens.classifiers.ConfidenceBoosting import ConfidenceBoosting
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import ExtraTreeClassifier, DecisionTreeClassifier

# Static vars
DATA_PATH = "../../salty_data/datasets/custom_data"
OUT_FOLDER = "../../salty_data/RQ1"
ArrayDict = typing.Dict[str, numpy.ndarray]

# ----------------------- UTILITY FUNCTIONS -------------------------------
def load(dir_, item) -> ArrayDict:
    """
    Loads NPY to an ArrayDict
    :param item:
    :return:
    """
    result = {
        x: typing.cast(numpy.ndarray, numpy.load(dir_ / f'{item}_{x}.npy', allow_pickle=True))
        for x in ['train', 'val', 'test']
    }
    for x in result:
        result[x] = numpy.nan_to_num(result[x], nan=0.0, posinf=0.0, neginf=0.0)
    return result

def dataname_to_numpy(dataset_name:str, encode:bool=False):
    """
    Load the dataset from the numpy files.
    :param dataset_name: str
    :return: ArrayDict
    """
    dir_ = Path(os.path.join(DATA_PATH, dataset_name))
    features = load(dir_, 'N') if dir_.joinpath('N_train.npy').exists() else None
    labels = load(dir_, 'y')
    if encode:
        encoder = LabelEncoder()
        labels["train"] = encoder.fit_transform(labels["train"])
        labels["val"] = encoder.transform(labels["val"])
        labels["test"] = encoder.transform(labels["test"])
    else:
        encoder = None
    return features, labels, encoder

def get_ensembles():
    estimators = [
        ('dt', DecisionTreeClassifier()),
        ('gnb', make_pipeline(StandardScaler(), GaussianNB())),
        ('lda', LinearDiscriminantAnalysis()),
        ('knn', KNeighborsClassifier(n_neighbors=5)),
        ('mlp', MLPClassifier(alpha=1, max_iter=1000, random_state=42))
    ]
    return [('ada', AdaBoostClassifier(n_estimators=100)),
            ('rf', RandomForestClassifier(n_estimators=100)),
            ('rf_mf', RandomForestClassifier(n_estimators=100, max_samples=0.5)),
            ('cboost', ConfidenceBoosting(clf=ExtraTreeClassifier(), n_base=20)),
            ('stack', StackingClassifier(estimators=estimators, final_estimator=ExtraTreeClassifier()))
    ]

def get_estimators(clf):
    if hasattr(clf, "estimators_"):
        return clf.estimators_
    pass

def make_plot(name, tag, data, res, out_path):
    n, bins, patches = plt.hist(data, bins=numpy.arange(0, 1 + res, res), density=True)
    plt.close()
    bins_mean = [0.5 * (bins[i] + bins[i + 1]) for i in range(len(n))]
    plt.scatter(bins_mean, n, s=1)
    plt.plot(bins_mean, n)
    plt.title(str(tag) + "\nDifficulty " + str(len(data)) + " items, average difficulty: " + str(
        round(numpy.average(data), 4)))
    plt.xlabel("difficulty")
    plt.ylabel("probability distribution")
    plt.savefig(os.path.join(out_path, name), bbox_inches='tight')
    plt.close()

# ----------------------- END UTILITY FUNCTIONS -------------------------------

# Main script
if __name__ == '__main__':

    with open(os.path.join(OUT_FOLDER, "ens_vs_ind_scores.csv"), "w") as f:
        f.write("dataset,clf,ens,ind,diff\n")

    # Iterating over datasets
    for d_name in os.listdir(DATA_PATH):
        print("------------- Processing %s ----------------" % d_name)
        try:
            features, label, encoder = dataname_to_numpy(d_name, encode=True)
            res_path = os.path.join(OUT_FOLDER, d_name)
            if not os.path.exists(res_path):
                os.mkdir(res_path)
                for (clf_name, e_clf) in get_ensembles():
                    clf = copy.deepcopy(e_clf)
                    try:
                        clf.fit(features["train"], label["train"])
                        y_pred = clf.predict(features["test"])
                        b_acc = sklearn.metrics.accuracy_score(label["test"], y_pred)
                        pred_df = pandas.DataFrame(data=label["test"], columns=["true_label"])
                        pred_df["ens_pred"] = y_pred
                        best_bacc_est = 0
                        est_list = get_estimators(clf)
                        clf_errors = []
                        for est in est_list:
                            y_pred = est.predict(features["test"])
                            clf_errors.append(1*(y_pred != label["test"]))
                            pred_df["est_" + str(len(pred_df.columns) - 2)] = y_pred
                            e_b_acc = sklearn.metrics.accuracy_score(label["test"], y_pred)
                            if e_b_acc > best_bacc_est:
                                best_bacc_est = e_b_acc

                        print("%s,%s,%.4f,%.4f" %
                              (d_name, clf_name, b_acc, best_bacc_est))


                        # Print difficulty plot
                        plot_res = 0.1 if len(est_list) >= 20 else 0.2
                        clf_errors = numpy.array(clf_errors).transpose()
                        clf_errors = numpy.average(clf_errors, axis=1)
                        make_plot(clf_name + "_difficulty.png", "", clf_errors, plot_res, res_path)

                        # Print CSV data
                        pred_df["difficulty"] = clf_errors
                        #pred_df.to_csv(os.path.join(res_path, clf_name + "_fullscores.csv"), index=False)

                        with open(os.path.join(OUT_FOLDER, "ens_vs_ind_customscores.csv"), "a") as f:
                            f.write(d_name + "," + clf_name + "," + str(b_acc) + "," + str(e_b_acc) +
                                    "," + str(numpy.average(clf_errors)) + "\n")

                    except:
                        print("Error")
        except:
            print("Regression Dataset")