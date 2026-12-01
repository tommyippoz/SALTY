# ANSWERS RQ1.
# Are data or algorithm diversity enough to ensure failure diversity
# i.e., generate base-learners with non-overlapping difficulty functions?

import glob
import os

import numpy
import pandas
from matplotlib import pyplot as plt
from sklearn.metrics import mean_absolute_error, max_error, r2_score
from sklearn.preprocessing import LabelEncoder

OUT_FOLDER = "../../salty_data/RQ1/boxplots_cf_improvement"

COMBINATIONS = [["knn", "svm"], ["knn", "tabpfn_v3"], ["LogReg", "svm"], ["xrfm", "tangos"],
                ["xgboost", "modernNCA"], ["xgboost", "tabpfn_v3"], ["excelformer", "dcn2"],
                ["dcn2", "tabicl_v2"], ["tabpfn_v3", "tabicl_v2"]]

def get_similarities(v1, v2, v1_c, v2_c, label) -> dict:
    if len(v1) == 0 or len(v2) == 0:
        return {"L2": 0, "Cosine": 0, "%different": 0, "mae": 0, "max_e": 0, "r2": 0,
                "cov": 0, "cf%f1": 0, "cf%f2": 0, "cf": 0, "comb_c": 0, "cf_c": 0, "cf_impr_over_single":0}
    else:
        v1_score = 1 * (v1 == label)
        v2_score = 1 * (v2 == label)
        err1 = numpy.average(1-v1_score)
        err2 = numpy.average(1-v2_score)
        v1v2_conf = v1_c*v2_c
        cfs = numpy.average((1-v1_score)*(1-v2_score))
        if (min(err1, err2) - cfs) / min(err1, err2) > 0.999:
            print("HOHOHOOOO")
        return {"L2": numpy.linalg.norm(v1 - v2),
                "Cosine": numpy.dot(v1, v2) / (numpy.linalg.norm(v1) * numpy.linalg.norm(v2)),
                "%different": (v1 != v2).sum()/float(v1.size),
                "mae": mean_absolute_error(v1, v2),
                "max_e": max_error(v1, v2),
                "r2": r2_score(v1, v2),
                "cov": numpy.cov(v1_score, v2_score)[0, 1],
                "cf%f1": cfs / (numpy.average(1-v1_score)),
                "cf%f2": cfs / (numpy.average(1-v2_score)),
                "cf": cfs,
                "cf_impr_over_single": (min(err1, err2) - cfs) / min(err1, err2),
                "comb_c": numpy.average(v1v2_conf),
                "cf_c": numpy.average(v1v2_conf*(1-v1_score)*(1-v2_score))}

if __name__ == '__main__':

    files = glob.glob("../../salty_data/clf_scores/rq4_scores/*_test_scores.csv")

    clf_names = ["knn", "LogReg", "svm", "xrfm", "RandomForest", "xgboost", "resnet",
                 "tangos", "excelformer", "dcn2", "modernNCA", "tabicl_v2", "tabpfn_v3"]

    family_map = {"knn": "F1.1", "LogReg": "F1.2", "svm": "F1.3", "xrfm": "F1.4", "RandomForest": "F1.5",
                  "xgboost": "F1.6", "resnet": "F2.1", "tangos": "F2.2", "excelformer": "F2.3",
                  "dcn2": "F2.4", "modernNCA": "F2.5", "tabicl_v2": "F3.2", "tabpfn_v3": "F3.1"}

    with open(os.path.join(OUT_FOLDER, "anomalous_values.csv"), "w") as f:
        f.write("dataset,clf1,clf2,miscred\n")

    # Containers for aggregate values
    sim_dicts = []
    # Iterating over datasets
    err = 0
    i = 0
    for dname in files:

        print("Processing %s" % dname)

        encoder = LabelEncoder()
        df = pandas.read_csv(dname)
        base_label = df["true_label"].to_numpy()
        label = encoder.fit_transform(base_label)
        try:
            predictions = {clf: encoder.transform(df[clf + "_pred"].to_numpy()) for clf in clf_names}
            conf = {clf: df[clf + "_cent"].to_numpy() for clf in clf_names}

            # All similarities
            similarity = numpy.asarray([[get_similarities(predictions[v1], predictions[v2],
                                                          conf[v1], conf[v2], label)
                                         for v1 in clf_names] for v2 in clf_names])
            new_data = numpy.asarray([[similarity[i, j]["cf_impr_over_single"] for j in range(0, len(clf_names))]
                                            for i in range(0, len(clf_names))])
            # check for strange values (very high)
            for i in range(0, len(clf_names)):
                for j in range(0, len(clf_names)):
                    if new_data[i, j] > 0.9:
                        with open(os.path.join(OUT_FOLDER, "anomalous_values.csv"), "a") as f:
                            f.write(dname + "," + clf_names[i] + "," + clf_names[j] + "," + str(new_data[i, j]) + "\n")
            sim_dicts.append(new_data)
        except:
            print("err")
            err += 1

    if not os.path.exists(OUT_FOLDER):
        os.mkdir(OUT_FOLDER)

    for i in range(0, len(clf_names)):
        for j in range(i+1, len(clf_names)):
            data_points = [sim_dicts[k][i, j] for k in range(0, len(sim_dicts))]
            fig = plt.figure(num=1, clear=True)
            ax = fig.add_subplot()
            ax.boxplot(data_points)
            ax.set_ylabel('misc red')
            plt.title('Common Failures boxplot [' + clf_names[i] + "; " + clf_names[j] + "]")
            plt.savefig(os.path.join(OUT_FOLDER, "BoxPlot_[" + clf_names[i] + "; " + clf_names[j] + "].png"))

    data_points = []
    for x in COMBINATIONS:
        x_i = clf_names.index(x[0])
        y_i = clf_names.index(x[1])
        data_points.append([sim_dicts[k][x_i, y_i] for k in range(0, len(sim_dicts))])
    data_points = numpy.asarray(data_points).T
    fig = plt.figure(num=1, clear=True)
    fig.set_size_inches(7, 4)
    ax = fig.add_subplot()
    ax.boxplot(data_points)
    cols = [family_map[x[0]] + "\n" + family_map[x[1]] for x in COMBINATIONS]
    df = pandas.DataFrame(data=data_points, columns=cols)
    ax = df.boxplot()
    ax.set_ylabel('misc red')
    plt.savefig(os.path.join(OUT_FOLDER, "BoxPlot_Bulk.png"))

