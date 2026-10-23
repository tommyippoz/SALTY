# ANSWERS RQ1.
# Are data or algorithm diversity enough to ensure failure diversity
# i.e., generate base-learners with non-overlapping difficulty functions?

import copy
import glob
import os
import typing
from pathlib import Path
import numpy
import pandas
import sklearn.metrics
from confens.classifiers.ConfidenceBoosting import ConfidenceBoosting
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, AdaBoostClassifier
from sklearn.metrics import mean_absolute_error, max_error, r2_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import ExtraTreeClassifier, DecisionTreeClassifier

import matplotlib.pyplot as plt

# Static vars
DATA_PATH = ["../../salty_data/clf_scores/partition1_results",
             "../../salty_data/clf_scores/partition2_results"]
OUT_FOLDER = "../../salty_data/RQ2"

# ----------------------- UTILITY FUNCTIONS -------------------------------
def get_similarities(v1, v2, v1_c, v2_c, label) -> dict:
    if len(v1) == 0 or len(v2) == 0:
        return {"L2": 0, "Cosine": 0, "%different": 0, "mae": 0, "max_e": 0, "r2": 0,
                "cov": 0, "cf%f1": 0, "cf%f2": 0, "cf": 0, "comb_c": 0, "cf_c": 0}
    else:
        v1_score = 1 * (v1 == label)
        v2_score = 1 * (v2 == label)
        v1v2_conf = v1_c*v2_c
        cfs = numpy.average((1-v1_score)*(1-v2_score))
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
                "comb_c": numpy.average(v1v2_conf),
                "cf_c": numpy.average(v1v2_conf*(1-v1_score)*(1-v2_score))}

def get_clf_mappings():
    """
    Gets Three dicts with groups of classifiers
    :return:
    """
    map_df = pandas.read_csv("clfs_mapping.csv")
    clf_dict = map_df.to_dict("index")
    type_dict = {}
    for x in map_df["type"].unique():
        type_dict[x] = [y for y in map_df[map_df["type"] == x]["clf"]]
    subtype_dict = {}
    for x in map_df["subtype"].unique():
        subtype_dict[x] = [y for y in map_df[map_df["subtype"] == x]["clf"]]
    clf_names = [y for x in subtype_dict.values() for y in x]
    return clf_dict, type_dict, subtype_dict, clf_names

# ----------------------- END UTILITY FUNCTIONS -------------------------------

# Main script for data diversity analysis
if __name__ == '__main__':

    # General Values
    c_map, c_type, c_subtype, clf_names = get_clf_mappings()
    metrics = [x for x in get_similarities([], [], [], [], None).keys()]

    # Containers for aggregate values
    overall = {clf: [] for clf in clf_names}

    valid_items = 0
    # Iterating over datasets
    for dname in os.listdir(DATA_PATH[0]):

        if dname.endswith("_predictions.csv"):
            print("Processing %s" % dname)
            encoder = LabelEncoder()
            valid_items += 1

            # Read Data1
            df = pandas.read_csv(os.path.join(DATA_PATH[0], dname))
            base_label = df["true_label"].to_numpy()
            label = encoder.fit_transform(base_label)
            predictions_data1 = {clf: encoder.transform(df[clf + "_pred"].to_numpy()) for clf in clf_names}
            conf_data1 = {clf: df[clf + "_cent"].to_numpy() for clf in clf_names}

            # Read Data2
            df = pandas.read_csv(os.path.join(DATA_PATH[1], dname))
            predictions_data2 = {clf: encoder.transform(df[clf + "_pred"].to_numpy()) for clf in clf_names}
            conf_data2 = {clf: df[clf + "_cent"].to_numpy() for clf in clf_names}

            # Compute Similarity and Update
            similarity = {clf:get_similarities(predictions_data1[clf], predictions_data2[clf],
                                conf_data1[clf], conf_data2[clf], label) for clf in clf_names}
            for clf in clf_names:
                overall[clf].append(similarity[clf])

    # Averaging totals
    df_met = pandas.DataFrame(data=clf_names, columns=['clfs'])
    for m_name in metrics:
        value_mat = numpy.zeros((len(clf_names), valid_items))
        for i in range(0, len(clf_names)):
            for j in range(0, valid_items):
                value_mat[i, j] = overall[clf_names[i]][j][m_name]
        std_mat = numpy.std(value_mat, axis=1)
        value_mat = numpy.average(value_mat, axis=1)
        df_met[m_name + "_avg"] = value_mat
        df_met[m_name + "_std"] = std_mat

    df_met.to_csv(os.path.join(OUT_FOLDER, m_name + "_datadiv.csv"), index=False)
