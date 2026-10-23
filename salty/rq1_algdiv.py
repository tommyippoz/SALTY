# ANSWERS RQ1.
# Are data or algorithm diversity enough to ensure failure diversity
# i.e., generate base-learners with non-overlapping difficulty functions?

import glob

import numpy
import pandas
from sklearn.metrics import mean_absolute_error, max_error, r2_score
from sklearn.preprocessing import LabelEncoder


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

if __name__ == '__main__':

    files = glob.glob("../../salty_data/clf_scores/fulldataset/all/*_predictions.csv")

    c_map, c_type, c_subtype, clf_names = get_clf_mappings()

    # Containers for aggregate values
    overalls = {x: None for x in get_similarities([], [], [], [], None).keys()}
    group_similarity = {x: numpy.zeros((len(c_subtype), len(c_subtype), 2)) for x in get_similarities([], [], [], [], None).keys()}

    # Iterating over datasets
    for dname in files:

        print("Processing %s" % dname)

        encoder = LabelEncoder()
        df = pandas.read_csv(dname)
        base_label = df["true_label"].to_numpy()
        label = encoder.fit_transform(base_label)

        predictions = {clf: encoder.transform(df[clf + "_pred"].to_numpy()) for clf in clf_names}
        conf = {clf: df[clf + "_cent"].to_numpy() for clf in clf_names}

        # All similarities
        similarity = numpy.asarray([[get_similarities(predictions[v1], predictions[v2],
                                                      conf[v1], conf[v2], label)
                                     for v1 in clf_names] for v2 in clf_names])
        for m_name in similarity[0, 0].keys():
            new_obj = numpy.asarray([[similarity[i, j][m_name]
                                        for i in range(0, len(clf_names))]
                                        for j in range(0, len(clf_names))])
            if overalls[m_name] is None:
                overalls[m_name] = new_obj
            else:
                overalls[m_name] += new_obj

        # Group similarities
        for i in range(0, len(c_subtype.keys())):
            st1_indexes = [clf_names.index(x) for x in c_subtype[list(c_subtype.keys())[i]]]
            for j in range(0, len(c_subtype.keys())):
                if i != j:
                    st2_indexes = [clf_names.index(x) for x in c_subtype[list(c_subtype.keys())[j]]]
                    rel_items = [similarity[i, j] for i in st1_indexes for j in st2_indexes if i != j]
                    for m_name in similarity[0, 0].keys():
                        data_points = [x[m_name] for x in rel_items]
                        group_similarity[m_name][i][j][0] += numpy.average(data_points)
                        group_similarity[m_name][i][j][1] += numpy.std(data_points)

    # Averaging totals
    for m_name in overalls.keys():
        overalls[m_name] = overalls[m_name] / len(files)
        numpy.savetxt(m_name + "_all.csv", overalls[m_name],
                      header=','.join(str(item) for item in clf_names), delimiter=",")

    # Averaging subgroups
    for m_name in group_similarity.keys():
        group_similarity[m_name] = group_similarity[m_name] / len(files)
        numpy.savetxt(m_name + "_pergroup_avg.csv", group_similarity[m_name][:, :, 0],
                    header=','.join(str(item) for item in c_subtype.keys()), delimiter=",")
        numpy.savetxt(m_name + "_pergroup_std.csv", group_similarity[m_name][:, :, 1],
                      header=','.join(str(item) for item in c_subtype.keys()), delimiter=",")
