# ANSWERS RQ1.
# Are data or algorithm diversity enough to ensure failure diversity
# i.e., generate base-learners with non-overlapping difficulty functions?

import glob
import os

import numpy
import pandas
from sklearn.metrics import mean_absolute_error, max_error, r2_score
from sklearn.preprocessing import LabelEncoder

OUT_FOLDER = "../../salty_data/RQ2"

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
        #print("\t%.4f\t %.4f\t %.4f" % (err1, err2, cfs))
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

    # Containers for aggregate values
    overalls = {x: None for x in get_similarities([], [], [], [], None).keys()}

    # Iterating over datasets
    err = 0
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

            for m_name in similarity[0, 0].keys():
                new_obj = numpy.asarray([[similarity[i, j][m_name]
                                            for i in range(0, len(clf_names))]
                                            for j in range(0, len(clf_names))])
                if overalls[m_name] is None:
                    overalls[m_name] = new_obj
                else:
                    overalls[m_name] += new_obj
        except:
            print("err")
            err += 1

    # Averaging totals
    for m_name in overalls.keys():
        overalls[m_name] = overalls[m_name] / (len(files) - err)
        numpy.savetxt(os.path.join(OUT_FOLDER, m_name + "_rq4_v2.csv"), overalls[m_name],
                      header=','.join(str(item) for item in clf_names), delimiter=",")
