# Answers RQ3.
# Are there any options to make classifiers trustworthy?

import os

import numpy
import pandas
import sklearn.metrics
from confens.utils.classifier_utils import expected_calibration_error
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from salty.rejector.PredictionRejector import PredictionRejector

# Static vars
DATA_PATH = "../../salty_data/clf_scores/rq4_scores"
OUT_FOLDER = "../../salty_data/RQ4"
CLF_NAMES = ["knn", "LogReg", "svm", "xrfm", "RandomForest", "xgboost", "resnet",
             "tangos", "excelformer", "dcn2", "modernNCA", "tabicl_v2", "tabpfn_v3"]
FILENAME = "rq4_scores_alldatasets.csv"

# ----------------------- UTILITY FUNCTIONS -------------------------------

def build_rejectors(rej_dict) -> dict:
    """
    Creates and trains the rejector object
    :param rej_dict:
    :return:
    """
    for tag in rej_dict.keys():
        if isinstance(rej_dict[tag], dict):
            rej = PredictionRejector(rej_dict[tag]["perc"], rej_dict[tag]["alr"], rej_dict[tag]["asc"])
            rej.fit(rej_dict[tag]["pred"], rej_dict[tag]["true"], rej_dict[tag]["conf_scores"])
            rej_dict[tag]["rejector_obj"] = rej
    return rej_dict

def compute_omission_metrics(y_true: numpy.ndarray, y_fcc: numpy.ndarray, y_clean: numpy.ndarray) -> dict:
    """
    Assumes that y_fcc may have omissions, labeled as 'reject_tag'
    :param y_true: the ground truth labels
    :param y_fcc: the prediction of the FCC
    :param reject_tag: the tag used to label rejections, default is None
    :return: a dictionary of metrics
    """
    met_dict = {}
    met_dict['phi'] = numpy.count_nonzero(y_fcc == None) / len(y_true)
    met_dict['aw'] = sum(y_true == y_fcc) / len(y_true)
    met_dict['ew'] = sum((y_true != y_fcc) & (y_fcc != None)) / len(y_true)
    met_dict['useful_phi'] = sum((y_true != y_clean) & (y_fcc == None)) / len(y_true)
    return met_dict

# ----------------------- END UTILITY FUNCTIONS -------------------------------

# Main script
if __name__ == '__main__':

    existing_exps = None
    if os.path.exists(os.path.join(OUT_FOLDER, FILENAME)):
        existing_exps = pandas.read_csv(os.path.join(OUT_FOLDER, FILENAME))
        existing_exps = existing_exps.loc[:, ['dataset', 'clf']]
    else:
        with open(os.path.join(OUT_FOLDER, FILENAME), "w") as f:
            f.write("dataset,clf,technique_str,acc,misc,rej,useful_rej\n")

    # Iterating over datasets
    for filename in os.listdir(DATA_PATH):

        if "_val_" in filename:
            dataset_name = filename.replace("_val_scores.csv", "")
            val_df = pandas.read_csv(os.path.join(DATA_PATH, filename))
            test_df = pandas.read_csv(os.path.join(DATA_PATH, filename.replace("_val", "_test")))

            print("------------- Processing %s ----------------" % dataset_name)

            true_val_labels = val_df["true_label"].to_numpy()
            true_test_labels = test_df["true_label"].to_numpy()
            difficulty = val_df["difficulty"].to_numpy()
            val_data = val_df[[x for x in val_df.columns if "feat_" in x]].to_numpy()
            test_data = test_df[[x for x in test_df.columns if "feat_" in x]].to_numpy()

            # Creating Difficulty predictor(s)
            diff_preds = {}
            for (p_tag, p_clf) in [('dt', DecisionTreeRegressor()), ('xgb', XGBRegressor())]:
                p_clf.fit(val_data, difficulty)
                diff_preds[p_tag] = p_clf.predict(test_data)

            for clf in CLF_NAMES:

                print("------------- Classifier %s ----------------" % clf)

                if existing_exps is not None and (((existing_exps['dataset'] == dataset_name) &
                                                   (existing_exps['clf'] == clf)).any()):
                    print("\t\tResult already computed")

                elif clf + "_pred" not in val_df:
                    print("\t\tError with classifier - data not found")

                else:
                    # Reading clf data (VAL)
                    clf_pred = val_df[clf + "_pred"].to_numpy()
                    clf_cent = val_df[clf + "_cent"].to_numpy()
                    clf_cmax = val_df[clf + "_cmax"].to_numpy()

                    # Reading TEST data
                    test_cent = test_df[clf + "_cent"].to_numpy()
                    test_cmax = test_df[clf + "_cmax"].to_numpy()
                    test_pred = test_df[clf + "_pred"].to_numpy()
    #                test_probas = numpy.asarray([[float(x) for x in p_str.split(";")]
    #                                             for p_str in test_df[clf + "_probas"].to_numpy()])

                    # Building dict
                    rej_dict = {
                        "dummy": {"perc": None, "alr": None, "asc": False, "pred": [],
                                  "true": [], "conf_scores": [], "test_data": test_cmax},
                        "diff_alr-2_dt": {"perc": None, "alr": 0.01, "asc": False, "pred": clf_pred,
                                        "true": true_val_labels, "conf_scores": difficulty, "test_data": diff_preds["dt"]},
                        "diff_alr-2_xgb": {"perc": None, "alr": 0.01, "asc": False, "pred": clf_pred,
                                        "true": true_val_labels, "conf_scores": difficulty, "test_data": diff_preds["xgb"]},
                        "entropy_alr-2": {"perc": None, "alr": 0.01, "asc": False, "pred": clf_pred,
                                        "true": true_val_labels, "conf_scores": clf_cent, "test_data": test_cent},
                        "max_alr-2": {"perc": None, "alr": 0.01, "asc": True, "pred": clf_pred,
                                    "true": true_val_labels, "conf_scores": clf_cmax, "test_data": test_cmax},
                        "diff_alr5*-3_dt": {"perc": None, "alr": 0.005, "asc": False, "pred": clf_pred,
                                          "true": true_val_labels, "conf_scores": difficulty,
                                          "test_data": diff_preds["dt"]},
                        "diff_alr5*-3_xgb": {"perc": None, "alr": 0.005, "asc": False, "pred": clf_pred,
                                           "true": true_val_labels, "conf_scores": difficulty,
                                           "test_data": diff_preds["xgb"]},
                        "entropy_alr5*-3": {"perc": None, "alr": 0.005, "asc": False, "pred": clf_pred,
                                          "true": true_val_labels, "conf_scores": clf_cent, "test_data": test_cent},
                        "max_alr5*-3": {"perc": None, "alr": 0.005, "asc": True, "pred": clf_pred,
                                      "true": true_val_labels, "conf_scores": clf_cmax, "test_data": test_cmax},
                        "diff_alr-3_dt": {"perc": None, "alr": 0.001, "asc": False, "pred": clf_pred,
                                          "true": true_val_labels, "conf_scores": difficulty,
                                          "test_data": diff_preds["dt"]},
                        "diff_alr-3_xgb": {"perc": None, "alr": 0.001, "asc": False, "pred": clf_pred,
                                           "true": true_val_labels, "conf_scores": difficulty,
                                           "test_data": diff_preds["xgb"]},
                        "entropy_alr-3": {"perc": None, "alr": 0.001, "asc": False, "pred": clf_pred,
                                          "true": true_val_labels, "conf_scores": clf_cent, "test_data": test_cent},
                        "max_alr-3": {"perc": None, "alr": 0.001, "asc": True, "pred": clf_pred,
                                      "true": true_val_labels, "conf_scores": clf_cmax, "test_data": test_cmax},
                        # "diff_perc_01_dt": {"perc": 0.1, "alr": None, "asc": False, "pred": clf_pred,
                        #                 "true": true_val_labels, "conf_scores": difficulty, "test_data": diff_preds["dt"]},
                        # "diff_perc_01_xgb": {"perc": 0.1, "alr": None, "asc": False, "pred": clf_pred,
                        #                 "true": true_val_labels, "conf_scores": difficulty, "test_data": diff_preds["xgb"]},
                        # "entropy_perc_01": {"perc": 0.1, "alr": None, "asc": False, "pred": clf_pred,
                        #                  "true": true_val_labels, "conf_scores": clf_cent, "test_data": test_cent},
                        # "max_perc_01": {"perc": 0.1, "alr": None, "asc": True, "pred": clf_pred,
                        #              "true": true_val_labels, "conf_scores": clf_cmax, "test_data": test_cmax},
                        # "diff_perc_005_dt": {"perc": 0.05, "alr": None, "asc": False, "pred": clf_pred,
                        #                     "true": true_val_labels, "conf_scores": difficulty,
                        #                     "test_data": diff_preds["dt"]},
                        # "diff_perc_005_xgb": {"perc": 0.05, "alr": None, "asc": False, "pred": clf_pred,
                        #                      "true": true_val_labels, "conf_scores": difficulty,
                        #                      "test_data": diff_preds["xgb"]},
                        # "entropy_perc_005": {"perc": 0.05, "alr": None, "asc": False, "pred": clf_pred,
                        #                     "true": true_val_labels, "conf_scores": clf_cent, "test_data": test_cent},
                        # "max_perc_005": {"perc": 0.05, "alr": None, "asc": True, "pred": clf_pred,
                        #                 "true": true_val_labels, "conf_scores": clf_cmax, "test_data": test_cmax},
                        "comb-2": ["diff_alr-2_xgb", "entropy_alr-2"],
                        "comb-3": ["diff_alr-3_xgb", "entropy_alr-3"]
                    }
                    rej_dict = build_rejectors(rej_dict)

                    for tag in rej_dict.keys():

                        rej_info = rej_dict[tag]
                        if isinstance(rej_info, dict):
                            rejector = rej_info["rejector_obj"]
                            test_rej = rejector.reject(rej_info["test_data"])
                            preds_with_rej = numpy.where(test_rej == 1, None, test_pred)
                        elif isinstance(rej_info, list):
                            preds_with_rej = numpy.zeros(len(test_pred))
                            for rej_tag in rej_info:
                                rejector = rej_dict[rej_tag]["rejector_obj"]
                                test_rej = rejector.reject(rej_dict[rej_tag]["test_data"])
                                preds_with_rej += test_rej
                            preds_with_rej = numpy.where(preds_with_rej > 0, None, test_pred)
                        else:
                            print("Unable to decode '%s', defaulting to no rejection" % tag)
                            preds_with_rej = test_pred
                        metrics = compute_omission_metrics(true_test_labels, preds_with_rej, test_pred)
                        #metrics['ece'] = expected_calibration_error(true_test_labels, test_probas)

                        print("\t[%s] has acc: %.4f, misc: %.4f, omissions: %.4f"
                              % (tag, metrics['aw'], metrics['ew'], metrics['phi']))

                        with open(os.path.join(OUT_FOLDER, FILENAME), "a") as f:
                            f.write(dataset_name + "," + clf + "," + tag + "," + str(metrics['aw'])
                                    + "," + str(metrics['ew']) + "," + str(metrics['phi'])
                                    + "," + str(metrics['useful_phi']) + "\n")
