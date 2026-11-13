import os
import shutil
from collections import Counter

import numpy
import numpy as np
import pandas as pd
from TALENT.model.lib.data import get_dataset
from sklearn.model_selection import train_test_split

FOLDER_1 = "data_partition_1"
FOLDER_2 = "data_partition_2"
FOLDER_TALENT_DATASETS = "data"

def print_dataset(folder_name, dataset_name, cat_columns, X_temp, y_temp, X_test, y_test, n_classes, n_num_features):
    X_train, X_val, y_train, y_val = (
        train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp))
    if len(cat_columns) > 0:
        X_train_cat = X_train[:, cat_columns]
        X_val_cat = X_val[:, cat_columns]
        X_test_cat = X_test[:, cat_columns]
        X_train = np.delete(X_train, cat_columns, 1)
        X_val = np.delete(X_val, cat_columns, 1)
        X_test = np.delete(X_test, cat_columns, 1)
    if not os.path.exists(os.path.join(folder_name, dataset_name)):
        os.mkdir(os.path.join(folder_name, dataset_name))
        # 4. Save as .npy files
        np.save(os.path.join(folder_name, dataset_name, 'N_train.npy'), X_train)
        np.save(os.path.join(folder_name, dataset_name, 'y_train.npy'), y_train)
        np.save(os.path.join(folder_name, dataset_name, 'N_val.npy'), X_val)
        np.save(os.path.join(folder_name, dataset_name, 'y_val.npy'), y_val)
        np.save(os.path.join(folder_name, dataset_name, 'N_test.npy'), X_test)
        np.save(os.path.join(folder_name, dataset_name, 'y_test.npy'), y_test)
        if len(cat_columns) > 0:
            np.save(os.path.join(folder_name, dataset_name, 'C_train.npy'), X_train_cat)
            np.save(os.path.join(folder_name, dataset_name, 'C_val.npy'), X_val_cat)
            np.save(os.path.join(folder_name, dataset_name, 'C_test.npy'), X_test_cat)

        import json
        data = {
            "task_type": "binclass" if n_classes == 2 else "multiclass",
            "num_classes": n_classes,
            "n_num_features": n_num_features,
            "n_cat_features": len(cat_columns),
            "train_size": len(y_train),
            "val_size": len(y_val),
            "test_size": len(y_test),
            "source": "nope"
        }
        with open(os.path.join(folder_name, dataset_name, 'info.json'), 'w') as f:
            json.dump(data, f)

def csv_to_npy(dataset_path: str, label_name:str = "multilabel"):
    # 1. Load your CSV
    df = pd.read_csv(dataset_path, nrows=120000)
    df = df.sample(frac=1.0)
    dataset_name = os.path.basename(dataset_path).replace(".csv", "")

    # 2. Separate features and labels (adjust column name as needed)
    # Assuming your label column is named 'label' or 'target'
    # If it's the last column, use: X = df.iloc[:, :-1].values, y = df.iloc[:, -1].values
    y = df[label_name].values  # labels
    df = df.drop(label_name, axis=1)
    X = df.values
    cat_columns = df.select_dtypes(include=['object', 'str']).columns.to_numpy()
    if len(cat_columns) > 0:
        cat_columns = [df.columns.get_loc(x) for x in cat_columns]
    n_classes = len(set(y))
    n_num_features = len(df.columns) - 1 - len(cat_columns)

    # derive test set
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    # split partitions
    X_1, X_2, y_1, y_2 = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    # print datasets
    print_dataset(FOLDER_1, dataset_name, cat_columns, X_1, y_1, X_test, y_test, n_classes, n_num_features)
    print_dataset(FOLDER_2, dataset_name, cat_columns, X_2, y_2, X_test, y_test, n_classes, n_num_features)

def npytalent_to_split(base_path, folder_name, dataset_name, X_temp, y_temp, cat_columns):
    X_train, X_val, y_train, y_val = (
        train_test_split(X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp))
    if len(cat_columns) > 0:
        X_train_cat = X_train[:, cat_columns]
        X_val_cat = X_val[:, cat_columns]
        X_train = np.delete(X_train, cat_columns, 1)
        X_val = np.delete(X_val, cat_columns, 1)
    if not os.path.exists(os.path.join(folder_name, dataset_name)):
        os.mkdir(os.path.join(folder_name, dataset_name))
        # 4. Save as .npy files
        np.save(os.path.join(folder_name, dataset_name, 'N_train.npy'), X_train)
        np.save(os.path.join(folder_name, dataset_name, 'y_train.npy'), y_train)
        np.save(os.path.join(folder_name, dataset_name, 'N_val.npy'), X_val)
        np.save(os.path.join(folder_name, dataset_name, 'y_val.npy'), y_val)
        # COPY FILE
        shutil.copyfile(os.path.join(base_path, 'N_test.npy'), os.path.join(folder_name, dataset_name, 'N_test.npy'))
        shutil.copyfile(os.path.join(base_path, 'y_test.npy'), os.path.join(folder_name, dataset_name, 'y_test.npy'))
        if len(cat_columns) > 0:
            np.save(os.path.join(folder_name, dataset_name, 'C_train.npy'), X_train_cat)
            np.save(os.path.join(folder_name, dataset_name, 'C_val.npy'), X_val_cat)
            # COPY FILE
            shutil.copyfile(os.path.join(base_path, 'C_test.npy'), os.path.join(folder_name, dataset_name, 'C_test.npy'))

        import json
        info["train_size"] = len(y_train)
        info["val_size"] = len(y_val)
        with open(os.path.join(folder_name, dataset_name, 'info.json'), 'w') as f:
            json.dump(info, f)

if __name__ == '__main__':
    mypath = "../../DatasetsFolder/all/"
    if not os.path.exists(FOLDER_1):
        os.mkdir(FOLDER_1)
    if not os.path.exists(FOLDER_2):
        os.mkdir(FOLDER_2)

    # Converting custom CSV files
    for f in os.listdir(mypath):
        if os.path.isfile(os.path.join(mypath, f)):
            csv_to_npy(os.path.join(mypath, f))

    # Converting TALENT NPY datasets to two splits with same test
    for f in os.scandir(FOLDER_TALENT_DATASETS):
        if f.is_dir():
            print("Dataset %s" % f.name)
            train_val_data, test_data, info = get_dataset(f.name, FOLDER_TALENT_DATASETS)
            if info["task_type"] != "regression" and train_val_data[0] is not None:
                y_temp = numpy.concatenate([train_val_data[2]["train"], train_val_data[2]["val"]], axis=0)
                X_temp_n = numpy.concatenate([train_val_data[0]["train"], train_val_data[0]["val"]], axis=0)
                if train_val_data[1] is not None:
                    # has cat
                    X_temp_c = numpy.concatenate([train_val_data[1]["train"], train_val_data[1]["val"]], axis=0)
                    X_temp = numpy.concatenate([X_temp_c, X_temp_n], axis=1)
                    cat_columns = [i  for i in range(0, X_temp_c.shape[1])]
                else:
                    # no cat
                    X_temp = X_temp_n
                    cat_columns = []
                minority = False
                for val, occ in Counter(y_temp).most_common():
                    if occ < 10:
                        print("\t Found minority class difficult to handle, skipping")
                        minority = True
                if not minority:
                    X_1, X_2, y_1, y_2 = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
                    npytalent_to_split(f.path, FOLDER_1, f.name, X_1, y_1, cat_columns)
                    npytalent_to_split(f.path, FOLDER_2, f.name, X_1, y_1, cat_columns)
            else:
                print("\t Skipped - regression dataset")
