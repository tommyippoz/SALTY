import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def csv_to_npy(dataset_path: str, label_name:str = "multilabel",
               tvt_array: list = [0.4, 0.2, 0.4]):
    # 1. Load your CSV
    df = pd.read_csv(dataset_path, nrows=100000)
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

    # 3. Shuffle and split: 40% train, 20% validation, 40% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=1-tvt_array[0], random_state=42, stratify=y  # stratify is optional, good for classification
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=tvt_array[2]/(tvt_array[1]+tvt_array[2]), random_state=42, stratify=y_temp
    )
    if len(cat_columns) > 0:
        X_train_cat = X_train[:, cat_columns]
        X_val_cat = X_val[:, cat_columns]
        X_test_cat = X_test[:, cat_columns]
        X_train = np.delete(X_train, cat_columns, 1)
        X_val = np.delete(X_val, cat_columns, 1)
        X_test = np.delete(X_test, cat_columns, 1)
    if not os.path.exists(dataset_name):
        os.mkdir(dataset_name)
        # 4. Save as .npy files
        np.save(os.path.join(dataset_name, 'N_train.npy'), X_train)
        np.save(os.path.join(dataset_name, 'y_train.npy'), y_train)
        np.save(os.path.join(dataset_name, 'N_val.npy'), X_val)
        np.save(os.path.join(dataset_name, 'y_val.npy'), y_val)
        np.save(os.path.join(dataset_name, 'N_test.npy'), X_test)
        np.save(os.path.join(dataset_name, 'y_test.npy'), y_test)
        if len(cat_columns) > 0:
            np.save(os.path.join(dataset_name, 'C_train.npy'), X_train_cat)
            np.save(os.path.join(dataset_name, 'C_val.npy'), X_val_cat)
            np.save(os.path.join(dataset_name, 'C_test.npy'), X_test_cat)

        import json
        data = {
            "task_type": "binclass" if n_classes == 2 else "multiclass",
            "num_classes": n_classes,
            "n_num_features": len(df.columns) - 1 - len(cat_columns),
            "n_cat_features": len(cat_columns),
            "train_size": len(y_train),
            "val_size": len(y_val),
            "test_size": len(y_test),
            "source": "nope"
        }
        with open(os.path.join(dataset_name, 'info.json'), 'w') as f:
            json.dump(data, f)

if __name__ == '__main__':
    mypath = "../../DatasetsFolder/all/"
    for f in os.listdir(mypath):
        if os.path.isfile(os.path.join(mypath, f)):
            csv_to_npy(os.path.join(mypath, f))