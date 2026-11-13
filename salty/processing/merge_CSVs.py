import glob

import pandas

if __name__ == '__main__':
    # Get all CSV files in a folder
    files = glob.glob("gp_results/*_metric_scores.csv")

    # Read and concatenate them
    df_list = []
    for f in files:
        if "_metric_scores" in f:
            df = pandas.read_csv(f)
            df["filename"] = f
            df_list.append(df)
    df = pandas.concat(df_list, ignore_index=True)

    # Save the merged file (header written once)
    df.to_csv("all_metric_scores_gp.csv", index=False)