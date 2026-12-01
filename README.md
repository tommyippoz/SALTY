# SALTY - Sorry, mAchine Learners cannot guaranTee failure diversitY 
Support library for the paper submission "Scared of Misclassifications? Doubt, don’t Diversify"

## Scope
The library allows for a variety of computations to conduct experiments within the paper, and, possibly, provide ready to use interfaces for exercising them on a vast baseline of tabular datasets for classification. 

## Reproducibility of experiments in the paper
[This](salty) folder contains scripts to reproduce results of experiments, tagged using the RQ they belong to. They all were processed using the same Python environment, whose package list is available in the [pip_list](pip_list.txt) file to easily build a venv with the same characteristics as ours.

The overall processed to get to results was the following:
1) fetching datasets and preprocessing where needed (Section IV.C)
2) running classifiers, saving predictions in specific files (Section IV.A)
3) processing these files to finalize experiments and prepare plots, tables and discussions (Section V onwards)

For step 1), datasets were downloaded from original sources, preprocessed as CSV files and then transformed into the Numpy format required by LAMDA-TALENT (scripts [here](salty/processing)). The processed datasets are available for download as ZIP at the following [link](https://drive.google.com/file/d/1tYW2YTx5oBjAihyL16g8ZJIs2i18ic-c/view?usp=sharing))

In step 2) those datasets were processed by an extension of LAMDA-TALENT (https://github.com/LAMDA-Tabular/TALENT), which deploys connectors for many classifiers and easily allows to add custom ones. Moreover, it includes interfaces to use more than 150 classification datasets, which is very beneficial for this study. We forked the framework and added custom interfaces for non-DNN algorithms that were missing in the current implementation, and added a total of 27 datasets (those in Section IV.C in the paper). The files added or changed w.r.t. the base version of LAMDA-TALENT are available [here]().

Results of this computation become inputs for step 3) of the methodology, which is entirely covered by the [executables](salty) in the repository. Results of this last step were being put into excel files for plotting and refining tables for presentation in the paper. 
