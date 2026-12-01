# SALTY - Sorry, mAchine Learners cannot guaranTee failure diversitY 
Support library for the paper submission "Scared of Misclassifications? Doubt, don’t Diversify"

## Scope
The library allows for a variety of computations to conduct experiments within the paper, and, possibly, provide ready to use interfaces for exercising them on a vast baseline of tabular datasets for classification. 

## Relation with LAMDA-TALENT
The framework uses results computed by the LAMDA-TALENT (https://github.com/LAMDA-Tabular/TALENT) library, which already provides interfaces for Out of the existing frameworks and benchmarks, already deploys connectors for many classifiers and easily allows to add custom ones. Moreover, it includes interfaces to use more than 150 classification datasets, which is very beneficial for this study. We forked the framework and added custom interfaces for non-DNN algorithms that were missing in the current implementation, and added a total of 27 datasets (those in Section IV.C in the paper). Datasets were downloaded from original sources, preprocessed as CSV files and then transformed into the Numpy format required by LAMDA-TALENT (scripts [here](salty/preprocessing))
