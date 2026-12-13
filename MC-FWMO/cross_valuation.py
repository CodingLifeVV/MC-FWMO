from pathlib import Path

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import constants
from BWOA import BinaryWhaleOptimization
from algorithm import MC_MBRC
from preprocess_data import read_CSV

DATA_PATH = Path(__file__).parent / 'data'
DATA_ORIGINAL_PATH = Path(__file__).parent / 'data' / 'original-multi'
DATA_FOLD_PATH = Path(__file__).parent / 'data' / 'folds'

DATA_FOLD_PATH_MC_MBRC_pro = Path(__file__).parent / 'data' / 'folds-MC-MBRC-pro'



def get_best_whale(dataset_name):
    # Define the directory used to store best_whale files.
    best_whale_dir = DATA_PATH / 'results' / 'best_whale' / dataset_name
    os.makedirs(best_whale_dir, exist_ok=True)  # Create the directory if it does not exist.

    for partition in range(1, constants.N_TIMES + 1):
        for fold in range(1, constants.FOLD + 1):
            path = DATA_FOLD_PATH / dataset_name / ('%s.%d.%d.train.csv' % (dataset_name, partition, fold))
            X, y = read_CSV(path)

            best_whale_file = best_whale_dir / ('best_whale.%d.%d.csv' % (partition, fold))

            bwoa = BinaryWhaleOptimization(num_whales=20, num_features=X.shape[1], max_iter=100, X=X, y=y)
            best_whale = bwoa.optimize()

            np.savetxt(best_whale_file, best_whale, delimiter=',', fmt='%d')
            print(f"Saved best_whale to {best_whale_file}")

def get_cross_train_res_data(dataset_name):

    best_whale_dir = DATA_PATH / 'results' / 'best_whale' / dataset_name

    for partition in range(1, constants.N_TIMES + 1):
        for fold in range(1, constants.FOLD + 1):
            print(f"=============datasets:{dataset_name},partition:{partition},fold:{fold}======================")

            path = DATA_FOLD_PATH / dataset_name / ('%s.%d.%d.train.csv' % (dataset_name, partition, fold))
            X, y = read_CSV(path)

            best_whale_file = best_whale_dir / ('best_whale.%d.%d.csv' % (partition, fold))
            best_whale = np.loadtxt(best_whale_file, delimiter=',', dtype=int)

            X_selected = X[:, best_whale == 1]
            X_train_res, y_train_res = MC_MBRC(energy=constants.ENERGY).fit_sample(X_selected, y)


if __name__ == '__main__':
    print("write train data, test data, and train result data:")

    for name in constants.DATA_NAME:
        #First
        #get_best_whale(name)
        #Second
        get_cross_train_res_data(name)


