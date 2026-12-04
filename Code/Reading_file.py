import pandas as pd
import numpy as np

"""
This Code reads the csv file given by the BTS and puts it in a Dataframe. 
Then empty entries are turned into nan and all rows with nan values are deleted.
"""


def load_data():
    df_data = pd.read_csv("data/data.csv", sep=";")
    df_data = df_data.replace("", np.nan)
    df_data = df_data.dropna()

    return df_data


def load_sample_data():
    df_sample_data = pd.read_csv("data/sample_data.csv", sep=";")
    df_sample_data = df_sample_data.replace("", np.nan)
    df_sample_data = df_sample_data.dropna()

    return df_sample_data


def train_test(loaded_data):
    train = loaded_data["day"] <= 26
    test = loaded_data["day"] >= 27

    return train, test
