import pandas as pd
import numpy as np

"""
This Code reads the csv file given by the BTS and puts it in a Dataframe. 
Then empty entries are turned into nan and all rows with nan values are deleted.
"""

df_data = pd.read_csv("data/data.csv", sep=";")
df_data = df_data.replace("", np.nan)
df_data = df_data.dropna()

df_sample_data = pd.read_csv("data/sample_data.csv", sep=";")
df_sample_data = df_sample_data.replace("", np.nan)
df_sample_data = df_sample_data.dropna()
