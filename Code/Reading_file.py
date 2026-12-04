import pandas as pd
import numpy as np

"""
This Code reads the csv file given by the BTS and puts it in a Dataframe. 
Then empty entries are turned into nan and all rows with nan values are deleted.
"""

df = pd.read_csv("data/data.csv", sep=";")
df = df.replace("", np.nan)
df = df.dropna()
