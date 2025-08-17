import pandas as pd

df1 = pd.read_parquet("buildings_20250729_101753.parquet", engine="fastparquet")
df2 = pd.read_parquet("images_20250729_101753.parquet", engine="fastparquet")


df1.to_csv("buildings.csv", index=False)
df2.to_csv("images.csv", index=False)

