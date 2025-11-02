import pandas as pd

try:
    # Read the database file
    df = pd.read_csv("database.csv")
    print("Database loaded successfully!\n")
    print(df)
except FileNotFoundError:
    print("database.csv not found in this folder.")
except Exception as e:
    print("Something went wrong:", e)
