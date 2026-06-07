import csv
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori
import numpy as np


def apriori_(dataset):
    te = TransactionEncoder()
    te_array = te.fit(dataset).transform(dataset)
    df = pd.DataFrame(te_array, columns=te.columns_)
    total_transactions = len(df)
    frequent_itemset_1 = apriori(df, min_support = 0.01, use_colnames = True, max_len = 1)
    frequent_itemset_1['absolute_support'] = (frequent_itemset_1['support'] * total_transactions).round().astype(int)
    frequent_itemset_2 = apriori(df, min_support = 0.01, use_colnames = True)
    frequent_itemset_2['absolute_support'] = (frequent_itemset_2['support'] * total_transactions).round().astype(int)
    with open("part1.txt", "w", encoding="utf-8") as file:
        for _, row in frequent_itemset_1.iterrows():
            file.write(f"{int(row['absolute_support'])}:{"".join(row['itemsets'])}\n")

    with open("part2.txt", "w", encoding="utf-8") as file:
        for _, row in frequent_itemset_2.iterrows():
            file.write(f"{int(row['absolute_support'])}:{";".join(row['itemsets'])}\n")

def apriori_2(df):
    df['itemsets'] = df['itemsets'].apply(lambda x: list(x))
    with open("part2.txt", "w", encoding="utf-8") as file:
        for _, row in df.iterrows():
            file.write(f"{int(row['absolute_support'])}:{";".join(row['itemsets'])}\n")


def main():
    with open('categories.txt', mode='r', encoding='utf-8') as file:
        dataset = [line.strip().split(';') for line in file if line.strip()]
    
    apriori_(dataset)

if __name__ == "__main__":
    main()

