"""
check_collection_bias.py - measures how the two classes in PhiUSIIL were collected
Section 8.3 of the report: legitimate URLs were collected as plain homepages,
phishing URLs as full links. This script prints the evidence for that claim.
Run from inside the project folder:  python check_collection_bias.py
"""
import pandas as pd
from url_features import normalise

df = pd.read_csv("../data/PhiUSIIL.csv", encoding="utf-8-sig")
df = df.drop_duplicates(subset="URL").reset_index(drop=True)
df["is_phishing"] = 1 - df["label"]                    # 1 = phishing, as in activity2_phishing.py
legit, phish = df.is_phishing == 0, df.is_phishing == 1

starts_www = df["URL"].str.lower().str.startswith("https://www.")
# normalise() removes the scheme, a leading "www." and a trailing "/", so any "/" that
# is left means the URL has a path (or a query after a path) after the domain name
after_domain = df["URL"].map(lambda u: "/" in normalise(u))

print("Collection bias check on the cleaned data (%d URLs: %d legitimate, %d phishing)"
      % (len(df), legit.sum(), phish.sum()))
print("-" * 72)
print(f"{'Check':42s} {'Legitimate':>12s} {'Phishing':>12s}")
print(f"{'Starts with https://www.':42s} {starts_www[legit].mean():12.3f} {starts_www[phish].mean():12.3f}")
print(f"{'Has a path after the domain name':42s} {after_domain[legit].mean():12.3f} {after_domain[phish].mean():12.3f}")
print("-" * 72)
print("Values are shares of each class (1.000 = 100 percent).")
