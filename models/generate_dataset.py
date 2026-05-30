import pandas as pd
import random

data = []

# Male Records
for i in range(500):
    gender = "Male"
    height = random.randint(165,195)
    weight = random.randint(60,100)
    age = random.randint(18,60)

    data.append([gender,height,weight,age])

# Female Records
for i in range(500):
    gender = "Female"
    height = random.randint(145,180)
    weight = random.randint(40,80)
    age = random.randint(18,60)

    data.append([gender,height,weight,age])

df = pd.DataFrame(
    data,
    columns=['gender','height','weight','age']
)

df.to_csv("dataset.csv", index=False)

print("Dataset Created Successfully")
print(df.head())