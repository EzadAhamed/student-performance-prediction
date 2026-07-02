from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


df = pd.read_csv("data/students.csv")

x = df.drop("math score", axis=1)
y = df["math score"]


enco = x.select_dtypes(include="object").columns


process = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), enco)
    ],
    remainder='passthrough'
)

model = DecisionTreeRegressor()

pipe = Pipeline(steps=[
    ('process', process),
    ('model', model)]
)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

pipe.fit(x_train,y_train)

predict = pipe.predict(x_test)

mae = mean_absolute_error(y_test, predict)
r2 = r2_score(y_test, predict)

print(f"mae: {mae:.2f}")
print(f"r2: {r2:.2f}")
