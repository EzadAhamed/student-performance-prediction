import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

df = pd.read_csv("data/students.csv")

x = df.drop("math score", axis = 1)
y = df['math score']

encod = x.select_dtypes(include="object").columns

process = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), encod)
    ],
    remainder='passthrough'
)

rf = RandomForestRegressor(n_estimators=100,random_state=42)

model = Pipeline(steps=[
    ('process', process),
    ('rf', rf)
]
)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.20, random_state=42)

model.fit(x_train,y_train)

predict = model.predict(x_test)

mae = mean_absolute_error(y_test, predict)
r2 = r2_score(y_test, predict)

print(f'mae: {mae: .2f}')
print(f'r2: {r2: .2f}')

from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    model,
    x,
    y,
    cv=5,
    scoring="r2"
)

print(scores)
print(scores.mean())

from sklearn.model_selection import GridSearchCV


param_grid = {
    "rf__n_estimators": [50,100,200],
    "rf__max_depth": [5, 10, None]
}

grid = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid.fit(x_train, y_train)


print("Best Parameters:")
print(grid.best_params_)

print()

print("Best CV Score:")
print(grid.best_score_)

best_model = grid.best_estimator_

prediction = best_model.predict(x_test)

print(f"MAE: {mean_absolute_error(y_test, prediction):.2f}")
print(f"R2: {r2_score(y_test, prediction):.2f}")


import joblib

best_model = grid.best_estimator_

joblib.dump(best_model, "models/student_model.pkl")

print("Model saved successfully!")