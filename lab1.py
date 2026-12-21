import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


# Graphics in SVG format are more sharp and legible
#%config InlineBackend.figure_format = 'svg'
pd.set_option("display.precision", 2)

data = pd.read_csv('titanic_train.csv',
                  index_col='PassengerId')

print(data.head(5))
print("===---------===")

print(data.describe())
print("===---------===")

print(data[(data['Embarked'] == 'C') & (data.Fare > 200)].head())
print("===---------===")

print(data[(data['Embarked'] == 'C') &
     (data['Fare'] > 200)].sort_values(by='Fare',
                               ascending=False).head())
print("===---------===")

def age_category(age):
    '''
    < 30 -> 1
    >= 30, <55 -> 2
    >= 55 -> 3
    '''
    if age < 30:
        return 1
    elif age < 55:
        return 2
    elif age >= 55:
        return 3


age_categories = [age_category(age) for age in data.Age]
data['Age_category'] = age_categories
print(data['Age_category'])
print("===---------===")

data['Age_category'] = data['Age'].apply(age_category)
print(data['Age_category'])
print("===---------===")

print(data['Sex'].value_counts())
print("===---------===")

print(pd.crosstab(data['Pclass'], data['Sex']))
print("===---------===")

m = round(data['Fare'].median(), 2)
s = round(data['Fare'].std(), 2)
print(m, '\n', s)
print("===---------===")

print(data.groupby('Survived')['Age'].mean())
print("===---------===")

print(data[data['Age'] < 30]['Survived'].mean())
print(data[data['Age'] > 60]['Survived'].mean())
print("===---------===")

print(data.groupby('Sex')['Survived'].mean())
print("===---------===")

def first_name(full_name):
    return full_name.split(', ')[1].split()[1]

males = data[data['Sex'] == 'male']
print(males['Name'].apply(first_name).value_counts().head())
print("===---------===")

print(data.groupby(['Pclass', 'Sex'])['Age'].mean())