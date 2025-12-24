import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

input_file = 'income_data.txt'
X = pd.read_csv(input_file, header=None)
X_encoded = pd.DataFrame()

print("Підготовка даних...")
for column in X.columns:
    if X[column].dtype == 'object':
        le = preprocessing.LabelEncoder()
        X[column] = X[column].str.strip()
        X_encoded[column] = le.fit_transform(X[column])
    else:
        X_encoded[column] = X[column]

num_samples = 10000
X_values = X_encoded.iloc[:, :-1].values
y_values = X_encoded.iloc[:, -1].values

scaler = StandardScaler()
X_values = scaler.fit_transform(X_values)

X_train, X_test, y_train, y_test = train_test_split(X_values, y_values, test_size=0.2, random_state=5)

models = []
models.append(('LR', LogisticRegression(solver='liblinear')))
models.append(('LDA', LinearDiscriminantAnalysis()))
models.append(('KNN', KNeighborsClassifier()))
models.append(('CART', DecisionTreeClassifier()))
models.append(('NB', GaussianNB()))

models.append(('SVM', SVC(gamma='auto')))

results = []
names = []
print(f"\n--- Порівняння алгоритмів ---")

for name, model in models:
    kfold = StratifiedKFold(n_splits=5, random_state=1, shuffle=True)
    cv_results = cross_val_score(model, X_train, y_train, cv=kfold, scoring='accuracy')
    results.append(cv_results)
    names.append(name)
    print(f'{name}: {cv_results.mean():.4f} (std: {cv_results.std():.4f})')

plt.figure(figsize=(10, 6))
plt.boxplot(results, tick_labels=names)
plt.title('Порівняння алгоритмів класифікації (Income Data)')
plt.ylabel('Accuracy (Точність)')
plt.show()

best_score = -1
best_model = ""
for i in range(len(results)):
    if results[i].mean() > best_score:
        best_score = results[i].mean()
        best_model = names[i]

print(f"\nНайкращий алгоритм: {best_model} з точністю {best_score:.2%}")