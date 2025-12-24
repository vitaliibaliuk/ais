import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

input_file = 'income_data.txt'
X = pd.read_csv(input_file, header=None)
X_encoded = pd.DataFrame()

for column in X.columns:
 if X[column].dtype == 'object':
    le = preprocessing.LabelEncoder()
    X[column] = X[column].str.strip()
    X_encoded[column] = le.fit_transform(X[column])
 else:
    X_encoded[column] = X[column]

X_values = X_encoded.iloc[:, :-1].values
y_values = X_encoded.iloc[:, -1].values

scaler = StandardScaler()
X_values = scaler.fit_transform(X_values)


X_train, X_test, y_train, y_test = train_test_split(X_values, y_values, test_size=0.2, random_state=5)

kernels = ['poly', 'rbf', 'sigmoid']

print("ПОРІВНЯННЯ НЕЛІНІЙНИХ ЯДЕР SVM")

for kernel in kernels:
    print(f"\n--> Тренування моделі з ядром: {kernel.upper()}")

    if kernel == 'poly':
        model = SVC(kernel=kernel, degree=8, gamma='auto', random_state=0)
    else:
        model = SVC(kernel=kernel, gamma='auto', random_state=0)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    print(f" Accuracy (Акуратність): {acc:.2%}")
    print(f" Precision (Точність): {prec:.2%}")
    print(f" Recall (Повнота): {rec:.2%}")
    print(f" F1 Score: {f1:.2%}")
