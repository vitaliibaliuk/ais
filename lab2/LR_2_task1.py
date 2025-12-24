import pandas as pd
import numpy as np
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

input_file = 'income_data.txt'
X = pd.read_csv(input_file, header=None)

label_encoder = []
X_encoded = pd.DataFrame()

for i, column in enumerate(X.columns):
 if X[column].dtype == 'object':
  le = preprocessing.LabelEncoder()
  X[column] = X[column].str.strip() # Видаляємо зайві пробіли
  X_encoded[column] = le.fit_transform(X[column])
  label_encoder.append(le)
 else:
  X_encoded[column] = X[column]
  label_encoder.append(None)

X_values = X_encoded.iloc[:, :-1].values
y_values = X_encoded.iloc[:, -1].values

X_train, X_test, y_train, y_test = train_test_split(X_values, y_values, test_size=0.2, random_state=5)

classifier = LinearSVC(random_state=0, tol=1e-5, max_iter=100000)
classifier.fit(X_train, y_train)

y_test_pred = classifier.predict(X_test)

accuracy = accuracy_score(y_test, y_test_pred)
precision = precision_score(y_test, y_test_pred, average='weighted')
recall = recall_score(y_test, y_test_pred, average='weighted')
f1 = f1_score(y_test, y_test_pred, average='weighted')

print("--- Результати класифікації LinearSVC ---")
print(f"Accuracy (Акуратність): {accuracy:.2%}")
print(f"Precision (Точність): {precision:.2%}")
print(f"Recall (Повнота): {recall:.2%}")
print(f"F1 Score: {f1:.2%}")

input_data = ['37', 'Private', '215646', 'HS-grad', '9', 'Never-married',
'Handlers-cleaners', 'Not-in-family', 'White', 'Male', '0', '0', '40', 'UnitedStates']
input_data_encoded = [-1] * len(input_data)

for i, item in enumerate(input_data):
 if label_encoder[i]: # Якщо це був текст
  try:
   input_data_encoded[i] = int(label_encoder[i].transform([item])[0])
  except:
   input_data_encoded[i] = 0
  else:
   input_data_encoded[i] = int(item)
input_data_encoded = np.array(input_data_encoded).reshape(1, -1)
predicted_class_code = classifier.predict(input_data_encoded)
predicted_label = label_encoder[-1].inverse_transform(predicted_class_code)[0]

print("\n--- Прогноз для тестової точки ---")
print(f"Вхідні дані: {input_data}")
print(f"Передбачений клас: {predicted_label}")

if predicted_label == '<=50K':
 print("Висновок: Людина заробляє менше або рівно 50 тисяч доларів на рік.")
else:
 print("Висновок: Людина заробляє більше 50 тисяч доларів на рік.")
