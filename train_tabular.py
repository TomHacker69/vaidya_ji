import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
import joblib, os

os.makedirs('models', exist_ok=True)
df = pd.read_csv('data/pima_synthetic.csv')
X = df.drop('Outcome', axis=1)
y = df['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]
print('Accuracy:', accuracy_score(y_test,y_pred))
print('AUC:', roc_auc_score(y_test,y_proba))
print(confusion_matrix(y_test,y_pred))
joblib.dump(model,'models/diabetes_rf.pkl')
print('Model saved to models/diabetes_rf.pkl')