import pandas as pd
from sklearn.linear_model import LogisticRegression

df = pd.read_csv('pizza.csv') # Load your dataset 
print(df.shape)

print(df.head())
print(df['BUY_PIZZA'].value_counts())

X = df.drop(columns=['BUY_PIZZA'],axis=1) # Features   
y = df['BUY_PIZZA']  # Target variable  

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,)

#step 7 - Model Training    \
model = LogisticRegression()    

#train the model with training data
model.fit(X_train, y_train)

#prediction on test data
age = int(input("Enter age: "))
weight = int(input("Enter weight: "))   

pred = model.predict([[age, weight]])

#print
if (pred.item()==1):
    print("Person will buy pizza")
else:
    print("Person will not buy pizza")
print("Accuracy : ", model.score(X_test, y_test))
