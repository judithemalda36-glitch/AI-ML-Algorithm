import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
df=pd.read_csv('C:\\Users\\ELCOT\\Downloads\\house_price_dataset.csv')
x=df[['Area_sqft']]
y=df['House_Price']
model=LinearRegression()
model.fit(x,y)
sqft=float(input('Enter house area in square feet:'))
new_area=pd.DataFrame({'Area_sqft':[sqft]})
Predicted_Price=model.predict(new_area)
print('predicted price for 1200sqft house:',round(Predicted_Price[0],2))
x_line=pd.DataFrame({'Area_sqft':np.linspace(x.min().iloc[0],x.max().iloc[0],100)})
y_line=model.predict(x_line)
plt.scatter(x['Area_sqft'],y,label="Actual Prices")
plt.plot(x_line['Area_sqft'],y_line,label="Regression Line")
plt.scatter(1200,Predicted_Price,marker='x',s=100,label="Prediction")
plt.xlabel("Area(sqft)")
plt.ylabel("House price")
plt.title("House price prediction")
plt.legend()
plt.show()
