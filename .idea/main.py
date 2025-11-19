
import sklearn
import matplotlib
import numpy as np
import pandas as pd
pd.options.mode.chained_assignment = None
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import linear_model
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

fundraise_r2_train = pd.read_sas('fundraise_r2_train.sas7bdat', encoding ='utf_8')
train, validation = train_test_split(fundraise_r2_train, test_size=0.4, random_state=12345)

'''
#Show graphs of all data
numeric_features = ['Age','Salary','MinGift','GaveLastYear','Contact','Woman','NbActivities']
train[numeric_features].hist(figsize=(10, 8), bins=20)
plt.suptitle("Numeric Feature Distributions")
plt.show()
#See if data is warped or weird
print("\n=== Missing Values ===")
print(train[numeric_features].isna().sum())
print(train[numeric_features].isnull().sum())
print(train['Age'].describe())
print("Missing ages:", train['Age'].isnull().sum())
'''
#Setup for model to train on who might give
X_train = train[['Age','Salary','MinGift','GaveLastYear','Contact','Woman','NbActivities']]
Y_train = train['GaveThisYear']
X_valid = validation[['Age','Salary','MinGift','GaveLastYear','Contact','Woman','NbActivities']]
Y_valid = validation['GaveThisYear']


log_regr_prob = LogisticRegression(max_iter=1000).fit(X_train,Y_train)
log_regr_predict_prob = (log_regr_prob.predict_proba(X_valid) >= 0.5).astype(int)[:,1]
#y_pred_proba = log_regr_prob.predict_proba(X_valid)[:, 1]

DT_model_prob = DecisionTreeClassifier(max_depth=5).fit(X_train,Y_train)
DT_predict_prob = (DT_model_prob.predict_proba(X_valid) >= 0.5).astype(int)[:,1]
#Checks accuracy
#print('Model Accuracy:', "{:.4f}".format(accuracy_score(Y_valid, log_regr_predict_prob)))
#print('Confusion Matrix: \n', confusion_matrix(Y_valid, log_regr_predict_prob))
#print('Model Accuracy:', "{:.4f}".format(accuracy_score(Y_valid, DT_predict_prob)))
#print('Confusion Matrix: \n', confusion_matrix(Y_valid, DT_predict_prob))

#Setup for model training on people who gave only this year
train_gave = train.loc[(train['GaveThisYear'] ==1)]
validation_gave = validation.loc[(validation['GaveThisYear'] ==1)]

X_train_gave = train_gave[['Age','Salary','MinGift','AmtLastYear','Contact','Woman','NbActivities' ]]
Y_train_gave = train_gave['AmtThisYear']
X_valid_gave = validation_gave[['Age','Salary','MinGift','AmtLastYear','Contact','Woman','NbActivities' ]]
Y_valid_gave = validation_gave['AmtThisYear']


regr_amnt = linear_model.LinearRegression().fit(X_train_gave,Y_train_gave)
regr_predict_amnt = regr_amnt.predict(X_valid_gave)
#Rating models. Tree is better for probability of giving while Regression is better for amount given

#DT_model_amnt = DecisionTreeClassifier(max_depth=5).fit(X_train_gave,Y_train_gave)
#DT_predict_amnt = DT_model_amnt.predict(X_valid_gave)

#print('MAE ', "{:.2f}".format(metrics.mean_absolute_error(Y_valid_gave,regr_predict_amnt)))
#print('MSE ', "{:.2f}".format(metrics.mean_squared_error(Y_valid_gave,regr_predict_amnt)))
#print('RMSE ', "{:.2f}".format(np.sqrt(metrics.mean_squared_error(Y_valid_gave,regr_predict_amnt))))

#print('MAE ', "{:.2f}".format(metrics.mean_absolute_error(Y_valid_gave,DT_predict_amnt)))
#print('MSE ', "{:.2f}".format(metrics.mean_squared_error(Y_valid_gave,DT_predict_amnt)))
#print('RMSE ', "{:.2f}".format(np.sqrt(metrics.mean_squared_error(Y_valid_gave,DT_predict_amnt))))

fundraise_r2_contact_scoredata = pd.read_sas('fundraise_r2_contact_scoredata.sas7bdat', encoding ='utf_8')
fundraise_r2_nocontact_scoredata = pd.read_sas('fundraise_r2_nocontact_scoredata.sas7bdat', encoding ='utf_8')
#Use decision tree to calculate probalities
X = fundraise_r2_contact_scoredata[['Age','Salary','MinGift','GaveLastYear','Contact','Woman','NbActivities']]
DT_predict_contact = DT_model_prob.predict_proba(X)[:,1]

fundraise_r2_contact_scoredata['P_give_c'] = DT_predict_contact
fundraise_r2_contact_scoredata.sort_values(by=['P_give_c'], inplace=True,ascending=False)
fundraise_r2_contact_scoredata[['ID','P_give_c']].head()

X = fundraise_r2_nocontact_scoredata[['Age','Salary','MinGift','GaveLastYear','Contact','Woman','NbActivities']]
DT_predict_nocontact = DT_model_prob.predict_proba(X)[:,1]

fundraise_r2_nocontact_scoredata['P_give_nc'] = DT_predict_nocontact
fundraise_r2_nocontact_scoredata.sort_values(by=['P_give_nc'], inplace=True,ascending=False)
fundraise_r2_nocontact_scoredata[['ID','P_give_nc']].head()

#Use Logistic Regression to predict amount per donation
X = fundraise_r2_contact_scoredata[['Age','Salary','MinGift','AmtLastYear','Contact','Woman','NbActivities']]
regr_predict_contact = regr_amnt.predict(X)

fundraise_r2_contact_scoredata['M_c'] = regr_predict_contact
fundraise_r2_contact_scoredata.sort_values(by=['M_c'], inplace=True,ascending=False)
fundraise_r2_contact_scoredata[['ID','M_c']].head()

X = fundraise_r2_nocontact_scoredata[['Age','Salary','MinGift','AmtLastYear','Contact','Woman','NbActivities']]
regr_predict_nocontact = regr_amnt.predict(X)

fundraise_r2_nocontact_scoredata['M_nc'] = regr_predict_nocontact
fundraise_r2_nocontact_scoredata.sort_values(by=['M_nc'], inplace=True,ascending=False)
fundraise_r2_nocontact_scoredata[['ID','M_nc']].head()

#Compute Uplift. Uplift = contact - no contact
fundraise_r2_scoredata_merged = pd.merge(fundraise_r2_contact_scoredata, fundraise_r2_nocontact_scoredata[['ID','P_give_nc','M_nc']], on=["ID"], how="right")
fundraise_r2_scoredata_merged['Uplift'] = (fundraise_r2_scoredata_merged['M_c']*fundraise_r2_scoredata_merged['P_give_c'])-(fundraise_r2_scoredata_merged['M_nc']*fundraise_r2_scoredata_merged['P_give_nc'])
fundraise_r2_scoredata_merged.sort_values(by=['Uplift'], ascending=False, inplace=True)
#Code for plotting graphs
#Plot size parameters
plt.figure(figsize=(10,3))

#Plot the model prediction per age for a sample of the data
data_scatter = fundraise_r2_scoredata_merged[['Age','Uplift']].sample(500)
plt.subplot(1, 2, 1)
scatter = plt.scatter('Age','Uplift', data=data_scatter)
plt.xlabel('Age')
plt.ylabel('Uplift Prediction')

#Plot the average prediction per education level
data_bar = fundraise_r2_scoredata_merged.groupby('Education', as_index=False)['Uplift'].mean()
plt.subplot(1, 2, 2)
bar = plt.bar('Education', 'Uplift', data=data_bar)
plt.xlabel('Education')
plt.ylabel('Uplift Prediction')
plt.show()

'''
#Extra debug stuff that I had lying around and stuff from the previous introductory project
#AUC
auc = roc_auc_score(Y_valid, y_pred_proba)

# Log Loss
logloss = log_loss(Y_valid, y_pred_proba)

# Brier Score
brier = brier_score_loss(Y_valid, y_pred_proba)

print(f"AUC: {auc:.4f}")
print(f"LogLoss: {logloss:.4f}")
print(f"Brier Score: {brier:.4f}")
'''


'''
fundraise_r2_train.head()        # Show the first 5 rows
fundraise_r2_train.tail()        # Show the last 5 rows
fundraise_r2_train.info()        # Summary of columns, data types, and non-null counts
fundraise_r2_train.shape         # Tuple of (rows, columns)
fundraise_r2_train.columns       # List of column names
fundraise_r2_train.dtypes        # Data types of each column
fundraise_r2_train.describe()    # Summary statistics for numeric columns
fundraise_r2_train.sample(5)     # Random 5 rows
'''

'''
fundraise_r1_scoredata = pd.read_sas('C:\\Users\\mecha\\Desktop\\Cortex Stuff\\CORTEXfr-Coding\\CORTEXfr-Coding\\Data\\fundraise_r1_scoredata.sas7bdat', encoding ='utf_8')
fundraise_r1_train = pd.read_sas('C:\\Users\\mecha\\Desktop\\Cortex Stuff\\CORTEXfr-Coding\\CORTEXfr-Coding\\Data\\fundraise_r1_train.sas7bdat', encoding ='utf_8')
print(fundraise_r1_train.sample(5))
print(fundraise_r1_train.describe().round(2))
train, validation = train_test_split(fundraise_r1_train, test_size=0.4, random_state=12345)


X_train = train[['Age', 'Salary','MinGift', 'AmtLastYear','Woman', 'NbActivities' ]]
Y_train = train['AmtThisYear']
X_valid = validation[['Age', 'Salary','MinGift', 'AmtLastYear','Woman', 'NbActivities']]
Y_valid = validation['AmtThisYear']


regr = linear_model.LinearRegression().fit(X_train,Y_train)
regr_predict=regr.predict(X_valid) #Predictions on Validation data
print("Coefficients:", regr.coef_)
print('MAE ', "{:.2f}".format(metrics.mean_absolute_error(Y_valid,regr_predict)))
print('MSE ', "{:.2f}".format(metrics.mean_squared_error(Y_valid,regr_predict)))
print('RMSE ', "{:.2f}".format(np.sqrt(metrics.mean_squared_error(Y_valid,regr_predict))))

X = fundraise_r1_scoredata[['Age', 'Salary','MinGift', 'AmtLastYear','Woman', 'NbActivities']]
regr_predict_end=regr.predict(X)

fundraise_r1_scoredata['Prediction'] = regr_predict_end
fundraise_r1_scoredata.sort_values(by=['Prediction'], inplace=True,ascending=False)
fundraise_r1_scoredata[['ID','Prediction']].head(10)

#Plot size parameters
plt.figure(figsize=(10,3))

#Plot the model prediction per age for a sample of the data
data_scatter = fundraise_r1_scoredata[['Age','Prediction']].sample(500)
plt.subplot(1, 2, 1)
scatter = plt.scatter('Age','Prediction', data=data_scatter)
plt.xlabel('Age')
plt.ylabel('Model Prediction')

#Plot the average prediction per education level
data_bar = fundraise_r1_scoredata.groupby('Education', as_index=False)['Prediction'].mean()
plt.subplot(1, 2, 2)
bar = plt.bar('Education', 'Prediction', data=data_bar)
plt.xlabel('Education')
plt.ylabel('Model Prediction')
plt.show()

# Select number of IDs to submit
NB = 10000

#Submission based on Python model
#submission = fundraise_r1_scoredata[['ID']].astype(int).head(NB)

#submission.to_csv(Level1_Result_Python.csv', index=False, header = None)
'''