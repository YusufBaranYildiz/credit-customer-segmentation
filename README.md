{
 "metadata": {
  "kernelspec": {
   "language": "python",
   "display_name": "Python 3",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.13.16",
   "mimetype": "text/x-python",
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "pygments_lexer": "ipython3",
   "nbconvert_exporter": "python",
   "file_extension": ".py"
  },
  "kaggle": {
   "accelerator": "none",
   "dataSources": [],
   "dockerImageVersionId": 28755,
   "isInternetEnabled": false,
   "language": "python",
   "sourceType": "notebook",
   "isGpuEnabled": false
  }
 },
 "nbformat_minor": 4,
 "nbformat": 4,
 "cells": [
  {
   "cell_type": "markdown",
   "source": [
    "## Amaç\n",
    "\n",
    "Bu çalışmanın amacı, 1.000 müşterinin demografik ve kredi kullanım özelliklerini KMeans ile anlamlı müşteri segmentlerine ayırmaktır. Kategorik değişkenler sayısal veya ikili biçime dönüştürülmüş, farklı küme sayıları silhouette skoru ve dirsek grafiğiyle karşılaştırılmış, ardından StandardScaler ile ölçeklendirilen veri üç kümede incelenmiştir."
   ],
   "metadata": {}
  },
  {
   "cell_type": "code",
   "source": "import pandas as pd",
   "metadata": {
    "_uuid": "8f2839f25d086af736a60e9eeb907d3b93b6e0e5",
    "_cell_guid": "b1076dfc-b9ad-4769-8c92-a6c4dae69d19",
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:36:19.850363Z",
     "iopub.execute_input": "2026-12-28T15:36:19.850623Z",
     "iopub.status.idle": "2026-12-28T15:36:20.962692Z",
     "shell.execute_reply.started": "2026-12-28T15:36:19.850590Z",
     "shell.execute_reply": "2026-12-28T15:36:20.961829Z"
    }
   },
   "outputs": [],
   "execution_count": 1
  },
  {
   "cell_type": "code",
   "source": "df=pd.read_csv(\"/kaggle/input/datasets/yusufbaranyildiz/creditt/credit_scoring.csv\")",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:36:20.965574Z",
     "iopub.execute_input": "2026-12-28T15:36:20.966291Z",
     "iopub.status.idle": "2026-12-28T15:36:21.245994Z",
     "shell.execute_reply.started": "2026-12-28T15:36:20.966253Z",
     "shell.execute_reply": "2026-12-28T15:36:21.245031Z"
    }
   },
   "outputs": [],
   "execution_count": 2
  },
  {
   "cell_type": "code",
   "source": "df.head()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:36:21.247464Z",
     "iopub.execute_input": "2026-12-28T15:36:21.248039Z",
     "iopub.status.idle": "2026-12-28T15:36:21.286900Z",
     "shell.execute_reply.started": "2026-12-28T15:36:21.248003Z",
     "shell.execute_reply": "2026-12-28T15:36:21.286068Z"
    }
   },
   "outputs": [
    {
     "execution_count": 3,
     "output_type": "execute_result",
     "data": {
      "text/plain": "   Age  Gender Marital Status Education Level Employment Status  \\\n0   60    Male        Married          Master          Employed   \n1   25    Male        Married     High School        Unemployed   \n2   30  Female         Single          Master          Employed   \n3   58  Female        Married             PhD        Unemployed   \n4   32    Male        Married        Bachelor     Self-Employed   \n\n   Credit Utilization Ratio  Payment History  Number of Credit Accounts  \\\n0                      0.22           2685.0                          2   \n1                      0.20           2371.0                          9   \n2                      0.22           2771.0                          6   \n3                      0.12           1371.0                          2   \n4                      0.99            828.0                          2   \n\n   Loan Amount  Interest Rate  Loan Term   Type of Loan  \n0      4675000           2.65         48  Personal Loan  \n1      3619000           5.19         60      Auto Loan  \n2       957000           2.76         12      Auto Loan  \n3      4731000           6.57         60      Auto Loan  \n4      3289000           6.28         36  Personal Loan  ",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>Age</th>\n      <th>Gender</th>\n      <th>Marital Status</th>\n      <th>Education Level</th>\n      <th>Employment Status</th>\n      <th>Credit Utilization Ratio</th>\n      <th>Payment History</th>\n      <th>Number of Credit Accounts</th>\n      <th>Loan Amount</th>\n      <th>Interest Rate</th>\n      <th>Loan Term</th>\n      <th>Type of Loan</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>60</td>\n      <td>Male</td>\n      <td>Married</td>\n      <td>Master</td>\n      <td>Employed</td>\n      <td>0.22</td>\n      <td>2685.0</td>\n      <td>2</td>\n      <td>4675000</td>\n      <td>2.65</td>\n      <td>48</td>\n      <td>Personal Loan</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>25</td>\n      <td>Male</td>\n      <td>Married</td>\n      <td>High School</td>\n      <td>Unemployed</td>\n      <td>0.20</td>\n      <td>2371.0</td>\n      <td>9</td>\n      <td>3619000</td>\n      <td>5.19</td>\n      <td>60</td>\n      <td>Auto Loan</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>30</td>\n      <td>Female</td>\n      <td>Single</td>\n      <td>Master</td>\n      <td>Employed</td>\n      <td>0.22</td>\n      <td>2771.0</td>\n      <td>6</td>\n      <td>957000</td>\n      <td>2.76</td>\n      <td>12</td>\n      <td>Auto Loan</td>\n    </tr>\n    <tr>\n      <th>3</th>\n      <td>58</td>\n      <td>Female</td>\n      <td>Married</td>\n      <td>PhD</td>\n      <td>Unemployed</td>\n      <td>0.12</td>\n      <td>1371.0</td>\n      <td>2</td>\n      <td>4731000</td>\n      <td>6.57</td>\n      <td>60</td>\n      <td>Auto Loan</td>\n    </tr>\n    <tr>\n      <th>4</th>\n      <td>32</td>\n      <td>Male</td>\n      <td>Married</td>\n      <td>Bachelor</td>\n      <td>Self-Employed</td>\n      <td>0.99</td>\n      <td>828.0</td>\n      <td>2</td>\n      <td>3289000</td>\n      <td>6.28</td>\n      <td>36</td>\n      <td>Personal Loan</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 3
  },
  {
   "cell_type": "code",
   "source": "df.info(\n)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:36:21.288084Z",
     "iopub.execute_input": "2026-12-28T15:36:21.288412Z",
     "iopub.status.idle": "2026-12-28T15:36:21.316573Z",
     "shell.execute_reply.started": "2026-12-28T15:36:21.288382Z",
     "shell.execute_reply": "2026-12-28T15:36:21.315661Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "text": "<class 'pandas.core.frame.DataFrame'>\nRangeIndex: 1000 entries, 0 to 999\nData columns (total 12 columns):\n #   Column                     Non-Null Count  Dtype  \n---  ------                     --------------  -----  \n 0   Age                        1000 non-null   int64  \n 1   Gender                     1000 non-null   object \n 2   Marital Status             1000 non-null   object \n 3   Education Level            1000 non-null   object \n 4   Employment Status          1000 non-null   object \n 5   Credit Utilization Ratio   1000 non-null   float64\n 6   Payment History            1000 non-null   float64\n 7   Number of Credit Accounts  1000 non-null   int64  \n 8   Loan Amount                1000 non-null   int64  \n 9   Interest Rate              1000 non-null   float64\n 10  Loan Term                  1000 non-null   int64  \n 11  Type of Loan               1000 non-null   object \ndtypes: float64(3), int64(4), object(5)\nmemory usage: 93.9+ KB\n",
     "output_type": "stream"
    }
   ],
   "execution_count": 4
  },
  {
   "cell_type": "code",
   "source": "df.shape",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:36:21.317759Z",
     "iopub.execute_input": "2026-12-28T15:36:21.318142Z",
     "iopub.status.idle": "2026-12-28T15:36:21.323426Z",
     "shell.execute_reply.started": "2026-12-28T15:36:21.318091Z",
     "shell.execute_reply": "2026-12-28T15:36:21.322415Z"
    }
   },
   "outputs": [
    {
     "execution_count": 5,
     "output_type": "execute_result",
     "data": {
      "text/plain": "(1000, 12)"
     },
     "metadata": {}
    }
   ],
   "execution_count": 5
  },
  {
   "cell_type": "code",
   "source": "df.isnull().sum()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:36:21.324477Z",
     "iopub.execute_input": "2026-12-28T15:36:21.324817Z",
     "iopub.status.idle": "2026-12-28T15:36:21.342843Z",
     "shell.execute_reply.started": "2026-12-28T15:36:21.324784Z",
     "shell.execute_reply": "2026-12-28T15:36:21.341957Z"
    }
   },
   "outputs": [
    {
     "execution_count": 6,
     "output_type": "execute_result",
     "data": {
      "text/plain": "Age                          0\nGender                       0\nMarital Status               0\nEducation Level              0\nEmployment Status            0\nCredit Utilization Ratio     0\nPayment History              0\nNumber of Credit Accounts    0\nLoan Amount                  0\nInterest Rate                0\nLoan Term                    0\nType of Loan                 0\ndtype: int64"
     },
     "metadata": {}
    }
   ],
   "execution_count": 6
  },
  {
   "cell_type": "code",
   "source": "df[\"Type of Loan\"].value_counts()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:36:21.345652Z",
     "iopub.execute_input": "2026-12-28T15:36:21.346041Z",
     "iopub.status.idle": "2026-12-28T15:36:21.362502Z",
     "shell.execute_reply.started": "2026-12-28T15:36:21.346017Z",
     "shell.execute_reply": "2026-12-28T15:36:21.361699Z"
    }
   },
   "outputs": [
    {
     "execution_count": 7,
     "output_type": "execute_result",
     "data": {
      "text/plain": "Type of Loan\nAuto Loan        348\nHome Loan        328\nPersonal Loan    324\nName: count, dtype: int64"
     },
     "metadata": {}
    }
   ],
   "execution_count": 7
  },
  {
   "cell_type": "code",
   "source": "df['Gender'] = df['Gender'].map({'Female': 0, 'Male': 1}).astype('int64')\ndf['Education Level'] = df['Education Level'].map({'High School': 1, 'Bachelor': 2, 'Master': 3, 'PhD': 4}).astype('int64')\ndf['Employment Status'] = df['Employment Status'].map({'Unemployed': 0, 'Employed': 1, 'Self-Employed': 2}).astype('int64')\ndf = pd.get_dummies(df, columns=['Marital Status', 'Type of Loan'], dtype='int64')\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:37:35.927513Z",
     "iopub.execute_input": "2026-12-28T15:37:35.927965Z",
     "iopub.status.idle": "2026-12-28T15:37:35.943841Z",
     "shell.execute_reply.started": "2026-12-28T15:37:35.927935Z",
     "shell.execute_reply": "2026-12-28T15:37:35.942827Z"
    }
   },
   "outputs": [],
   "execution_count": 10
  },
  {
   "cell_type": "code",
   "source": "from sklearn.cluster import KMeans\nfrom sklearn.metrics import silhouette_score",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:37:38.058226Z",
     "iopub.execute_input": "2026-12-28T15:37:38.058861Z",
     "iopub.status.idle": "2026-12-28T15:37:39.169484Z",
     "shell.execute_reply.started": "2026-12-28T15:37:38.058833Z",
     "shell.execute_reply": "2026-12-28T15:37:39.168798Z"
    }
   },
   "outputs": [],
   "execution_count": 11
  },
  {
   "cell_type": "code",
   "source": "df.head()",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:37:40.066497Z",
     "iopub.execute_input": "2026-12-28T15:37:40.067442Z",
     "iopub.status.idle": "2026-12-28T15:37:40.080987Z",
     "shell.execute_reply.started": "2026-12-28T15:37:40.067413Z",
     "shell.execute_reply": "2026-12-28T15:37:40.080184Z"
    }
   },
   "outputs": [
    {
     "execution_count": 12,
     "output_type": "execute_result",
     "data": {
      "text/plain": "   Age  Gender  Education Level  Employment Status  Credit Utilization Ratio  \\\n0   60       1                3                  1                      0.22   \n1   25       1                1                  0                      0.20   \n2   30       0                3                  1                      0.22   \n3   58       0                4                  0                      0.12   \n4   32       1                2                  2                      0.99   \n\n   Payment History  Number of Credit Accounts  Loan Amount  Interest Rate  \\\n0           2685.0                          2      4675000           2.65   \n1           2371.0                          9      3619000           5.19   \n2           2771.0                          6       957000           2.76   \n3           1371.0                          2      4731000           6.57   \n4            828.0                          2      3289000           6.28   \n\n   Loan Term  Marital Status_Divorced  Marital Status_Married  \\\n0         48                        0                       1   \n1         60                        0                       1   \n2         12                        0                       0   \n3         60                        0                       1   \n4         36                        0                       1   \n\n   Marital Status_Single  Type of Loan_Auto Loan  Type of Loan_Home Loan  \\\n0                      0                       0                       0   \n1                      0                       1                       0   \n2                      1                       1                       0   \n3                      0                       1                       0   \n4                      0                       0                       0   \n\n   Type of Loan_Personal Loan  \n0                           1  \n1                           0  \n2                           0  \n3                           0  \n4                           1  ",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>Age</th>\n      <th>Gender</th>\n      <th>Education Level</th>\n      <th>Employment Status</th>\n      <th>Credit Utilization Ratio</th>\n      <th>Payment History</th>\n      <th>Number of Credit Accounts</th>\n      <th>Loan Amount</th>\n      <th>Interest Rate</th>\n      <th>Loan Term</th>\n      <th>Marital Status_Divorced</th>\n      <th>Marital Status_Married</th>\n      <th>Marital Status_Single</th>\n      <th>Type of Loan_Auto Loan</th>\n      <th>Type of Loan_Home Loan</th>\n      <th>Type of Loan_Personal Loan</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>60</td>\n      <td>1</td>\n      <td>3</td>\n      <td>1</td>\n      <td>0.22</td>\n      <td>2685.0</td>\n      <td>2</td>\n      <td>4675000</td>\n      <td>2.65</td>\n      <td>48</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>1</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>25</td>\n      <td>1</td>\n      <td>1</td>\n      <td>0</td>\n      <td>0.20</td>\n      <td>2371.0</td>\n      <td>9</td>\n      <td>3619000</td>\n      <td>5.19</td>\n      <td>60</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>30</td>\n      <td>0</td>\n      <td>3</td>\n      <td>1</td>\n      <td>0.22</td>\n      <td>2771.0</td>\n      <td>6</td>\n      <td>957000</td>\n      <td>2.76</td>\n      <td>12</td>\n      <td>0</td>\n      <td>0</td>\n      <td>1</td>\n      <td>1</td>\n      <td>0</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>3</th>\n      <td>58</td>\n      <td>0</td>\n      <td>4</td>\n      <td>0</td>\n      <td>0.12</td>\n      <td>1371.0</td>\n      <td>2</td>\n      <td>4731000</td>\n      <td>6.57</td>\n      <td>60</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>4</th>\n      <td>32</td>\n      <td>1</td>\n      <td>2</td>\n      <td>2</td>\n      <td>0.99</td>\n      <td>828.0</td>\n      <td>2</td>\n      <td>3289000</td>\n      <td>6.28</td>\n      <td>36</td>\n      <td>0</td>\n      <td>1</td>\n      <td>0</td>\n      <td>0</td>\n      <td>0</td>\n      <td>1</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 12
  },
  {
   "cell_type": "code",
   "source": "from sklearn.preprocessing import StandardScaler\nx = StandardScaler().fit_transform(df)\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:37:41.044348Z",
     "iopub.execute_input": "2026-12-28T15:37:41.045076Z",
     "iopub.status.idle": "2026-12-28T15:37:41.054125Z",
     "shell.execute_reply.started": "2026-12-28T15:37:41.045045Z",
     "shell.execute_reply": "2026-12-28T15:37:41.053301Z"
    }
   },
   "outputs": [],
   "execution_count": 13
  },
  {
   "cell_type": "code",
   "source": "x = df",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:38:06.588674Z",
     "iopub.execute_input": "2026-12-28T15:38:06.589004Z",
     "iopub.status.idle": "2026-12-28T15:38:06.593169Z",
     "shell.execute_reply.started": "2026-12-28T15:38:06.588980Z",
     "shell.execute_reply": "2026-12-28T15:38:06.592346Z"
    }
   },
   "outputs": [],
   "execution_count": 14
  },
  {
   "cell_type": "code",
   "source": "model=KMeans(3)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:38:15.101255Z",
     "iopub.execute_input": "2026-12-28T15:38:15.102170Z",
     "iopub.status.idle": "2026-12-28T15:38:15.105876Z",
     "shell.execute_reply.started": "2026-12-28T15:38:15.102141Z",
     "shell.execute_reply": "2026-12-28T15:38:15.104987Z"
    }
   },
   "outputs": [],
   "execution_count": 15
  },
  {
   "cell_type": "code",
   "source": "model=model.fit(x)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:38:55.116516Z",
     "iopub.execute_input": "2026-12-28T15:38:55.117167Z",
     "iopub.status.idle": "2026-12-28T15:38:55.173357Z",
     "shell.execute_reply.started": "2026-12-28T15:38:55.117139Z",
     "shell.execute_reply": "2026-12-28T15:38:55.172781Z"
    }
   },
   "outputs": [],
   "execution_count": 17
  },
  {
   "cell_type": "code",
   "source": "tahmin=model.predict(x)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:38:56.169555Z",
     "iopub.execute_input": "2026-12-28T15:38:56.170451Z",
     "iopub.status.idle": "2026-12-28T15:38:56.176650Z",
     "shell.execute_reply.started": "2026-12-28T15:38:56.170423Z",
     "shell.execute_reply": "2026-12-28T15:38:56.175935Z"
    }
   },
   "outputs": [],
   "execution_count": 18
  },
  {
   "cell_type": "code",
   "source": "x['cluster']=tahmin",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:39:19.870220Z",
     "iopub.execute_input": "2026-12-28T15:39:19.870903Z",
     "iopub.status.idle": "2026-12-28T15:39:19.875418Z",
     "shell.execute_reply.started": "2026-12-28T15:39:19.870873Z",
     "shell.execute_reply": "2026-12-28T15:39:19.874515Z"
    }
   },
   "outputs": [],
   "execution_count": 19
  },
  {
   "cell_type": "code",
   "source": "import seaborn as sns",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:39:29.619712Z",
     "iopub.execute_input": "2026-12-28T15:39:29.620261Z",
     "iopub.status.idle": "2026-12-28T15:39:29.980521Z",
     "shell.execute_reply.started": "2026-12-28T15:39:29.620226Z",
     "shell.execute_reply": "2026-12-28T15:39:29.979961Z"
    }
   },
   "outputs": [],
   "execution_count": 20
  },
  {
   "cell_type": "code",
   "source": "silhouette_score(x, tahmin)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:39:40.382579Z",
     "iopub.execute_input": "2026-12-28T15:39:40.383386Z",
     "iopub.status.idle": "2026-12-28T15:39:40.421605Z",
     "shell.execute_reply.started": "2026-12-28T15:39:40.383358Z",
     "shell.execute_reply": "2026-12-28T15:39:40.420903Z"
    }
   },
   "outputs": [
    {
     "execution_count": 21,
     "output_type": "execute_result",
     "data": {
      "text/plain": "np.float64(0.5901020915134206)"
     },
     "metadata": {}
    }
   ],
   "execution_count": 21
  },
  {
   "cell_type": "code",
   "source": "#wcss= within cluster sum of squares\nwcss=[]\nss=[]\nfor i in range(2,10):\n    model=KMeans(i)\n    model=model.fit(x)\n    tahmin=model.predict(x)\n    ss1=silhouette_score(x,tahmin)\n    ss.append(ss1)\n    print(ss1)\n    wcss.append(model.inertia_)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:39:50.934282Z",
     "iopub.execute_input": "2026-12-28T15:39:50.935029Z",
     "iopub.status.idle": "2026-12-28T15:39:51.347157Z",
     "shell.execute_reply.started": "2026-12-28T15:39:50.935000Z",
     "shell.execute_reply": "2026-12-28T15:39:51.346488Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "text": "0.6169395167347513\n0.5887763857013965\n0.5733100801034701\n0.5676909882239886\n0.5457564604012515\n0.5547193558326343\n0.5420133061608828\n0.5457626261816342\n",
     "output_type": "stream"
    }
   ],
   "execution_count": 22
  },
  {
   "cell_type": "code",
   "source": "import matplotlib.pyplot as plt",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:40:01.329588Z",
     "iopub.execute_input": "2026-12-28T15:40:01.330005Z",
     "iopub.status.idle": "2026-12-28T15:40:01.333950Z",
     "shell.execute_reply.started": "2026-12-28T15:40:01.329979Z",
     "shell.execute_reply": "2026-12-28T15:40:01.333159Z"
    }
   },
   "outputs": [],
   "execution_count": 23
  },
  {
   "cell_type": "code",
   "source": "plt.plot(range(2,10),wcss)",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:40:10.432525Z",
     "iopub.execute_input": "2026-12-28T15:40:10.433128Z",
     "iopub.status.idle": "2026-12-28T15:40:10.603510Z",
     "shell.execute_reply.started": "2026-12-28T15:40:10.433100Z",
     "shell.execute_reply": "2026-12-28T15:40:10.602899Z"
    }
   },
   "outputs": [
    {
     "execution_count": 24,
     "output_type": "execute_result",
     "data": {
      "text/plain": "[<matplotlib.lines.Line2D at 0x7f679deeefd0>]"
     },
     "metadata": {}
    },
    {
     "output_type": "display_data",
     "data": {
      "text/plain": "<Figure size 640x480 with 1 Axes>",
      "image/png": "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w2E4HA7j0UcfNT755BPj6aefNhISEowXXnjB7GimeO211wybzWYcP37c7Cgh4/f7je9973uGxWIx7Ha7YbFYjMcff9zsWCE1e/Zs46qrrjKOHz9u+Hw+4+WXXzasVqsxduzYkGeJqmJx3333GcOGDTPKysrMjhJSXq/XOHDggLFt2zbjkUceMbKysow9e/aYHSskSktLjezsbGPnzp2dz8Vasfi8mpoaw+l0xsw4LC4uzpg9e3a35771rW8Zl156qUmJzHXdddcZN954o9kxQurVV1818vLyjFdffdX49NNPjZdeesnIyMiIqXJZUlJiXHnllYYkw2azGTNnzjSWLFlijB8/PuRZoqZYLFu2zMjLyzMOHTpkdhTTzZs3z/jGN75hdoyQeP311zv/Qep4SDIsFoths9kMn89ndkRTzJgxw3jkkUfMjhESBQUFxj333NPtud/85jdGbm6uSYnMc+TIEcNqtRpvvPGG2VFCKi8vz/j1r3/d7bkf//jHxrhx40xKZJ76+nrjxIkThmEYxq233mrccMMNIc8Q8edYGIah5cuX6/XXX9eGDRs0YsQIsyOZLhAIyOv1mh0jJObNm6ddu3apqKio8zFjxgwtWbJERUVFstlsZkcMufr6eh08eFA5OTlmRwmJOXPmnHWJ+f79+zVs2DCTEpln1apVys7O1qJFi8yOElKNjY2yWrv/OrPZbAoEAiYlMk9ycrJycnJUU1Oj9evX66abbgp5hoi/Jm3ZsmV65ZVX9Oc//1mpqakqLy+XJLlcLiUmJpqcbuA9+uijWrhwoQoKCuTxePTKK69o48aNWr9+vdnRQiI1NVWTJk3q9lxycrIyMzPPej5aPfzww1q8eLGGDRumEydO6LHHHpPNZtNtt91mdrSQ+Pa3v63LLrtMjz/+uG699VZ9/PHHeuaZZ/TMM8+YHS2kAoGAVq1apTvvvDOmLjeWpMWLF+unP/2pCgoKVFhYqB07dujnP/+5li5dana0kFm/fr0Mw9C4ceNUUlKi7373uxo/frzuvvvu0IcJ+RpJkEk652PVqlVmRwuJpUuXGsOGDTPi4+ONQYMGGfPmzTPeeusts2OZKtbOsfjKV75i5OTkGPHx8cbQoUONr3zlK0ZJSYnZsULqr3/9qzFp0iTD4XAY48ePN5555hmzI4Xc+vXrDUnGvn37zI4Scm6323jwwQeNgoICIyEhwRg5cqTxgx/8wPB6vWZHC5nXXnvNGDlypBEfH28MGTLEWLZsmVFbW2tKFm6bDgAAgibiz7EAAADhg2IBAACChmIBAACChmIBAACChmIBAACChmIBAACChmIBAACChmIBAACChmIBAACChmIBAACChmIBAACChmIBAACC5v8H7q6UJnE4cV0AAAAASUVORK5CYII=\n"
     },
     "metadata": {}
    }
   ],
   "execution_count": 24
  },
  {
   "cell_type": "code",
   "source": "from sklearn.preprocessing import StandardScaler\n\nscaler = StandardScaler()\nx_scaled = scaler.fit_transform(x.drop('cluster', axis=1, errors='ignore'))\n\nmodel = KMeans(n_clusters=3, random_state=42)\ndf['cluster'] = model.fit_predict(x_scaled)\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:40:24.324179Z",
     "iopub.execute_input": "2026-12-28T15:40:24.325132Z",
     "iopub.status.idle": "2026-12-28T15:40:24.338455Z",
     "shell.execute_reply.started": "2026-12-28T15:40:24.325104Z",
     "shell.execute_reply": "2026-12-28T15:40:24.337832Z"
    }
   },
   "outputs": [],
   "execution_count": 25
  },
  {
   "cell_type": "code",
   "source": "df.groupby('cluster').mean(numeric_only=True)\n",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:40:36.631446Z",
     "iopub.execute_input": "2026-12-28T15:40:36.631988Z",
     "iopub.status.idle": "2026-12-28T15:40:36.654900Z",
     "shell.execute_reply.started": "2026-12-28T15:40:36.631958Z",
     "shell.execute_reply": "2026-12-28T15:40:36.653966Z"
    }
   },
   "outputs": [
    {
     "execution_count": 26,
     "output_type": "execute_result",
     "data": {
      "text/plain": "               Age    Gender  Education Level  Employment Status  \\\ncluster                                                            \n0        43.941358  0.506173         2.515432           1.046296   \n1        42.552511  0.525114         2.438356           0.963470   \n2        41.894967  0.485777         2.522976           1.032823   \n\n         Credit Utilization Ratio  Payment History  Number of Credit Accounts  \\\ncluster                                                                         \n0                        0.498549      1493.672840                   5.453704   \n1                        0.527123      1396.050228                   5.726027   \n2                        0.509803      1451.048140                   5.599562   \n\n          Loan Amount  Interest Rate  Loan Term  Marital Status_Divorced  \\\ncluster                                                                    \n0        2.424407e+06      10.348488  36.703704                 0.330247   \n1        2.524416e+06      10.603014  36.821918                 1.000000   \n2        2.479313e+06      10.966368  37.575492                 0.000000   \n\n         Marital Status_Married  Marital Status_Single  \\\ncluster                                                  \n0                      0.339506               0.330247   \n1                      0.000000               0.000000   \n2                      0.525164               0.474836   \n\n         Type of Loan_Auto Loan  Type of Loan_Home Loan  \\\ncluster                                                   \n0                      0.000000                0.000000   \n1                      0.547945                0.452055   \n2                      0.498906                0.501094   \n\n         Type of Loan_Personal Loan  \ncluster                              \n0                               1.0  \n1                               0.0  \n2                               0.0  ",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>Age</th>\n      <th>Gender</th>\n      <th>Education Level</th>\n      <th>Employment Status</th>\n      <th>Credit Utilization Ratio</th>\n      <th>Payment History</th>\n      <th>Number of Credit Accounts</th>\n      <th>Loan Amount</th>\n      <th>Interest Rate</th>\n      <th>Loan Term</th>\n      <th>Marital Status_Divorced</th>\n      <th>Marital Status_Married</th>\n      <th>Marital Status_Single</th>\n      <th>Type of Loan_Auto Loan</th>\n      <th>Type of Loan_Home Loan</th>\n      <th>Type of Loan_Personal Loan</th>\n    </tr>\n    <tr>\n      <th>cluster</th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n      <th></th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>43.941358</td>\n      <td>0.506173</td>\n      <td>2.515432</td>\n      <td>1.046296</td>\n      <td>0.498549</td>\n      <td>1493.672840</td>\n      <td>5.453704</td>\n      <td>2.424407e+06</td>\n      <td>10.348488</td>\n      <td>36.703704</td>\n      <td>0.330247</td>\n      <td>0.339506</td>\n      <td>0.330247</td>\n      <td>0.000000</td>\n      <td>0.000000</td>\n      <td>1.0</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>42.552511</td>\n      <td>0.525114</td>\n      <td>2.438356</td>\n      <td>0.963470</td>\n      <td>0.527123</td>\n      <td>1396.050228</td>\n      <td>5.726027</td>\n      <td>2.524416e+06</td>\n      <td>10.603014</td>\n      <td>36.821918</td>\n      <td>1.000000</td>\n      <td>0.000000</td>\n      <td>0.000000</td>\n      <td>0.547945</td>\n      <td>0.452055</td>\n      <td>0.0</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>41.894967</td>\n      <td>0.485777</td>\n      <td>2.522976</td>\n      <td>1.032823</td>\n      <td>0.509803</td>\n      <td>1451.048140</td>\n      <td>5.599562</td>\n      <td>2.479313e+06</td>\n      <td>10.966368</td>\n      <td>37.575492</td>\n      <td>0.000000</td>\n      <td>0.525164</td>\n      <td>0.474836</td>\n      <td>0.498906</td>\n      <td>0.501094</td>\n      <td>0.0</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 26
  },
  {
   "cell_type": "code",
   "source": "df[['cluster']]",
   "metadata": {
    "trusted": true,
    "execution": {
     "iopub.status.busy": "2026-12-28T15:40:46.672117Z",
     "iopub.execute_input": "2026-12-28T15:40:46.672545Z",
     "iopub.status.idle": "2026-12-28T15:40:46.683166Z",
     "shell.execute_reply.started": "2026-12-28T15:40:46.672520Z",
     "shell.execute_reply": "2026-12-28T15:40:46.682262Z"
    }
   },
   "outputs": [
    {
     "execution_count": 27,
     "output_type": "execute_result",
     "data": {
      "text/plain": "     cluster\n0          0\n1          2\n2          2\n3          2\n4          0\n..       ...\n995        1\n996        1\n997        0\n998        2\n999        2\n\n[1000 rows x 1 columns]",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>cluster</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>2</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>2</td>\n    </tr>\n    <tr>\n      <th>3</th>\n      <td>2</td>\n    </tr>\n    <tr>\n      <th>4</th>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>...</th>\n      <td>...</td>\n    </tr>\n    <tr>\n      <th>995</th>\n      <td>1</td>\n    </tr>\n    <tr>\n      <th>996</th>\n      <td>1</td>\n    </tr>\n    <tr>\n      <th>997</th>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>998</th>\n      <td>2</td>\n    </tr>\n    <tr>\n      <th>999</th>\n      <td>2</td>\n    </tr>\n  </tbody>\n</table>\n<p>1000 rows × 1 columns</p>\n</div>"
     },
     "metadata": {}
    }
   ],
   "execution_count": 27
  },
  {
   "cell_type": "code",
   "source": "",
   "metadata": {
    "trusted": true
   },
   "outputs": [],
   "execution_count": null
  },
  {
   "cell_type": "markdown",
   "source": [
    "## Sonuç\n",
    "\n",
    "Ham veride üç küme için silhouette skoru yaklaşık 0,59 hesaplandı. `k=2` ile `k=9` arasındaki taramada en yüksek değer `k=2` için yaklaşık 0,62, `k=3` için yaklaşık 0,59 oldu. StandardScaler sonrası üç kümenin ortalamaları yaş (yaklaşık 41,9-43,9), cinsiyet, eğitim, çalışma durumu, kredi kullanımı, gelir ve kredi tutarı bakımından birbirine çok yakın çıktı. Kümelerin belirgin biçimde ayrışmaması, mevcut değişken seti ve `k=3` seçiminin anlamlı segmentasyon için yeterli olmadığını gösteriyor. Daha açıklayıcı sonuç için değişken seçimi, özellik mühendisliği ve farklı kümeleme yaklaşımları denenmelidir."
   ],
   "metadata": {}
  }
 ]
}
