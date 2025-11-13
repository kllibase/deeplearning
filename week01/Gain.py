import pandas as pd
import numpy as np
df=pd.read_csv("watermelon2.csv",encoding='gbk')
# for row in df.values:
    # print(row)

# p2=pd.Series.value_counts(df["好瓜"])
# for index in p2.index:
#     print(index,p2[index])
# print(df.__len__())
def ent(feature):
    ent=0
    p1=pd.Series.value_counts(feature)/len(feature)
    ent=-np.sum(p1*np.log2(p1))
    return ent
def Gain(data,feature,target):
    base_ent=ent(data[target])
    p2=pd.Series.value_counts(data[feature])/len(data)
    feature_ent=0
    for value in p2.index:
        sub_data=data[data[feature]==(value)]
        # print(sub_data)
        feature_ent+=p2[value]*ent(sub_data[target])
    gain=base_ent-feature_ent
    return gain

for col in df.columns[:-1]:
    print(col,df.columns[-1],Gain(df,col,df.columns[-1]))


    
