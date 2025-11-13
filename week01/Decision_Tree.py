import numpy as np

import pandas as pd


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

def best_feature(data,features,target):
    best_gain=0
    best_feature=features[0]
    for feature in features:
        gain=Gain(data,feature,target)
        if gain>best_gain:
            best_gain=gain
            best_feature=feature
    return best_feature
def create_tree(data,features,target):
    if len(pd.Series.value_counts(data[target]))==1:
        return data[target].values[0]
    
    best = best_feature(data,features,target)
    tree={best:{}}
    for value in pd.Series.value_counts(data[best]).index:
        sub_data=data[data[best]==value].drop(columns=best)
        if sub_data.__len__()==0:
             tree[best][value]=data[target].mode()[0]
        else:
            tree[best][value]=create_tree(sub_data,sub_data.columns[:-1],target)
    return tree
df=pd.read_csv("watermelon2.csv",encoding='gbk')
print(create_tree(df,df.columns[:-1],df.columns[-1]))