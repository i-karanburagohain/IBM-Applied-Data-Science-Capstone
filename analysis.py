from pathlib import Path
import pandas as pd, numpy as np, sqlite3, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
import folium
from folium.plugins import MarkerCluster
import plotly.express as px
import json
B=Path(__file__).resolve().parent; O=B/'outputs';O.mkdir(exist_ok=True)
a=pd.read_csv(B/'dataset_part_1.csv'); d=pd.read_csv(B/'dataset_part_2.csv'); X=pd.read_csv(B/'dataset_part_3.csv'); s=pd.read_csv(B/'Spacex.csv'); g=pd.read_csv(B/'spacex_launch_geo.csv'); h=pd.read_csv(B/'spacex_launch_dash.csv')
assert np.all(a.FlightNumber==d.FlightNumber) and np.all(X.FlightNumber==d.FlightNumber)
a['Class']=a.Outcome.isin(['True ASDS','True RTLS','True Ocean']).astype(int);assert (a.Class==d.Class).all()
sns.set_theme(style='whitegrid',palette=['#d86b48','#167a91']); plt.rcParams.update({'font.size':12,'figure.dpi':120})
def save(n):
 plt.tight_layout();plt.savefig(O/(n+'.png'),bbox_inches='tight');plt.close()
for n,x,y in [('flight_site','FlightNumber','LaunchSite'),('payload_site','PayloadMass','LaunchSite'),('flight_orbit','FlightNumber','Orbit'),('payload_orbit','PayloadMass','Orbit')]:
 plt.figure(figsize=(8,4.5));sns.scatterplot(data=d,x=x,y=y,hue='Class',alpha=.8,s=55);save(n)
for n,k in [('orbit_rate','Orbit'),('site_rate','LaunchSite')]:
 t=d.groupby(k).Class.agg(['mean','size']);plt.figure(figsize=(8,4.3));ax=(t['mean']*100).plot.bar(color='#167a91');ax.set_ylabel('Landing success (%)');ax.set_ylim(0,115);ax.tick_params(axis='x',rotation=30)
 for i,r in enumerate(t.itertuples()): ax.text(i,r.mean*100+2,f'n={r.size}',ha='center',fontsize=9)
 save(n)
d['Year']=pd.to_datetime(d.Date).dt.year;t=d.groupby('Year').Class.mean()*100;plt.figure(figsize=(8,4.3));t.plot(marker='o',color='#167a91');plt.ylabel('Landing success (%)');plt.ylim(0,100);save('year_rate')
con=sqlite3.connect(':memory:');s.to_sql('SPACEXTBL',con,index=False)
queries={'sites':'SELECT DISTINCT Launch_Site FROM SPACEXTBL','cca':"SELECT Launch_Site, Date, Booster_Version FROM SPACEXTBL WHERE Launch_Site LIKE 'CCA%' LIMIT 5",'nasa':"SELECT SUM(PAYLOAD_MASS__KG_) AS total_kg FROM SPACEXTBL WHERE Customer LIKE '%NASA (CRS)%'",'ft':"SELECT AVG(PAYLOAD_MASS__KG_) AS avg_kg FROM SPACEXTBL WHERE Booster_Version LIKE 'F9 FT%'",'first_ground':"SELECT MIN(Date) AS first_ground FROM SPACEXTBL WHERE Landing_Outcome='Success (ground pad)'",'outcomes':'SELECT TRIM(Mission_Outcome) AS outcome, COUNT(*) AS n FROM SPACEXTBL GROUP BY TRIM(Mission_Outcome) ORDER BY n DESC','max_payload':'SELECT Booster_Version, PAYLOAD_MASS__KG_ FROM SPACEXTBL WHERE PAYLOAD_MASS__KG_=(SELECT MAX(PAYLOAD_MASS__KG_) FROM SPACEXTBL)','drone':"SELECT Booster_Version, PAYLOAD_MASS__KG_, Launch_Site FROM SPACEXTBL WHERE Landing_Outcome='Success (drone ship)' AND PAYLOAD_MASS__KG_ BETWEEN 4000 AND 6000",'site_counts':'SELECT Launch_Site, COUNT(*) AS n FROM SPACEXTBL GROUP BY Launch_Site ORDER BY n DESC','landing_2015':"SELECT Date, Launch_Site, Booster_Version, Landing_Outcome FROM SPACEXTBL WHERE Date LIKE '2015%' AND Landing_Outcome LIKE 'Failure%drone ship%'",'landing_rank':"SELECT TRIM(Landing_Outcome) AS outcome, COUNT(*) AS n FROM SPACEXTBL WHERE Date BETWEEN '2010-06-04' AND '2017-03-20' GROUP BY TRIM(Landing_Outcome) ORDER BY n DESC"}
for k,q in queries.items(): pd.read_sql_query(q,con).to_csv(O/(k+'.csv'),index=False)
(O/'queries.sql').write_text('\n\n'.join(q+';' for q in queries.values()))
m=folium.Map(location=[33,-100],zoom_start=4);cluster=MarkerCluster().add_to(m)
for _,r in g.iterrows(): folium.Marker([r.Lat,r.Long],popup=f"{r['Launch Site']} | class={r['class']}",icon=folium.Icon(color='green' if r['class'] else 'red')).add_to(cluster)
for name,r in g.groupby('Launch Site').first().iterrows(): folium.Circle([r.Lat,r.Long],radius=1000,tooltip=name,color='blue').add_to(m)
m.save(O/'launch_map.html')
site=g.groupby('Launch Site').agg(lat=('Lat','first'),lon=('Long','first'),n=('class','size'),success=('class','sum'));site.to_csv(O/'geo_summary.csv')
plt.figure(figsize=(8,4.3));ax=plt.gca();ax.scatter(site.lon,site.lat,s=site.n*20,c=site.success/site.n,cmap='viridis',vmin=0,vmax=1,edgecolor='black');ax.set(xlim=(-125,-73),ylim=(24,40),xlabel='Longitude (°)',ylabel='Latitude (°)')
for i,(name,r) in enumerate(site.iterrows()): ax.annotate(f'{name}\n{int(r.success)}/{int(r.n)} success',(r.lon,r.lat),xytext=((-165,35) if i==0 else (-155,-40) if i==1 else (-150,75) if i==2 else (10,10)),textcoords='offset points',fontsize=9,arrowprops={'arrowstyle':'-'})
save('geo')
siteh=h.groupby('Launch Site')['class'].agg(['sum','size','mean']);siteh.to_csv(O/'dash_summary.csv');px.pie(siteh.reset_index(),names='Launch Site',values='sum',title='Successful landings by site').write_html(O/'dash_pie.html',include_plotlyjs=True);px.scatter(h,x='Payload Mass (kg)',y='class',color='Booster Version Category').write_html(O/'dash_scatter.html',include_plotlyjs=True)
plt.figure(figsize=(7.5,4.1));plt.pie(siteh['sum'],labels=siteh.index,autopct='%1.1f%%',startangle=90,textprops={'fontsize':10});save('dash_pie')
plt.figure(figsize=(8,4.3));sns.scatterplot(data=h,x='Payload Mass (kg)',y='class',hue='Booster Version Category',s=65,alpha=.75);plt.yticks([0,1]);save('dash_scatter')
Xtr,Xte,ytr,yte=train_test_split(X,d.Class,test_size=.2,random_state=2)
models={'Logistic regression':(LogisticRegression(max_iter=2000),{'C':[.01,.1,1]}),'SVM':(SVC(),{'kernel':['linear','rbf','poly','sigmoid'],'C':np.logspace(-3,3,5),'gamma':np.logspace(-3,3,5)}),'Decision tree':(DecisionTreeClassifier(random_state=2),{'criterion':['gini','entropy'],'splitter':['best','random'],'max_depth':[2,4,6,8,12,18],'max_features':[None,'sqrt'],'min_samples_leaf':[1,2,4],'min_samples_split':[2,5,10]}),'KNN':(KNeighborsClassifier(),{'n_neighbors':list(range(1,11)),'algorithm':['auto','ball_tree','kd_tree','brute'],'p':[1,2]})}
rows=[];cms={}
for name,(model,params) in models.items():
 pipe=Pipeline([('scale',StandardScaler()),('model',model)]);cv=GridSearchCV(pipe,{'model__'+k:v for k,v in params.items()},cv=StratifiedKFold(10),n_jobs=2);cv.fit(Xtr,ytr);rows.append({'model':name,'cv':cv.best_score_,'test':cv.score(Xte,yte),'params':str(cv.best_params_)});cms[name]=confusion_matrix(yte,cv.predict(Xte)).tolist();print(rows[-1],flush=True)
r=pd.DataFrame(rows);r.to_csv(O/'models.csv',index=False);(O/'confusion.json').write_text(json.dumps(cms));best=r.loc[r.cv.idxmax(),'model'];plt.figure(figsize=(8,4.4));ax=r.set_index('model')[['cv','test']].mul(100).plot.bar(ax=plt.gca(),color=['#7c9db5','#167a91']);ax.set_ylabel('Accuracy (%)');ax.set_ylim(0,110);ax.tick_params(axis='x',rotation=15);save('models')
plt.figure(figsize=(5,4));sns.heatmap(cms[best],annot=True,fmt='d',cmap='Blues',cbar=False,xticklabels=['Not landed','Landed'],yticklabels=['Not landed','Landed']);plt.xlabel('Predicted');plt.ylabel('Actual');save('confusion')
