from pathlib import Path
import pandas as pd
import plotly.express as px
from dash import Dash, dcc, html, Input, Output
spacex_df=pd.read_csv(Path(__file__).with_name('spacex_launch_dash.csv'))
app=Dash(__name__)
app.layout=html.Div([html.H1('SpaceX Launch Records Dashboard',style={'textAlign':'center'}),dcc.Dropdown(id='site-dropdown',options=[{'label':'All Sites','value':'ALL'}]+[{'label':s,'value':s} for s in sorted(spacex_df['Launch Site'].unique())],value='ALL',searchable=True),dcc.Graph(id='success-pie-chart'),html.P('Payload range (kg)'),dcc.RangeSlider(id='payload-slider',min=0,max=10000,step=1000,value=[0,10000]),dcc.Graph(id='success-payload-scatter-chart')])
@app.callback(Output('success-pie-chart','figure'),Input('site-dropdown','value'))
def get_pie_chart(site):
 if site=='ALL':
  counts=spacex_df.groupby('Launch Site')['class'].sum().reset_index();return px.pie(counts,names='Launch Site',values='class',title='Successful landings by site')
 d=spacex_df[spacex_df['Launch Site']==site]['class'].map({0:'Unsuccessful',1:'Successful'}).value_counts().rename_axis('outcome').reset_index(name='count');return px.pie(d,names='outcome',values='count',title=site+' landing outcomes')
@app.callback(Output('success-payload-scatter-chart','figure'),Input('site-dropdown','value'),Input('payload-slider','value'))
def get_scatter(site,payload):
 d=spacex_df[spacex_df['Payload Mass (kg)'].between(*payload)];d=d if site=='ALL' else d[d['Launch Site']==site];return px.scatter(d,x='Payload Mass (kg)',y='class',color='Booster Version Category',title='Payload vs landing outcome')
if __name__=='__main__': app.run(debug=False)
