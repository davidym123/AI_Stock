import datetime as dt

import dash
import dash_bootstrap_components as dbc
from dash import dcc, html
from dash.dependencies import Input, Output
from my_commands.ai_calculate import download_stock_data
from my_commands.plot_k import create_stock_figure

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container([
    # 上方的輸入框
    dbc.Row(
        [
            dbc.Col([
                html.Label("輸入股票代號:"),
                dcc.Input(id="stock-id-input", type="text", value="2330"),
            ],
                    width=2),
            dbc.Col([
                html.Label("開始日期:"),
                dcc.DatePickerSingle(
                    id="start-date-input",
                    date=dt.date.today() - dt.timedelta(days=365)),
            ],
                    width=2),
            dbc.Col([
                html.Label("結束日期:"),
                dcc.DatePickerSingle(id="end-date-input",
                                     date=dt.date.today()),
            ],
                    width=2),
            dbc.Col([
                html.Label("輸入技術指標:"),
                dcc.Input(id="indicator-input", type="text", value="MACD"),
            ],
                    width=2),
            dbc.Col(
                [
                    html.Br(),  # 空行
                    html.Button("確認", id="update-button")
                ],
                width=2)
        ],
        className="mb-3"),

    # 輸出圖形
    dbc.Row([dbc.Col([dcc.Graph(id="stock-graph")], width=12)])
])


@app.callback(Output("stock-graph", "figure"),
              [Input("update-button", "n_clicks")], [
                  dash.dependencies.State("stock-id-input", "value"),
                  dash.dependencies.State("start-date-input", "date"),
                  dash.dependencies.State("end-date-input", "date"),
                  dash.dependencies.State("indicator-input", "value")
              ])
def update_graph(n_clicks, stock_id, start_date, end_date, indicator):
  df = download_stock_data(stock_id, start_date, end_date, indicator)
  fig = create_stock_figure(stock_id, df)
  return fig


if __name__ == "__main__":
  app.run_server(host='0.0.0.0', port=8080)
