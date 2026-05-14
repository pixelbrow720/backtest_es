# ES Micro Futures Backtest Report

## 9.1 Summary statistics

| Metric | Value |
|---|---|
| total_trading_days | 135 |
| total_trades | 244 |
| win_rate | 0.3975 |
| profit_factor | 1.3764 |
| net_pnl | 1,452.5000 |
| max_drawdown_daily | -1,832.5000 |
| max_drawdown_intraday | -117.5000 |
| average_win | 54.7552 |
| average_loss | -27.5625 |
| largest_win | 395.0000 |
| largest_loss | -31.2500 |
| average_trade_duration_min | 50.2992 |
| sharpe_ratio | 2.2230 |
| calmar_ratio | 0.7926 |
| expectancy | 5.9529 |

## 9.2 Per-scenario statistics

|   scenario |   n_trades |   win_rate |   avg_pnl |   profit_factor |   net_pnl |
|-----------:|-----------:|-----------:|----------:|----------------:|----------:|
|          1 |          3 |   0.333333 |  -2.08333 |        0.888889 |     -6.25 |
|          2 |          1 |   0        | -27.5     |        0        |    -27.5  |
|          3 |        216 |   0.402778 |   7.27431 |        1.46763  |   1571.25 |
|          4 |         19 |   0.315789 |  -5.46053 |        0.710801 |   -103.75 |
|          5 |          5 |   0.6      |   3.75    |        1.33333  |     18.75 |

## 9.3 Monthly statistics

| year_month   |   trades |   wins |   win_rate |   net_pnl |   locked_days |   cap_days |
|:-------------|---------:|-------:|-----------:|----------:|--------------:|-----------:|
| 2020-05      |       18 |      4 |   0.222222 |   -172.5  |             0 |          0 |
| 2020-06      |       37 |     18 |   0.486486 |    995    |             0 |          0 |
| 2020-07      |       36 |     17 |   0.472222 |    202.5  |             0 |          0 |
| 2020-08      |       23 |     10 |   0.434783 |     57.5  |             0 |          0 |
| 2020-09      |       38 |     13 |   0.342105 |    248.75 |             0 |          0 |
| 2020-10      |       32 |     17 |   0.53125  |    416.25 |             0 |          0 |
| 2020-11      |       27 |      8 |   0.296296 |    -53.75 |             0 |          0 |
| 2020-12      |       33 |     10 |   0.30303  |   -241.25 |             0 |          0 |

## 9.4 Prop-firm account simulation

- Starting equity: $25,000.00
- Final equity: $24,826.25
- Phase: FUNDED
- EVAL passed: 2020-10-16
- Cumulative funded profit: $-173.75
- Total withdrawn: $0.00
- Withdrawal count: 0
- Winning days: 3

![Equity curve](equity_curve.png)

## 9.5 Distributions

![P&L histogram](pnl_histogram.png)

![Duration histogram](duration_histogram.png)

![Hourly net P&L](hour_net_pnl.png)

![Monthly P&L](monthly_pnl.png)

## 9.6 Robustness

### Walk-forward analysis (5 periods)

|   period | start      | end        |   n_days |   n_trades |   win_rate |   net_pnl |   profit_factor |   expectancy |
|---------:|:-----------|:-----------|---------:|-----------:|-----------:|----------:|----------------:|-------------:|
|        1 | 2020-05-14 | 2020-06-29 |       27 |         54 |   0.388889 |    776.25 |        1.90657  |     14.375   |
|        2 | 2020-06-30 | 2020-08-12 |       27 |         46 |   0.543478 |    456.25 |        1.77495  |      9.91848 |
|        3 | 2020-08-13 | 2020-10-01 |       27 |         53 |   0.301887 |     71.25 |        1.07983  |      1.34434 |
|        4 | 2020-10-02 | 2020-11-17 |       27 |         44 |   0.522727 |    670    |        2.15269  |     15.2273  |
|        5 | 2020-11-18 | 2020-12-31 |       27 |         47 |   0.255319 |   -521.25 |        0.445479 |    -11.0904  |
