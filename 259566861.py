#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 10:15:57 2025

@author: Antoinetarrazi
"""
#=============================
print("_CASE STUDY 1 - Question 1.1_")
#=============================

import pandas as pd 
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

data = yf.download("^DJI", start="2015-11-01", end="2025-10-31")

print(data.columns)

monthly_data = data.resample('ME').last()

print("First rows of monthly data:")
print(monthly_data.head())

print("\nLast rows of monthly data:")
print(monthly_data.tail())

monthly_close = monthly_data['Close']
monthly_returns = monthly_close.pct_change()

print("First 6 monthly returns:")
print(monthly_returns.head(6))

print("\nLast 6 monthly returns:")
print(monthly_returns.tail(6))
valid_returns = monthly_returns.dropna()

growth_factor = (1 + valid_returns).prod()

print("10-Year Compounded Growth Factor:", growth_factor)
years = 10
annualized_log_return = np.log(growth_factor) / years
print("Annualized Log Return:", annualized_log_return)


# EXPLANATIONS
# ========================================
# • Month-end prices used because returns must be computed on end-of-period values.
# • Close price chosen as it reflects the final traded value of the month.
# • Monthly returns = pct_change() on monthly close prices.
# • Growth factor = total multiplicative performance over 10 years.
# • Annualized log return = log(GF)/years (continuous compounding, time-additive).



#=============================
print("_CASE STUDY 1 - Question 1.2_")
#=============================

print("_i_") #(i)
rut = yf.download("^RUT", start="2005-01-01", end="2025-10-31")

rut_monthly = rut.resample('ME').last()

rut_close = rut_monthly['Close']

print(rut_close.head())
print(rut_close.tail())

print("_ii_") #(ii)
sma_6 = rut_close.rolling(window=6).mean()

print("First rows of 6 month SMA:")
print(sma_6.head(10))

print("_iii_") #(iii)
sma_36 = rut_close.rolling(window=36).mean()

print("First rows of 36 month SMA:")
print(sma_36.head(40))

plt.figure(figsize=(12,6))
plt.plot(rut_close, label='RUT Monthly Close', linewidth=1)
plt.plot(sma_6, label='6-Month SMA', linewidth=1.2)
plt.plot(sma_36, label='36-Month SMA', linewidth=1.2)

plt.title('Russell 2000 Index: Monthly Prices and Moving Averages')
plt.xlabel('Date')
plt.ylabel('Index Level')
plt.legend()
plt.grid(True)

plt.show()


# EXPLANATIONS
# =============================
# • Month-end values used to match required monthly frequency.
# • Close price selected as standard for return/trend calculations.
# • 6-month SMA captures short-term trend and momentum.
# • 36-month SMA captures long-term structural trend.
# • Plot compares price vs short- and long-horizon averages to identify trend shifts.


#=============================
print("_CASE STUDY 1 - Question 1.3_")
#=============================

vix = yf.download("^VIX", start="2005-01-01", end="2025-10-31")['Close'].resample('ME').last()
dji = yf.download("^DJI", start="2005-01-01", end="2025-10-31")['Close'].resample('ME').last()
rut2 = yf.download("^RUT", start="2005-01-01", end="2025-10-31")['Close'].resample('ME').last()
tnx = yf.download("^TNX", start="2005-01-01", end="2025-10-31")['Close'].resample('ME').last()

# Create subplots
plt.figure(figsize=(14,10))

plt.subplot(4,1,1)
plt.plot(vix, color='blue')
plt.title("VIX (Volatility Index)")
plt.ylabel("Level")
plt.grid(True)

plt.subplot(4,1,2)
plt.plot(dji, color='orange')
plt.title("Dow Jones Industrial Average (^DJI)")
plt.ylabel("Index Level")
plt.grid(True)

plt.subplot(4,1,3)
plt.plot(rut2, color='green')
plt.title("Russell 2000 (^RUT)")
plt.ylabel("Index Level")
plt.grid(True)

plt.subplot(4,1,4)
plt.plot(tnx, color='red')
plt.title("10-Year Treasury Note Yield (^TNX)")
plt.ylabel("Yield Level")
plt.grid(True)

plt.tight_layout()
plt.show()

# EXPLANATIONS
# =============================
# • All series downloaded and converted to month-end values for consistency.
# • VIX reflects expected market volatility; spikes signal periods of stress.
# • DJI and RUT show equity market reaction to volatility shocks.
# • TNX captures interest rate movements and risk-off/risk-on behavior.
# • Subplots allow visual comparison of market stress vs equity and yield responses.

#=============================
print("_CASE STUDY 2 - Question 2.1_")
#=============================

K1 = 85
K2 = 100
K3 = 115

from scipy.stats import norm


def bs_call(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call

def bs_put(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    put = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    return put

C1 = bs_call(100, K1, 0.04, 0.3, 1)
C2 = bs_call(100, K2, 0.04, 0.3, 1)
C3 = bs_call(100, K3, 0.04, 0.3, 1)

print("Call K1=85 :", C1)
print("Call K2=100:", C2)
print("Call K3=115:", C3)

# EXPLANATIONS
# =============================
# • Black–Scholes formulas used to price European calls/puts needed for option strategies.
# • K1, K2, K3 correspond to the strikes required for constructing the Butterfly Spread.
# • Pricing parameters: S0=100, r=4%, σ=30%, T=1 year.
# • C1, C2, C3 are the call prices used to compute Butterfly cost and P/L later.

#=========================================
print("___________Butterfly______________")
#=========================================
cost_butterfly = C1 - 2*C2 + C3
print("cost_butterfly:",cost_butterfly)

S_T = np.arange(40, 161, 1)   

payoff = np.maximum(S_T - K1, 0) \
         - 2 * np.maximum(S_T - K2, 0) \
         + np.maximum(S_T - K3, 0)
         


PL = payoff - cost_butterfly

BE_lower_bfly = K1 + cost_butterfly
BE_upper_bfly = K3 - cost_butterfly

max_profit_bfly = (K2 - K1) - cost_butterfly
max_loss_bfly = -cost_butterfly


print("BE low:", BE_lower_bfly)
print("BE higt", BE_upper_bfly)
print("Max profit :", max_profit_bfly)
print("Max loss :", max_loss_bfly)

plt.figure(figsize=(12,5))

# Payoff
plt.subplot(1,2,1)
plt.plot(S_T, payoff)
plt.axhline(0, color='black', linewidth=0.8)
plt.title("Butterfly Spread - Payoff at Expiry")
plt.xlabel("Stock Price at Maturity")
plt.ylabel("Payoff")

# Profit / Loss
plt.subplot(1,2,2)
plt.plot(S_T, PL)
plt.axhline(0, color='black', linewidth=0.8)
plt.title("Butterfly Spread - Profit/Loss")
plt.xlabel("Stock Price at Maturity")
plt.ylabel("Profit / Loss")

plt.tight_layout()
plt.show()

# EXPLANATIONS
# =============================
# Butterfly spread payoff computed using long call (K1), short 2 calls (K2), long call (K3).
# • Cost = C1 - 2*C2 + C3 based on Black–Scholes prices previously computed.
# • Payoff uses intrinsic value structure max(S−K,0) for each option leg.
# • P/L = payoff minus initial cost.
# • Break-even points: K1 + cost and K3 − cost.
# • Max profit occurs at K2; max loss equals initial net debit (cost).
# • Plots show payoff and P/L across possible stock prices at expiry.

#=========================================
print("___________Straddle______________")
#=========================================

P2 = bs_put(100, K2, 0.04, 0.3, 1)
print("bs_put:",P2)

cost_straddle = C2 + P2
print("cost_straddle:",cost_straddle)

payoff_straddle = np.maximum(S_T - K2, 0) + np.maximum(K2 - S_T, 0)

PL_straddle = payoff_straddle - cost_straddle


BE_lower = K2 - cost_straddle
BE_upper = K2 + cost_straddle

print("Breakeven low :", BE_lower)
print("Breakeven higt :", BE_upper)


plt.figure(figsize=(12,5))

# Payoff
plt.subplot(1,2,1)
plt.plot(S_T, payoff_straddle)
plt.axhline(0, color='black', linewidth=0.8)
plt.title("Straddle - Payoff at Expiry")
plt.xlabel("Stock Price at Maturity")
plt.ylabel("Payoff")

# Profit / Loss
plt.subplot(1,2,2)
plt.plot(S_T, PL_straddle)
plt.axhline(0, color='black', linewidth=0.8)
plt.title("Straddle - Profit/Loss")
plt.xlabel("Stock Price at Maturity")
plt.ylabel("Profit / Loss")

plt.tight_layout()
plt.show()


max_loss_straddle = -cost_straddle
max_profit_down = K2 - cost_straddle 

print("Max Loss (Straddle):", max_loss_straddle)
print("Max Profit on the downside  (ST=0):", max_profit_down)

# EXPLANATIONS
# =============================

# • Straddle = long call (K2) + long put (K2); cost = C2 + P2.
# • Payoff = |S_T − K2| (sum of intrinsic values of call and put).
# • P/L = payoff − initial cost.
# • Break-even points: K2 ± cost_straddle.
# • Max loss = initial premium paid (cost_straddle).
# • Max profit is unbounded on the upside; on the downside, max profit = K2 − cost.
# • Plots show payoff and P/L across possible stock prices at expiry.
