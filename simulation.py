# Simulation of AI-driven HFT causing flash-crash-like volatility spikes
# This code creates a simple agent-based market simulation =

# not to replicate real markets. Run in a Jupyter notebook. Uses only standard libs.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Reproducibility
np.random.seed(42)

def run_simulation(T=1000, hft_share=0.1, shock_size=-100, shock_time=400, k_price=0.01):
    """
    Simple market simulator.
    T: number of time steps
    hft_share: fraction of trading volume coming from HFT/momentum bots (0..1)
    shock_size: size of the exogenous sell shock (negative means selling pressure)
    shock_time: when the shock happens (integer time step)
    k_price: price impact coefficient (price change per unit net order flow)
    Returns a DataFrame with columns: 'price', 'order_flow', 'returns'
    """
    # Parameters
    fundamental = 100.0  # fundamental value of the asset
    price = fundamental  # start at fundamental
    n_fund_traders = 200
    n_liquidity = 50
    n_hft = int(hft_share * 500)  # make HFT count proportional to share
    if n_hft < 1 and hft_share>0:
        n_hft = 1
    
    prices = []
    order_flows = []
    returns = []
    
    # HFT memory parameter
    hft_lookback = 5  # HFT look at last 5 returns
    hft_sensitivity = 0.5  # how strongly HFT reacts to recent trend
    
    # Liquidity provider aggressiveness (tends to stabilize)
    liquidity_depth = 1.0
    
    # Fundamental trader aggressiveness (pulls price toward fundamental)
    fund_strength = 0.02
    
    # Random noise scale (represents small retail/random orders)
    noise_scale = 1.0
    
    # For computing recent returns
    recent_returns = [0.0] * hft_lookback
    
    for t in range(T):
        # Exogenous shock
        shock = shock_size if t == shock_time else 0.0
        
        # Fundamental traders: buy if price < fundamental, sell if >
        fund_order = fund_strength * (fundamental - price) * n_fund_traders
        
        # Liquidity providers: provide some stabilizing opposite flow proportional to recent volatility
        liquidity_order = liquidity_depth * (-np.sign(np.mean(recent_returns)))* n_liquidity * 0.1
        
        # HFT/momentum bots: if recent average return is negative, they sell (momentum), amplifying trend.
        avg_recent = np.mean(recent_returns)
        # HFT order direction: follow sign of recent returns (momentum); small threshold to avoid jitter
        if abs(avg_recent) < 1e-6:
            hft_order = 0.0
        else:
            # HFT sells if avg_recent negative, buys if positive
            hft_order = hft_sensitivity * avg_recent * n_hft * 10.0
        
        # Random noise from retail traders
        noise_order = np.random.normal(scale=noise_scale)
        
        # Net order flow = sum of components + shock
        net_order = fund_order + liquidity_order + hft_order + noise_order + shock
        
        # Price impact (linear for simplicity)
        price_change = k_price * net_order
        
        # Update price but prevent negative prices
        new_price = max(0.01, price + price_change)
        
        # Record
        prices.append(new_price)
        order_flows.append(net_order)
        returns.append(new_price - price)
        
        # Update recent_returns (simple rolling)
        recent_returns.pop(0)
        recent_returns.append(new_price - price)
        
        # Advance
        price = new_price
        
        # Reset shock after application
        shock = 0.0
    
    df = pd.DataFrame({
        'price': prices,
        'order_flow': order_flows,
        'returns': returns
    })
    # Compute log returns for volatility
    df['log_return'] = np.log(df['price']).diff().fillna(0)
    return df

# Run two scenarios
T = 1000
shock_time = 400
shock_size = -150  # large sell pressure at time 400
scenario_low_hft = run_simulation(T=T, hft_share=0.02, shock_size=shock_size, shock_time=shock_time, k_price=0.01)
scenario_high_hft = run_simulation(T=T, hft_share=0.5, shock_size=shock_size, shock_time=shock_time, k_price=0.01)

# Compute rolling volatility (std of log returns)
window = 20
scenario_low_hft['vol'] = scenario_low_hft['log_return'].rolling(window=window).std().fillna(0)
scenario_high_hft['vol'] = scenario_high_hft['log_return'].rolling(window=window).std().fillna(0)

# Plot price paths
plt.figure(figsize=(12,5))
plt.plot(scenario_low_hft['price'], label='Low HFT share')
plt.plot(scenario_high_hft['price'], label='High HFT share')
plt.axvline(shock_time, linestyle='--', label='Shock time')
plt.title('Simulated Price Path: Low vs High HFT Participation (shock at t={})'.format(shock_time))
plt.xlabel('Time step')
plt.ylabel('Price')
plt.legend()
plt.show()

# Plot volatility
plt.figure(figsize=(12,4))
plt.plot(scenario_low_hft['vol'], label='Low HFT vol (rolling std)')
plt.plot(scenario_high_hft['vol'], label='High HFT vol (rolling std)')
plt.axvline(shock_time, linestyle='--', label='Shock time')
plt.title('Rolling Volatility (window={} steps)'.format(window))
plt.xlabel('Time step')
plt.ylabel('Rolling std of log returns')
plt.legend()
plt.show()

# Show a small sample of the data around the shock
start = shock_time - 20
end = shock_time + 60
display_df = pd.concat([
    scenario_low_hft[['price','order_flow','log_return','vol']].iloc[start:end].assign(scenario='low_hft').reset_index(drop=True),
    scenario_high_hft[['price','order_flow','log_return','vol']].iloc[start:end].assign(scenario='high_hft').reset_index(drop=True)
], axis=0)
# Display in tabular form using pandas
import caas_jupyter_tools as tools; tools.display_dataframe_to_user("Simulation snapshot around shock (low then high HFT)", display_df)

# Save to CSV (if you want to download later)
scenario_low_hft.to_csv('/mnt/data/scenario_low_hft.csv', index=False)
scenario_high_hft.to_csv('/mnt/data/scenario_high_hft.csv', index=False)

print("Simulation finished. CSVs saved to /mnt/data/. You can download them if needed.")
