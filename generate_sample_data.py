import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Create date range for one year of hourly data
start_date = datetime(2022, 1, 1)
periods = 24 * 365  # Hourly data for a year
dates = [start_date + timedelta(hours=i) for i in range(periods)]

# Create consumption with daily, weekly patterns and some trend
hourly_pattern = np.sin(np.linspace(0, 2*np.pi, 24)) + 1  # Daily pattern
weekly_pattern = np.sin(np.linspace(0, 2*np.pi, 7)) * 0.3 + 1  # Weekly pattern

consumption = []
for i in range(periods):
    hour_of_day = i % 24
    day_of_week = (i // 24) % 7
    
    # Base consumption with hourly and weekly patterns
    base = hourly_pattern[hour_of_day] * 100  # Base hourly pattern
    weekly_factor = weekly_pattern[day_of_week]  # Weekly factor
    
    # Add seasonality (higher in winter, lower in summer)
    day_of_year = (i // 24) % 365
    seasonal_factor = np.cos(day_of_year * 2*np.pi/365) * 20 + 200
    
    # Add some random variation
    random_factor = np.random.normal(0, 5)
    
    value = base * weekly_factor + seasonal_factor + random_factor
    consumption.append(value)

# Create DataFrame
energy_data = pd.DataFrame({
    'timestamp': dates,
    'consumption': consumption
})

# Save to CSV
energy_data.to_csv('energy_consumption_data.csv', index=False)

print("Sample data created successfully: energy_consumption_data.csv")