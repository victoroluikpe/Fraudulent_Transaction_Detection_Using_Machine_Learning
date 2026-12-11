import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from warnings
from sklearn.preprocessing import OneHotEncoder

historical_data = None


transaction_cache = {}

EXCHANGE_RATE = {
    'CAD': 0.7216095926871465,
    'GBP': 1.223441221648679,
    'USD': 0.9838730321259439
}