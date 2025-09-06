from html import parser
import pandas as pd
import numpy as np
from collections import Counter
import argparse
parser = argparse.ArgumentParser(description="Generate Powerball tickets using weighted historical NY data")
parser.add_argument("--seed", type=int, default=None, help="Set RNG seed for reproducible runs")
parser.add_argument("--n", type=int, default=5, help="Number of tickets to generate")
# Add CLI arguments for start/end date:
parser.add_argument("--start-date", type=str, default=None, help="Earliest winning draw date (YYYY-MM-DD)")
parser.add_argument("--end-date", type=str, default=None, help="Latest winning draw date (YYYY-MM-DD)")
args = parser.parse_args()
import ny_powerball_generator
import datetime
# Fetch and transform the live NY Powerball data directly as Python objects
dataset = ny_powerball_generator.get_json(ny_powerball_generator.DATA_URL)
ny_data = ny_powerball_generator.transform(dataset)  # This is a list of dicts

# Convert it to a DataFrame and drop rows missing winning_numbers
df = pd.DataFrame(ny_data)
df['draw_date'] = pd.to_datetime(df['draw_date'])
df = df.dropna(subset=['winning_numbers']).reset_index(drop=True)


def filter_by_date(df, start=None, end=None):
    if start:
        df = df[df['draw_date'] >= pd.to_datetime(start)]
    if end:
        df = df[df['draw_date'] <= pd.to_datetime(end)]
    return df

# df contains columns: draw_date, winning_numbers, power_play fetched from NY Open Data
# 1) Split winning_numbers -> 6 integer columns
nums = df['winning_numbers'].str.split(r'\s+', expand=True).astype(int)
nums.columns = ['white1','white2','white3','white4','white5','red']
df = pd.concat([df.drop(columns=['winning_numbers']).reset_index(drop=True),
                nums.reset_index(drop=True)], axis=1)

# Optional: ensure date dtype and post-2024 rules filter
df = filter_by_date(df, args.start_date, args.end_date)

# 1) Frequencies -> weights
white_cols = ['white1','white2','white3','white4','white5']
white_series = df[white_cols].values.ravel()
white_domain = np.arange(1, 70)
white_counts = Counter(white_series)
white_freqs = np.array([white_counts.get(i, 0) for i in white_domain], dtype=float)

alpha = 0.3
white_uniform = np.ones_like(white_freqs) / white_freqs.size
white_empirical = white_freqs / (white_freqs.sum() if white_freqs.sum() > 0 else 1.0)
white_weights = (1 - alpha) * white_uniform + alpha * white_empirical
white_weights = white_weights / white_weights.sum()

red_series = df['red'].values
red_domain = np.arange(1, 27)
red_counts = Counter(red_series)
red_freqs = np.array([red_counts.get(i, 0) for i in red_domain], dtype=float)

alpha_red = 0.15
red_uniform = np.ones_like(red_freqs) / red_freqs.size
red_empirical = red_freqs / (red_freqs.sum() if red_freqs.sum() > 0 else 1.0)
red_weights = (1 - alpha_red) * red_uniform + alpha_red * red_empirical
red_weights = red_weights / red_weights.sum()

# 2) Helper: weighted sample without replacement (numpy choice)
# Default RNG uses OS entropy; can be overridden via --seed
rng = np.random.default_rng()

def set_rng(seed: int | None) -> None:
    global rng
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()


def weighted_sample_without_replacement(domain, probs, k):
    return rng.choice(domain, size=k, replace=False, p=probs)  # NumPy supports p + replace=False

def odd_even_ok(nums, min_odd=2, max_odd=3):
    odd = sum(n % 2 for n in nums)
    return (min_odd <= odd <= max_odd)

hist_sums = df[white_cols].sum(axis=1).values
low_q, high_q = np.quantile(hist_sums, [0.2, 0.8])

def sum_ok(nums, low=low_q, high=high_q):
    s = sum(nums)
    return (low <= s <= high)

def adjacency_ok(nums, max_run=2):
    x = sorted(nums)
    run = 1
    for i in range(1, len(x)):
        if x[i] == x[i-1] + 1:
            run += 1
            if run > max_run:
                return False
        else:
            run = 1
    return True


# 4) Reject-sampling loop to enforce constraints
def generate_ticket(max_tries=500):
    for _ in range(max_tries):
        whites = weighted_sample_without_replacement(white_domain, white_weights, 5)
        whites.sort()
        if not odd_even_ok(whites): 
            continue
        if not sum_ok(whites): 
            continue
        if not adjacency_ok(whites): 
            continue
        red = int(rng.choice(red_domain, p=red_weights))
        return whites.tolist(), red
    # Fallback to uniform if constraints too tight
    whites = np.sort(rng.choice(white_domain, size=5, replace=False))
    red = int(rng.choice(red_domain))
    return whites.tolist(), red

# Optional: avoid exact past combos (cosmetic)
past_combos = set(tuple(sorted(row[white_cols].tolist()) + [row['red']]) 
                  for _, row in df.iterrows())

def generate_unique_tickets(n=5):
    out, seen = [], set()
    while len(out) < n:
        whites, red = generate_ticket()
        key = tuple(whites + [red])
        if key in seen or key in past_combos:
            continue
        seen.add(key)
        out.append((whites, red))
    return out

def main():

    set_rng(args.seed)
    tickets = generate_unique_tickets(n=args.n)
    for t in tickets:
        print(t)

if __name__ == "__main__":
    main()
