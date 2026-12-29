import csv

with open('data/synthetic_retail_pricing.csv') as f:
    rows = [(float(r['price']), float(r['units_sold'])) for r in csv.DictReader(f)]
n = len(rows)
mx = sum(p for p, _ in rows) / n
my = sum(q for _, q in rows) / n
b1 = sum((p - mx) * (q - my) for p, q in rows) / sum((p - mx) ** 2 for p, _ in rows)
b0 = my - b1 * mx
ss_tot = sum((q - my) ** 2 for _, q in rows)
ss_res = sum((q - (b0 + b1 * p)) ** 2 for p, q in rows)
r2 = 1 - (ss_res / ss_tot)
opt_p = -b0 / (2 * b1)
print(f'OLS Demand Model: Q = {b0:.2f} {b1:.2f}P | R^2 = {r2:.4f}')
print(f'Revenue-Maximizing Optimal Price (MATH 1P97 Marginal Revenue = 0): ${opt_p:.2f}')
