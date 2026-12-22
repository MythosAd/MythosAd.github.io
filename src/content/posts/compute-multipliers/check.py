"""Numbers in the compute multipliers article. Run: python check.py"""

# 1. Patel and Han (2026): compute multipliers per year, 2019 to 2025,
#    from OLMES scores at up to 1e19 FLOPs, with 95% intervals.
model, data, joint = 1.24, 1.51, 1.57
model_low, data_low, joint_high = 1.19, 1.45, 1.65
product = model * data
print(f'product of the separate yearly gains {product:.2f}, measured together {joint:.2f}')
print(f'interaction per year {joint / product:.2f}; the product overstates by {product / joint - 1:.0%}')
print(f'lower ends multiplied {model_low * data_low:.2f} against the upper end of the joint interval {joint_high}')
years = 6
print(f'over {years} years: models {model ** years:.1f}, data {data ** years:.1f}, '
      f'product {product ** years:.0f}, together {joint ** years:.0f}, apart by {(product / joint) ** years:.1f}')
print(f'cumulative at 1e19 as reported, 12.0 x 3.7 = {12.0 * 3.7:.0f}')
print(f'compute halving every 8 months (Ho et al.) is {2 ** (12 / 8):.2f} per year')

# 2. A worked multiplier: the old recipe needs 1e21 FLOPs for a loss, the new one 2.5e20.
print(f'\nmultiplier at that loss {1e21 / 2.5e20:.0f}; three halvings {2 ** 3}')
print(f'ten candidates for each of five parts: joint search {10 ** 5:,}, factored search {5 * 10}')

# 3. Three changes, each worth 2x at 1e18 FLOPs (an illustration with chosen constants).
#    The old recipe follows L(c) = E + A c^-alpha, with c in units of 1e18 FLOPs.
E, A, alpha = 1.7, 1.3, 0.1


def compute_for(loss):
    """Compute, in units of 1e18 FLOPs, that the old recipe needs to reach `loss`."""
    return (A / (loss - E)) ** (1 / alpha) if loss > E else float('inf')


def multiplier(new, c):
    """How many times more compute the old recipe needs to match `new` at c."""
    return compute_for(new(c)) / c


drop = A * (1 - 2 ** -alpha)          # the lower floor that is worth 2x at 1e18
slow = 0.095                           # a flatter slope that is worth 2x at 1e18
changes = {
    'moves the whole curve': lambda c: E + A * 2 ** -alpha * c ** -alpha,
    'lowers the floor': lambda c: E - drop + A * c ** -alpha,
    'starts lower, falls more slowly': lambda c: E + A * 2 ** -alpha * c ** -slow,
}
print(f'\nold recipe: loss {E + A:.2f} at 1e18, {E + A * 1e3 ** -alpha:.2f} at 1e21, {E + A * 1e6 ** -alpha:.2f} at 1e24')
print(f'floor lowered by {drop:.3f}')
for name, new in changes.items():
    print(f'  {name:33s}' + ''.join(f'{multiplier(new, c):8.1f}' for c in (1, 1e3, 1e6)))
