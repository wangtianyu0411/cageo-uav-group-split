# Allocating a new aerial survey

Run the examples from the repository root in a Python environment with the packages in `requirements.txt`. The reference run used Python 3.13.5, NumPy 2.1.3 and SciPy 1.15.3. The allocation and validation scripts run on a CPU. Different HiGHS builds can choose different feasible test groups during the synthetic benchmark's preliminary screening.

## A small survey with two classes

Suppose a survey contains 15 acquisition groups of ten images each. The last three groups form the test set. Every image contains class 0. One image in each of groups 11 and 12 contains class 1. Indices start at zero. The cameras lie on a straight line, with a 20 m gap between groups 11 and 12 and 40 m gaps elsewhere. We ask whether the training subset can stay more than 25 m from the validation and test cameras.

Save the following block as `survey_example.py` in the repository root and run `python survey_example.py`.

```python
from cageo_split import (solve_integerized_3stage_milp,
                         find_critical_separation, verify_full_3way_split)

# Fifteen acquisitions along a straight transect. All coordinates are in metres.
x = [40 * i for i in range(12)] + [460, 500, 540]
dist = [[abs(a - b) for b in x] for a in x]
test = [0] * 12 + [1] * 3
survey = dict(M=15, C=2, sizes=[10] * 15,
              class_presence=[[10, int(i in (11, 12))] for i in range(15)],
              ratio_nums=(3, 1, 1), ratio_den=5,
              tol_num=0, tol_den=100, min_groups=(1, 1, 1))
for required in [(), (1,)]:
    options = dict(dist_mat=dist, require_train_classes=required)
    critical = find_critical_separation(survey, test, **options)
    print("Required training classes", required, critical["status"],
          critical.get("max_achievable_sep_m"))
    allocation = solve_integerized_3stage_milp(
        survey, test, min_sep_m=25.0, **options)
    print("At 25 m", allocation["status"])
    if allocation["status"] == "optimal":
        mask = allocation["dev_ca_mask"]
        check = verify_full_3way_split(survey, test, mask, min_sep_m=25.0, **options)
        assert check["feasible"]
        development = [i for i, flag in enumerate(test) if not flag]
        print("Validation", [i for i, flag in zip(development, mask) if flag])
        print("Observed gap", check["min_sep_m"])
```

The expected result is

```text
Required training classes () optimal 40.0
At 25 m optimal
Validation [9, 10, 11]
Observed gap 40.0
Required training classes (1,) optimal 20.0
At 25 m infeasible
```

Without a requirement to keep class 1 in training, group 11 can go into validation. Requiring class 1 in training forces group 11 into training beside test group 12. The maximum attainable minimum gap then falls to 20 m. With the strict separation convention, a requested buffer of exactly 20 m also fails in this second case.

## Inputs and options

- Keep the same group order for all arrays. `sizes` contains the number of images in each of the `M` groups. `class_presence[g][c]` counts images containing class `c` in group `g`. Each value is an integer between zero and the group size. An image may contain more than one class.
- The binary `test` mask marks which groups are already reserved for testing. Choose a nonempty test set before running the allocator. The mask remains fixed during the search.
- In training, validation and test order, provide target image shares using `ratio_nums` and `ratio_den`. The three positive numerators must sum to the denominator. Set the absolute half-width of each allowed share using `tol_num` and `tol_den`. For three percentage points use 3 and 100. Set positive lower bounds on group counts with `min_groups`.
- Classes present in at least three groups require support in each subset. For classes in at least six groups and at least 90 images, validation and test each need at least two supporting groups and 30 positive images. `require_train_classes` adds a training requirement for particular class indices. `relax_val_t1_classes` waives selected first-tier validation requirements. It leaves the second-tier requirements in force.
- Supply a symmetric matrix of minimum observed inter-group camera distances in metres. Mark missing entries symmetrically with `None` or `NaN`. Use a zero diagonal. Omit `min_sep_m` to disable spatial constraints. Setting it to zero activates a strict positive-distance requirement.
- The allocator checks the single cut between training and the union of validation and test. It requires at least one observed pair across that cut and every such observed distance must exceed the buffer. A successful allocation does not establish camera separation on an unobserved interface or disjoint ground footprints. Check `n_obs_tr_va`, `n_obs_tr_te` and `n_obs_va_te` in the verifier. The final count is diagnostic for this two-way design.

## Reading the result

- Accept a solution from `solve_integerized_3stage_milp` only for `status == "optimal"` and check the mask independently. `dev_ca_mask` is indexed by the development groups in their original order. A one marks validation and a zero marks training. The solver minimizes deviations in image counts first and deviations in group counts second. The final tie-break depends on input order.
- `invalid_input` and `invalid_fixed_test` require correcting the inputs or the reserved test groups. `infeasible` signals that the constraints cannot be met. `unobserved_cross_split`, `partial_observation` and `unestimable` indicate limitations of the distance observations in the respective routines. An unknown distance cannot establish successful separation.
- For `timeout`, `numerical_error` or `unverified_optimality`, inspect the diagnostic details before drawing any conclusion. A failed run cannot establish infeasibility. The optional `time_limit` applies to individual solver calls, so the complete search can take longer.
- A successful call to `find_critical_separation` reports the largest attainable minimum observed distance in `max_achievable_sep_m`. A requested buffer must be strictly smaller. Use unrounded distances for comparisons.
