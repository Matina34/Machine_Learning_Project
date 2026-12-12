# Data Preprocessing

We Load the dataset using Pandas.

the target variable is ‘is_canceled’

Rename adr to price_per_night for clarity.

| | Rows | Columns |
|---|---|---|
| Raw dataset | 119,390 | 32 |
| After preprocessing | 119,388 | 34 (target `is_canceled` included) |

37% of the bookings are cancelled.

The revenue at risk is calculated using (`price_per_night × total_nights`)


## Missing Value Handling

| Column | Missing | Decision | Why |
|---|---|---|---|
| `company` | 94.3% | Create `has_company` (1 = booked through a company, 0 = not), then drop `company` | With 94% missing, the company ID itself is unusable, but *whether* a company booked is informative (business trips behave differently). |
| `agent` | 13.7% | Replace with `0`, then convert to text | A missing agent means the booking was made without a travel agency. `0` is used as an "no agent" category. The column is converted to text because the agent number is an ID, not a quantity: agent 240 is not "bigger" than agent 9. |
| `country` | 0.4% | Replace with `"Unknown"` | Keeps the bookings instead of deleting them; "Unknown" becomes its own category. |
| `children` | 4 rows | Replace with `0`, then convert to integer | So few rows that the choice has no effect; no children recorded most likely means no children. |


## Invalid prices

| Case | Rows | Decision | Why |
|---|---|---|---|
| Negative price (−6.38) | 1 | Removed | A price cannot be negative: entry error. |
| Price above €1,000 (€5,400) | 1 | Removed | Far above all other prices (75% of prices are below €126): almost certainly an entry error. |
| Price equal to 0 | 1,959 | **Kept** | These are real bookings (for example complimentary stays) with a real cancelled / not cancelled outcome, and the hotel will receive such bookings in the future. Their booking value is 0, so they do not change the revenue at risk. They should be removed for the price regression task, where a price of 0 is not a market price. |

# Removing data leakage

Some columns are only known **after** the outcome. Keeping them would let the model "see the answer", giving excellent but meaningless results.

| Column | Why it is removed |
|---|---|
| `reservation_status` | Takes the values Canceled / Check-Out / No-Show: it *is* the answer. |
| `reservation_status_date` | Date at which the final status was set, so only known after the cancellation or the stay. |
| `assigned_room_type` | Decided at check-in, so it does not exist yet when the booking is made. |

## Feature engineering

| New feature | Formula | Why |
|---|---|---|
| `total_nights` | `stays_in_weekend_nights + stays_in_week_nights` | Length of stay; also needed to compute the booking value. |
| `weekend_share` | weekend nights / total nights (denominator set to 1 when the stay has 0 nights, to avoid a division by zero) | Distinguishes leisure stays (mostly weekends) from business stays (mostly weekdays), which can have different cancellation behaviour. |
| `has_prev_cancellation` | 1 if `previous_cancellations > 0` | Most guests have 0 previous cancellations and a few have many: the yes/no flag is easier to use, especially for Logistic Regression. |
| `has_booking_changes` | 1 if `booking_changes > 0` | Same reason: a guest who modified the booking is engaged with it, whatever the number of changes. |
| `arrival_week_of_month` | week 1 = days 1–7, 2 = days 8–14, 3 = days 15–21, 4 = day 22 onwards | Captures effects linked to the period of the month (for example salary payment at the start of the month). |

**Features tested and removed:** `total_guests`, `has_kids`, `has_parking` and `zero_night_stay` were created in an earlier version and then removed:

- they are exact copies or simple sums of existing columns (for example `total_guests = adults + children + babies`), so they give tree models no new information;
- for Logistic Regression, a column that is the exact sum of other columns (collinearity) makes the coefficients unstable;
- with them, XGBoost did not improve on the validation set.


### Grouping rare countries

- Countries representing less than 1% of the bookings are grouped into one category, `"Other"`. This leaves 15 country values.
- Why: with about 170 countries, most of them appear only a few times. The model cannot learn reliable patterns from them, and one-hot encoding would create about 170 columns, mostly empty.
- Limitation: the 1% is computed on the whole dataset, including the test period. This is a very small leak of information, which could be avoided by computing the list of frequent countries on the training set only.

---
## After `data_analysis()`: steps done in the notebook

These steps are not in `transformers.py` because they depend on the split or on the model.

### Time-based split

An `arrival_date` column is built from year, month and day, the bookings are sorted by arrival date, and the data is split into:

| Set | Share | Period |
|---|---|---|
| Train | 60% | 2015-07-01 → 2016-11-07 |
| Validation | 20% | 2016-11-07 → 2017-04-22 |
| Test | 20% | 2017-04-22 → 2017-08-31 |

A time split reproduces real use (training on the past, predicting the future) and avoids training on bookings that happen after the ones being predicted. `arrival_date` is then dropped: it was only needed for sorting.

### Model-specific encoding

| Models | Transformation | Why |
|---|---|---|
| Logistic Regression, Random Forest, Gradient Boosting | One-hot encoding of the 10 categorical columns (`pd.get_dummies`), with validation and test aligned on the training columns | These models only accept numbers. The alignment (`reindex`) makes sure a category that appears only in the validation or test set does not create a new column. |
| Logistic Regression, Gradient Boosting | Standardisation (`StandardScaler`, inside a pipeline) | Puts all variables on the same scale; important for the regularised Logistic Regression. |
| XGBoost | Categorical columns converted to the `category` type, with the categories of the training set | XGBoost handles categories natively, without one-hot encoding. |
| CatBoost | No transformation: categorical columns are passed with `cat_features` | CatBoost encodes categories internally. |
| KNN | Agents below 1% of training bookings grouped into `"Other"`, one-hot encoding, standardisation of numerical columns (scaler fitted on the training set only) | KNN is based on distances, so all variables must be on the same scale, and too many dummy columns make distances meaningless. |

